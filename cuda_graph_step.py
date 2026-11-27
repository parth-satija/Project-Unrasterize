"""
cuda_graph_step.py
==================
Optional CUDA-graph training step (--cuda_graph in train_neural_impostor.py).

Why: in eager mode the Python thread launches thousands of small CUDA kernels per step and then waits for the GPU,
which keeps one CPU core busy (and boosting) for the whole run. With CUDA graphs the step is captured once and
replayed with one launch, so the trainer thread is almost idle.

Two graphs per optimizer step, with ONE host sync in between (so the non-finite-gradient guard keeps its exact meaning):
    graph 1:  prepare_batch -> warp -> forward (bf16 autocast) -> losses -> backward -> clip_grad_norm -> finite flag
              (+ running-loss accumulation, kept on the GPU)
    sync:     the finite flag is copied to pinned host memory and read after a *blocking* CUDA event, so the thread
              sleeps while the GPU works instead of spinning
    graph 2:  AdamW step + EMA update, replayed only if the gradient norm was finite

Requirements (checked by cuda_graph_blockers() in the trainer): CUDA, --accum 1, --k_max 3, --view_dropout 0, no
--compile, a capturable AdamW (lr is a CUDA tensor that is updated in place). The batch gather (index ops) stays eager
and is copied into static input buffers, so VRAM chunk swaps and the GPU zstd store both keep working.
"""
from __future__ import annotations

import torch


def _snapshot_opt(opt, params):
    snap = {}
    for p in params:
        st = opt.state.get(p)
        if st:
            snap[p] = {k: v.clone() for k, v in st.items() if torch.is_tensor(v)}
    return snap


def _restore_opt(opt, params, snap):
    """Put the optimizer state back IN PLACE (the captured graph holds the tensors' addresses)."""
    with torch.no_grad():
        for p in params:
            st = opt.state.get(p)
            if not st:
                continue
            old = snap.get(p)
            for k, v in st.items():
                if not torch.is_tensor(v):
                    continue
                if old is not None and k in old:
                    v.copy_(old[k])
                else:
                    v.zero_()


class GraphedStep:
    def __init__(self, model, ema, opt, cfg, geom, dev, lpips_fn, amp, fns, example):
        prepare_batch, warp_sources, compute_losses = fns
        K = cfg.k_max
        params = [p for p in model.parameters() if p.requires_grad]
        self.static_b = {k: v.clone() for k, v in example.items()}
        self.flag_host = torch.zeros(1, dtype=torch.bool).pin_memory()
        self.ev = torch.cuda.Event(blocking=True)            # synchronize() on it sleeps instead of spinning

        def fwd_bwd():
            g = prepare_batch(self.static_b, dev)
            w = warp_sources(g, K, geom, cfg.vis_tol)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
                o = model(w)
            L, _ = compute_losses(o, g, cfg, lpips_fn)
            L["total"].backward()
            return L

        # -- warm-up on a side stream (cudnn autotune, lazy init, optimizer state); weights and optimizer state are
        #    restored afterwards so the warm-up steps leave no trace in the training run
        model_snap = [p.detach().clone() for p in params]
        opt_snap = _snapshot_opt(opt, params)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(side):
                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    L = fwd_bwd()
                    torch.nn.utils.clip_grad_norm_(params, cfg.clip)
                    opt.step()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            keys = list(L)
        finally:
            with torch.no_grad():
                for p, s in zip(params, model_snap):
                    p.copy_(s)
            _restore_opt(opt, params, opt_snap)
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

        # -- capture
        self.run_buf = {k: torch.zeros((), device=dev) for k in keys}
        self.g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g1):
            L = fwd_bwd()
            gn = torch.nn.utils.clip_grad_norm_(params, cfg.clip)
            self.finite = torch.isfinite(gn)
            for k in keys:
                self.run_buf[k].add_(L[k].detach() / cfg.log_every)
        self.g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g2):
            opt.step()
            ema.update(model)
        torch.cuda.synchronize()

    def step(self, batch):
        """One optimizer step on `batch` (the dict a data source returns). Returns False if it was skipped."""
        for k, v in self.static_b.items():
            v.copy_(batch[k], non_blocking=True)
        self.g1.replay()
        self.flag_host.copy_(self.finite.reshape(1), non_blocking=True)
        self.ev.record()
        self.ev.synchronize()                                 # the thread sleeps here while the GPU runs graph 1
        ok = bool(self.flag_host[0])
        if ok:
            self.g2.replay()                                  # async: runs while the next batch is gathered
        return ok

    def read_run(self):
        """Running-average losses of the last log window (one sync), then reset."""
        out = {k: float(v) for k, v in self.run_buf.items()}
        for v in self.run_buf.values():
            v.zero_()
        return out
