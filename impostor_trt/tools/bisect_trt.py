#!/usr/bin/env python3
r"""
bisect_trt.py - find which ONNX node makes TensorRT's Myelin/NVRTC compile fail.

Cuts the ONNX graph after node i (keeping everything up to it), builds that prefix with trtexec, and binary-searches the
smallest prefix that still fails. The node it prints is the one whose addition first breaks the build.

    cd D:\project\impostor_trt
    python tools\bisect_trt.py engines\impostor_k3_fp16.onnx

Needs: pip install onnx, and trtexec.exe (found via TENSORRT_DIR\bin or --trtexec).
Each probe is a full TensorRT build of a (partial) network, so expect roughly 10 builds. Logs go to engines\bisect\.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import onnx
import onnx.utils


def find_trtexec(arg):
    if arg:
        return arg
    d = os.environ.get("TENSORRT_DIR")
    if d and (Path(d) / "bin" / "trtexec.exe").exists():
        return str(Path(d) / "bin" / "trtexec.exe")
    return "trtexec"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("--trtexec", default=None)
    ap.add_argument("--extra", default="--stronglyTyped",
                    help="extra trtexec flags, space separated (default mimics the runner's strongly-typed fp16 build; "
                         "use '--fp16' for a weakly-typed build, or '' for none)")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per probe")
    a = ap.parse_args()

    trtexec = find_trtexec(a.trtexec)
    work = Path(a.onnx).resolve().parent / "bisect"
    work.mkdir(exist_ok=True)

    model = onnx.load(a.onnx)
    model = onnx.shape_inference.infer_shapes(model)
    shaped = work / "shaped.onnx"
    onnx.save(model, str(shaped))
    in_names = [i.name for i in model.graph.input]
    nodes = list(model.graph.node)
    cand = [i for i, n in enumerate(nodes) if n.op_type != "Constant" and n.output]
    print(f"{len(nodes)} nodes, {len(cand)} cut candidates, inputs {in_names}")

    def probe(k):
        """True if the prefix ending at candidate k builds, False if TensorRT fails."""
        i = cand[k]
        out = nodes[i].output[0]
        sub = work / f"cut_{i}.onnx"
        try:
            onnx.utils.extract_model(str(shaped), str(sub), in_names, [out])
        except Exception as e:                       # cannot cut here (e.g. unsupported intermediate), treat as ok
            print(f"  cut {i} ({nodes[i].op_type}): cannot extract ({e}); skipping")
            return None
        cmd = [trtexec, f"--onnx={sub}", "--skipInference", f"--saveEngine={work / 'probe.engine'}"] + a.extra.split()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
            log = (r.stdout or "") + (r.stderr or "")
            ok = r.returncode == 0 and "NVRTC" not in log
        except subprocess.TimeoutExpired:
            log, ok = "timeout", False
        (work / f"cut_{i}.log").write_text(log, encoding="utf-8", errors="replace")
        print(f"  cut after node {i:4d} {nodes[i].op_type:22s} {nodes[i].name[:50]:50s} -> {'ok' if ok else 'FAIL'}")
        return ok

    print("checking the full graph first ...")
    full = probe(len(cand) - 1)
    if full:
        print("The full graph builds with trtexec: the failure is specific to the runner's build settings, not the graph.")
        return
    lo, hi = 0, len(cand) - 1          # invariant: hi fails; find the smallest failing prefix
    while lo < hi:
        mid = (lo + hi) // 2
        r = probe(mid)
        if r is None:                  # cannot cut here: move on to the next candidate
            lo = mid + 1
        elif r:
            lo = mid + 1
        else:
            hi = mid
    n = nodes[cand[lo]]
    print("\n==> first failing prefix ends at:")
    print(f"    node index {cand[lo]}, op {n.op_type}, name {n.name}")
    print(f"    inputs {list(n.input)}  outputs {list(n.output)}")
    print("    (the culprit is this node or the op fused with it; send me this output)")


if __name__ == "__main__":
    sys.exit(main())
