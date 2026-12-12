#!/usr/bin/env bash
# Train the sub-millisecond student (--fast, OPTIMIZATION_PLAN.md B1+B2+B3) with the same settings as
# co1impostor_s50k_a60_r2 (README 2: assets2, gpuzstd, --compile, --multires), only the architecture differs.
#
#   ./train_fast.sh smoke        # 300-step check of the whole path (data, train, validate, checkpoint), ~2-3 min after data load
#   ./train_fast.sh 0            # full 50k-step run, seed 0  -> runs/fast_s50k_a60_seed0
#   ./train_fast.sh 1            # second seed (the plan asks for >= 2 seeds)
#   ./train_fast.sh 0 --steps 20000    # anything after the seed is passed through (later flags override earlier ones)
#
# Each run has its own --out_dir, so the baseline checkpoints in runs/impostor are never touched.
# The first run in a new out_dir recalibrates the assets once (cached afterwards in <out_dir>/calib_cache).
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-0}"; shift || true
COMMON=(--data_root assets2 --data_mode gpuzstd --cache_dir gpu_cache --compile --multires --fast)

echo "== selftest (--fast) =="
python3 train_neural_impostor.py --mode selftest --fast

if [ "$MODE" = "smoke" ]; then
  echo "== smoke run =="
  python3 train_neural_impostor.py --mode train "${COMMON[@]}" --out_dir runs/fast_smoke \
      --steps 300 --val_every 100 --save_every 100 --log_every 25 --val_batches 5 "$@"
else
  echo "== full run, seed $MODE =="
  python3 train_neural_impostor.py --mode train "${COMMON[@]}" --out_dir "runs/fast_s50k_a60_seed${MODE}" \
      --steps 50000 --seed "$MODE" "$@"
fi
