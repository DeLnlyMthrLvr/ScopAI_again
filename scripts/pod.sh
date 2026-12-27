#!/usr/bin/env bash
# The whole training job for a rented pod. It ends by itself, so that a pod with
# the restart policy "Restart on failure" stops billing for the GPU.
#
# Settings come from environment variables:
#   HOURS         training time (default 0.3, a cheap speed test)
#   RUN           run name (default "speedtest")
#   UPDATES       train for this many updates instead of HOURS; if both are set,
#                 the run ends at whichever comes first
#   ENVS, WIDTH   passed to train.py
#   EVERY         updates between evaluations (default 500; each takes about 8 s)
#   ARGS          more options for train.py
#   WANDB_API_KEY needed for logging and checkpoint uploads
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="/workspace/runs/${RUN:-speedtest}"
mkdir -p "$OUT"
if [ -f "$OUT/finished" ]; then
    echo "This run is already finished: $OUT"
    exit 0
fi
export PIP_CACHE_DIR=/tmp/pip
pip install -q -e ".[wandb]" "jax[cuda12]"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import jax; assert jax.default_backend() == 'gpu', 'JAX does not see the GPU'"
LENGTH=(--hours "${HOURS:-0.3}")
if [ -n "${UPDATES:-}" ]; then
    LENGTH=(--updates "$UPDATES" ${HOURS:+--hours "$HOURS"})
fi
# ARGS is split into words on purpose
python scripts/train.py --out "$OUT" "${LENGTH[@]}" --envs "${ENVS:-4096}" --width "${WIDTH:-256}" --every "${EVERY:-500}" --resume --wandb ${ARGS:-}
touch "$OUT/finished"
