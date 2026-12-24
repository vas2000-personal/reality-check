#!/usr/bin/env bash
# Launch (or resume) a training run as a transient systemd user unit:
# survives SSH disconnects, runs at nice 15, memory capped below the box's
# overload guard. Usage: ./run_v1.sh [config] [unit-name]
set -euo pipefail
cd "$(dirname "$0")"
config=${1:-configs/v1.yaml}
unit=${2:-rc-train-v1}
uv sync --frozen -q
exec systemd-run --user --unit="$unit" --collect \
  --nice=15 \
  -p MemoryHigh=6G -p MemoryMax=7G -p CPUQuota=150% \
  -p WorkingDirectory="$PWD" \
  -p KillMode=mixed -p KillSignal=SIGTERM -p TimeoutStopSec=120 \
  "$PWD/.venv/bin/python" -m rc_train.train "$config"
