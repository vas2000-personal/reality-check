# training/ — reAlity|check model v1 pipeline

Design and data licenses: [`docs/MODEL-V1.md`](../docs/MODEL-V1.md).

```
configs/data-v1.yaml    dataset counts, paths, disk budget
configs/v1.yaml         training run config
src/rc_train/
  sources.py            dataset registry (HF repo, license, notes)
  prepare.py            download / stream, normalize, hash, manifests, --combine
  manifest.py           Record, JSONL manifests, group splits, leakage + dedupe checks
  transforms.py         storage normalization, train augmentation, robustness perturbations
  data.py               torch Dataset + balanced epoch sampling
  model.py              MobileNetV3-Large detector, freeze / param groups
  train.py              AMP + grad accumulation, checkpoints, resume, wall cap, thermal guard
  export.py             BN folding -> model.npz (npgraph) + model.pt + model.json
  evaluate.py           v0 / v1 comparison, per-generator breakdown, JSON + Markdown
  metrics.py            AUC, accuracy, ECE, temperature fit
tests/                  pytest (no network, no dataset needed)
run_v1.sh               launch training as a niced systemd user unit
```

Python 3.12, deps pinned in `uv.lock` (torch / torchvision from the
PyTorch cu126 index; the API is a path dependency so evaluation and tests
use its real loader). On flex-core:

```sh
cd training
uv sync
uv run pytest

# 1. data (~13 GB incl. 5 GB raw zips; checks free space first)
uv run python -m rc_train.prepare --config configs/data-v1.yaml --dry-run
uv run python -m rc_train.prepare --config configs/data-v1.yaml          # all sources
uv run python -m rc_train.prepare --config configs/data-v1.yaml --combine

# 2. train (resumes from <out_dir>/last.pt if present)
./run_v1.sh configs/v1.yaml          # systemd-run --user, nice 15
journalctl --user -u rc-train-v1 -f  # or: tail -f ~/models/reality-check/runs/v1-run1/log.jsonl

# 3. export the best checkpoint (temperature from val is inside best.pt)
uv run python -m rc_train.export --ckpt ~/models/reality-check/runs/v1-run1/best.pt \
    --out ~/models/reality-check/v1

# 4. compare with v0
uv run python -m rc_train.evaluate --manifest ~/datasets/reality-check/v1/manifest.jsonl \
    --model v0=../api/models/v0 --model v1=~/models/reality-check/v1 \
    --out reports/v1-run1 --perturb all --torch-npgraph
```

Continue training: raise `epochs` (and/or `max_wall_hours`) in the config
and run `run_v1.sh` again; it resumes from `last.pt` (optimizer, scheduler
and scaler state included). Note the cosine schedule length depends on
`epochs`, so changing it mid-run re-shapes the remaining decay. For a
fresh run on more data, copy the config with a new `run_name` / `out_dir`.
