"""Train the v1 detector from a YAML config. Resumes from ``<out>/last.pt``.

    uv run python -m rc_train.train configs/v1.yaml

Phases: ``freeze_epochs`` with only the head trained (backbone frozen,
BatchNorm in eval mode), then full fine-tuning with AdamW + cosine decay.
Mixed precision, gradient accumulation, periodic checkpoints, a wall-clock
cap and a CPU temperature guard (pauses while the package is too hot).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from . import manifest as mf
from .data import ImageSet, epoch_indices
from .metrics import fit_temperature, roc_auc, summary
from .model import Detector, param_groups, set_backbone_trainable
from .transforms import TrainAugment


@dataclass
class Config:
    run_name: str
    data_root: str
    manifest: str
    out_dir: str
    input_size: int = 224
    batch_size: int = 32
    accum_steps: int = 2
    epochs: int = 12
    freeze_epochs: int = 1
    samples_per_epoch: int = 40000
    lr_head: float = 1e-3
    lr_backbone: float = 3e-4
    weight_decay: float = 0.05
    warmup_steps: int = 200
    label_smoothing: float = 0.05
    amp: bool = True
    workers: int = 3
    seed: int = 1234
    source_weights: dict[str, float] = field(default_factory=dict)
    augment: dict[str, Any] = field(default_factory=dict)
    ckpt_every_min: float = 15.0
    max_wall_hours: float = 6.0
    max_cpu_c: float = 93.0
    resume_cpu_c: float = 85.0
    val_max: int = 4000

    @classmethod
    def load(cls, path: Path) -> Config:
        return cls(**yaml.safe_load(path.read_text()))


def cpu_temp_c() -> float | None:
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (hw / "name").read_text().strip() in ("coretemp", "k10temp"):
                return int((hw / "temp1_input").read_text()) / 1000.0
        except OSError:
            continue
    return None


def thermal_guard(cfg: Config, log, stopped=lambda: False) -> float:
    """Block while CPU >= max; returns seconds paused."""
    t = cpu_temp_c()
    if t is None or t < cfg.max_cpu_c:
        return 0.0
    start = time.monotonic()
    log({"event": "thermal_pause", "cpu_c": t})
    while (t := cpu_temp_c()) is not None and t > cfg.resume_cpu_c and not stopped():
        time.sleep(10)
    paused = time.monotonic() - start
    log({"event": "thermal_resume", "cpu_c": t, "paused_s": round(paused, 1)})
    return paused


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        with torch.autocast(
            device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"
        ):
            logits = model(x.to(device, non_blocking=True))
        out.append(logits.float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    cfg = Config.load(args.config)
    out = Path(cfg.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    root = Path(cfg.data_root).expanduser()
    logf = (out / "log.jsonl").open("a")

    def log(d: dict[str, Any]) -> None:
        d = {"t": round(time.time(), 1), **d}
        logf.write(json.dumps(d) + "\n")
        logf.flush()
        print(json.dumps(d), flush=True)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    records = mf.read(Path(cfg.manifest).expanduser())
    train_recs = list(mf.iter_split(records, "train"))
    val_recs = list(mf.iter_split(records, "val"))
    rng = random.Random(cfg.seed)
    if len(val_recs) > cfg.val_max:
        val_recs = rng.sample(val_recs, cfg.val_max)
    train_set = ImageSet(
        root, train_recs, cfg.input_size, TrainAugment(cfg.input_size, **cfg.augment), cfg.seed
    )
    val_set = ImageSet(root, val_recs, cfg.input_size)
    val_loader = DataLoader(val_set, batch_size=64, num_workers=cfg.workers, pin_memory=True)

    model = Detector(pretrained=True).to(device)
    steps_per_epoch = cfg.samples_per_epoch // (cfg.batch_size * cfg.accum_steps)
    total_steps = steps_per_epoch * cfg.epochs
    opt = torch.optim.AdamW(param_groups(model, cfg.lr_backbone, cfg.lr_head, cfg.weight_decay))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, cfg.warmup_steps, total_steps)
    )
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp and device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    state = {"step": 0, "epoch": 0, "best_auc": -1.0, "wall_s": 0.0}
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        state.update({k: ck[k] for k in state})
        log({"event": "resume", **state})
    log(
        {
            "event": "start",
            "device": str(device),
            "train": len(train_recs),
            "val": len(val_recs),
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "counts": mf.counts(train_recs + val_recs),
        }
    )

    def save(path: Path, extra: dict[str, Any] | None = None) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                **state,
                "config": cfg.__dict__,
                "run_name": cfg.run_name,
                "input_size": cfg.input_size,
                **(extra or {}),
            },
            tmp,
        )
        tmp.replace(path)

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    t0 = time.monotonic()
    wall0 = state["wall_s"]
    last_ckpt = time.monotonic()
    while state["epoch"] < cfg.epochs and not stop["flag"]:
        epoch = state["epoch"]
        frozen = epoch < cfg.freeze_epochs
        model.train()
        set_backbone_trainable(model, not frozen, keep_bn_frozen=frozen)
        train_set.epoch = epoch
        idx = epoch_indices(
            train_recs,
            steps_per_epoch * cfg.batch_size * cfg.accum_steps,
            cfg.source_weights,
            cfg.seed + epoch,
        )
        # resume mid-epoch: skip the samples already used in this epoch
        done = (state["step"] - epoch * steps_per_epoch) * cfg.accum_steps * cfg.batch_size
        loader = DataLoader(
            train_set,
            batch_size=cfg.batch_size,
            sampler=idx[done:],
            num_workers=cfg.workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=False,
            prefetch_factor=2,
        )
        run_loss, n_loss, t_ep = 0.0, 0, time.monotonic()
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                loss = loss_fn(model(x), y) / cfg.accum_steps
            scaler.scale(loss).backward()
            run_loss += loss.item() * cfg.accum_steps
            n_loss += 1
            if (i + 1) % cfg.accum_steps:
                continue
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            state["step"] += 1
            state["wall_s"] = wall0 + time.monotonic() - t0
            if state["step"] % 50 == 0:
                log(
                    {
                        "step": state["step"],
                        "epoch": epoch,
                        "loss": round(run_loss / n_loss, 4),
                        "lr": sched.get_last_lr()[0],
                        "frozen": frozen,
                        "cpu_c": cpu_temp_c(),
                        "img_s": round(n_loss * cfg.batch_size / (time.monotonic() - t_ep), 1),
                    }
                )
                run_loss, n_loss, t_ep = 0.0, 0, time.monotonic()
            thermal_guard(
                cfg, log, lambda: stop["flag"]
            )  # every step; paused time counts toward the wall cap
            if time.monotonic() - last_ckpt > cfg.ckpt_every_min * 60:
                save(last)
                last_ckpt = time.monotonic()
            if state["wall_s"] > cfg.max_wall_hours * 3600 or stop["flag"]:
                stop["flag"] = True
                break
        else:
            state["epoch"] += 1
            logits, ys = predict_logits(model, val_loader, device, cfg.amp)
            margin = logits[:, 0] - logits[:, 1]
            y_ai = (ys == 0).astype(int)  # label index 0 = ai
            auc = roc_auc(y_ai, 1 / (1 + np.exp(-margin)))
            s = summary(y_ai, 1 / (1 + np.exp(-margin)))
            log({"event": "val", "epoch": state["epoch"], "step": state["step"], **s})
            if auc is not None and auc > state["best_auc"]:
                state["best_auc"] = auc
                save(out / "best.pt", {"temperature": fit_temperature(margin, y_ai)})
                log({"event": "best", "auc": auc})
            save(last)
            last_ckpt = time.monotonic()
            continue
        break
    save(last)
    log({"event": "stop", "reason": "signal_or_wall" if stop["flag"] else "done", **state})


if __name__ == "__main__":
    main()
