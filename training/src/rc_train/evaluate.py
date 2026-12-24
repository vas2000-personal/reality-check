"""Evaluate one or more model directories on the eval split; JSON + Markdown report.

    uv run python -m rc_train.evaluate --manifest ~/datasets/reality-check/v1/manifest.jsonl \
        --model v0=../api/models/v0 --model v1=~/models/reality-check/v1 \
        --out reports/v1-eval [--perturb all] [--max-per-bucket 300]

Each model is run through the API's own loader (``reality_api.model``), so
preprocessing is exactly what production does. ``--torch-npgraph`` runs
npgraph models from their ``model.pt`` on the GPU instead (same
preprocessing; NumPy parity is checked on a sample and reported).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from reality_api.model import Predictor, load_predictor, read_manifest, softmax, to_array

from . import manifest as mf
from .metrics import summary
from .transforms import PERTURBATIONS


class TorchNpgraph:
    """Torch twin of an exported npgraph model (for speed on GPU)."""

    def __init__(self, model_dir: Path) -> None:
        import torch

        from .model import Detector

        self.torch = torch
        self.m = read_manifest(model_dir)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Detector(pretrained=False)
        self.net.load_state_dict(torch.load(model_dir / self.m.weights, map_location="cpu"))
        self.net.eval().to(self.dev)
        self.input_size = self.m.input_size

    def predict_p_ai(self, images: list[Image.Image]) -> list[float]:
        with self.torch.no_grad():
            x = self.torch.from_numpy(to_array(images, self.m)).to(self.dev)
            logits = self.net(x).float().cpu().numpy()
        p = softmax(logits / np.float32(self.m.temperature))
        return [float(v) for v in p[:, self.m.labels.index("ai")]]


def breakdown(recs: list[mf.Record], p: np.ndarray) -> dict[str, Any]:
    y = np.array([r.y for r in recs])
    real = y == 0
    out: dict[str, Any] = {"overall": summary(y, p)}
    for key, attr in (("generator", "generator"), ("family", "origin")):
        groups: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(recs):
            if r.label == "ai":
                groups[getattr(r, attr)].append(i)
        # each fake group vs all eval reals
        out[f"per_{key}"] = {
            g: summary(np.r_[y[idx], y[real]], np.r_[p[idx], p[real]])
            for g, idx in sorted(groups.items())
            for idx in [np.array(idx)]
        }
    origins: dict[str, list[int]] = defaultdict(list)
    sources: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        sources[r.source].append(i)
        if r.label == "real":
            origins[r.origin].append(i)
    out["per_real_origin"] = {o: summary(y[i], p[i]) for o, i in sorted(origins.items())}
    out["per_source"] = {s: summary(y[i], p[i]) for s, i in sorted(sources.items())}
    return out


def run_model(
    pred: Any, root: Path, recs: list[mf.Record], perturb: list[str], bs: int
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for name in perturb:
        fn = PERTURBATIONS[name]
        ps: list[float] = []
        t = time.monotonic()
        for i in range(0, len(recs), bs):
            batch = []
            for r in recs[i : i + bs]:
                with Image.open(root / r.path) as im:
                    batch.append(fn(im.convert("RGB")))
            ps += pred.predict_p_ai(batch)
        p = np.array(ps)
        res[name] = (
            breakdown(recs, p) if name == "clean" else {"overall": summary([r.y for r in recs], p)}
        )
        res[name]["seconds"] = round(time.monotonic() - t, 1)
        if name == "clean":
            res["_p_clean"] = p
        print(f"  {name}: {res[name]['overall']}", flush=True)
    return res


def fmt(v: Any) -> str:
    return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def markdown(results: dict[str, dict[str, Any]], meta: dict[str, Any]) -> str:
    models = list(results)
    L = [
        f"# Eval report\n\nManifest `{meta['manifest_sha256'][:16]}`, {meta['n']} eval images "
        f"({meta['n_ai']} AI, {meta['n_real']} real). Threshold 0.5. Generated {meta['date']}.\n"
    ]
    L.append("## Overall (clean)\n")
    L.append("| metric | " + " | ".join(models) + " |\n|---|" + "---|" * len(models))
    for k in ("auc", "acc", "tpr_ai", "tnr_real", "ece"):
        L.append(
            f"| {k} | " + " | ".join(fmt(results[m]["clean"]["overall"][k]) for m in models) + " |"
        )
    for sec, title in (
        ("per_family", "Per fake family (AUC vs all reals / TPR)"),
        ("per_generator", "Per generator (AUC vs all reals / TPR)"),
        ("per_source", "Per source (AUC / acc)"),
        ("per_real_origin", "Real images by origin (TNR = share called real)"),
    ):
        L.append(f"\n## {title}\n")
        keys = sorted({k for m in models for k in results[m]["clean"][sec]})
        L.append("| group | n | " + " | ".join(models) + " |\n|---|---|" + "---|" * len(models))
        for k in keys:
            cells = []
            for m in models:
                s = results[m]["clean"][sec].get(k)
                if s is None:
                    cells.append("-")
                elif sec == "per_real_origin":
                    cells.append(fmt(s["tnr_real"]))
                elif sec == "per_source":
                    cells.append(f"{fmt(s['auc'])} / {fmt(s['acc'])}")
                else:
                    cells.append(f"{fmt(s['auc'])} / {fmt(s['tpr_ai'])}")
            n = results[models[0]]["clean"][sec][k][
                "n_ai" if sec in ("per_family", "per_generator") else "n"
            ]
            L.append(f"| {k} | {n} | " + " | ".join(cells) + " |")
    perts = [p for p in results[models[0]] if p not in ("clean",) and not p.startswith("_")]
    if perts:
        L.append("\n## Robustness (overall AUC / acc)\n")
        L.append("| perturbation | " + " | ".join(models) + " |\n|---|" + "---|" * len(models))
        for p in ["clean", *perts]:
            L.append(
                f"| {p} | "
                + " | ".join(
                    f"{fmt(results[m][p]['overall']['auc'])} / "
                    f"{fmt(results[m][p]['overall']['acc'])}"
                    for m in models
                )
                + " |"
            )
    if meta.get("parity"):
        L.append(
            f"\n NumPy vs torch parity on {meta['parity']['n']} images: max |dp| = "
            f"{meta['parity']['max_abs_diff']:.2e}"
        )
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True, help="name=dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--perturb", default="clean", help="comma list or 'all'")
    ap.add_argument("--max-per-bucket", type=int, default=0, help="cap per (source, generator)")
    ap.add_argument("--torch-npgraph", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    recs = list(mf.iter_split(mf.read(args.manifest.expanduser()), "eval"))
    if args.max_per_bucket:
        rng = random.Random(args.seed)
        buckets: dict[tuple[str, str, str], list[mf.Record]] = defaultdict(list)
        for r in recs:
            buckets[(r.source, r.generator, r.origin)].append(r)
        recs = [
            r
            for b in buckets.values()
            for r in (rng.sample(b, args.max_per_bucket) if len(b) > args.max_per_bucket else b)
        ]
        recs.sort(key=lambda r: r.path)
    root = args.manifest.expanduser().parent
    perturb = list(PERTURBATIONS) if args.perturb == "all" else args.perturb.split(",")
    results: dict[str, dict[str, Any]] = {}
    meta: dict[str, Any] = {
        "manifest_sha256": mf.sha256_file(args.manifest.expanduser()),
        "date": time.strftime("%Y-%m-%d"),
        "n": len(recs),
        "n_ai": sum(r.y for r in recs),
        "n_real": sum(1 - r.y for r in recs),
        "perturbations": perturb,
        "models": {},
    }
    for spec in args.model:
        name, d = spec.split("=", 1)
        mdir = Path(d).expanduser()
        man = read_manifest(mdir)
        pred: Predictor | TorchNpgraph
        if args.torch_npgraph and man.architecture == "npgraph":
            pred = TorchNpgraph(mdir)
            npy = load_predictor(mdir)
            sample = recs[:: max(1, len(recs) // 64)][:64]
            imgs = [Image.open(root / r.path).convert("RGB") for r in sample]
            diff = np.abs(np.array(pred.predict_p_ai(imgs)) - np.array(npy.predict_p_ai(imgs)))
            meta["parity"] = {"n": len(sample), "max_abs_diff": float(diff.max())}
        else:
            pred = load_predictor(mdir)
        meta["models"][name] = {
            "dir": str(mdir),
            "name": man.name,
            "version": man.version,
            "sha256": man.sha256,
            "npz_sha256": man.npz_sha256,
            "architecture": man.architecture,
            "temperature": man.temperature,
        }
        print(f"model {name}: {man.name} {man.version}", flush=True)
        results[name] = run_model(pred, root, recs, perturb, args.batch)
    args.out.mkdir(parents=True, exist_ok=True)
    clean_ps = {m: results[m].pop("_p_clean") for m in results}
    np.savez_compressed(
        args.out / "scores.npz",
        paths=np.array([r.path for r in recs]),
        y=np.array([r.y for r in recs]),
        **clean_ps,
    )
    (args.out / "report.json").write_text(
        json.dumps({"meta": meta, "results": results}, indent=1) + "\n"
    )
    (args.out / "report.md").write_text(markdown(results, meta))
    print((args.out / "report.md").read_text())


if __name__ == "__main__":
    main()
