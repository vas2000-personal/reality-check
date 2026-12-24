"""Measure how much the model's AI score moves under common image degradations.

Runs on CPU with the API's own inference code (``reality_api``), so run it from
the api environment:

    cd api
    uv run python ../tools/robustness_eval.py                  # v0, writes docs/eval/
    uv run python ../tools/robustness_eval.py --model-dir PATH --name v1 --backend numpy

Each fixture image is scored as stored (baseline) and after each perturbation:
JPEG re-encode at quality 95/75/50, resize to 0.5x, center crop (central 80%
per side), and a PNG -> JPEG conversion (lossless PNG round trip, then JPEG
q90, as an editor "Save as JPEG" would do). Both API paths are measured:
``whole`` (no face crop) and ``crop`` (largest face, the API's default margin).

Output: ``robustness-<name>.json`` (all per-image scores) and
``robustness-<name>.md`` (summary tables) in ``--out-dir``.

Only images already in the repo are used (api/tests/fixtures); nothing is
downloaded. The fixture set is tiny (10 real + 10 StyleGAN), so these numbers
show sensitivity, not accuracy on real-world data.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import platform
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURES = ROOT / "api" / "tests" / "fixtures"
DEFAULT_MODEL = ROOT / "api" / "models" / "v0"
DEFAULT_OUT = ROOT / "docs" / "eval"
LABELS = ("real", "ai")
# Matches reality_api.main._verdict: confidence below 0.7 is "uncertain".
UNCERTAIN_BELOW = 0.7
LOGIT_EPS = 1e-7

Transform = Callable[[Image.Image], Image.Image]


def _jpeg(quality: int) -> Transform:
    def run(img: Image.Image) -> Image.Image:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    return run


def _resize(factor: float) -> Transform:
    def run(img: Image.Image) -> Image.Image:
        size = (max(1, round(img.width * factor)), max(1, round(img.height * factor)))
        return img.resize(size, Image.Resampling.BICUBIC)

    return run


def _center_crop(keep: float) -> Transform:
    def run(img: Image.Image) -> Image.Image:
        w, h = round(img.width * keep), round(img.height * keep)
        left, top = (img.width - w) // 2, (img.height - h) // 2
        return img.crop((left, top, left + w, top + h))

    return run


def _png_to_jpeg(img: Image.Image) -> Image.Image:
    png = io.BytesIO()
    img.convert("RGB").save(png, "PNG")
    png.seek(0)
    return _jpeg(90)(Image.open(png).convert("RGB"))


TRANSFORMS: dict[str, Transform] = {
    "baseline": lambda img: img,
    "jpeg_q95": _jpeg(95),
    "jpeg_q75": _jpeg(75),
    "jpeg_q50": _jpeg(50),
    "resize_0.5x": _resize(0.5),
    "center_crop_0.8": _center_crop(0.8),
    "png_to_jpeg_q90": _png_to_jpeg,
}


@dataclass
class Sample:
    path: Path
    label: str
    image: Image.Image


def load_samples(fixtures: Path) -> list[Sample]:
    out = []
    for label in LABELS:
        for path in sorted((fixtures / label).glob("*")):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                with Image.open(path) as im:
                    out.append(Sample(path, label, im.convert("RGB")))
    if not out:
        raise SystemExit(f"no images under {fixtures}/{{real,ai}}")
    return out


def _logit(p: float) -> float:
    p = min(max(p, LOGIT_EPS), 1 - LOGIT_EPS)
    return math.log(p / (1 - p))


def summarize(labels: list[str], base: list[float], scores: list[float]) -> dict[str, Any]:
    """Accuracy and score-shift statistics for one transform vs. the baseline."""
    n = len(scores)
    pred = ["ai" if p > 0.5 else "real" for p in scores]
    base_pred = ["ai" if p > 0.5 else "real" for p in base]
    shift = [s - b for s, b in zip(scores, base, strict=True)]
    lshift = [_logit(s) - _logit(b) for s, b in zip(scores, base, strict=True)]

    def by(label: str, values: list[float]) -> float | None:
        vals = [v for v, lab in zip(values, labels, strict=True) if lab == label]
        return sum(vals) / len(vals) if vals else None

    correct = [p == lab for p, lab in zip(pred, labels, strict=True)]
    return {
        "n": n,
        "accuracy": sum(correct) / n,
        "accuracy_real": by("real", [float(c) for c in correct]),
        "accuracy_ai": by("ai", [float(c) for c in correct]),
        "mean_p_ai_real": by("real", scores),
        "mean_p_ai_ai": by("ai", scores),
        "mean_shift_real": by("real", shift),
        "mean_shift_ai": by("ai", shift),
        "mean_abs_shift": sum(abs(s) for s in shift) / n,
        "max_abs_shift": max(abs(s) for s in shift),
        "mean_abs_logit_shift": sum(abs(s) for s in lshift) / n,
        "flips_vs_baseline": sum(p != b for p, b in zip(pred, base_pred, strict=True)),
        "uncertain": sum(max(p, 1 - p) < UNCERTAIN_BELOW for p in scores),
    }


def evaluate(
    predictor: Any,
    samples: list[Sample],
    modes: list[str],
    margin: float,
    transforms: dict[str, Transform] | None = None,
) -> dict[str, Any]:
    from reality_api.preprocess import face_crop

    transforms = transforms or TRANSFORMS
    labels = [s.label for s in samples]
    results: dict[str, Any] = {}
    for mode in modes:
        per: dict[str, dict[str, Any]] = {}
        for name, fn in transforms.items():
            imgs, found = [], []
            for s in samples:
                img = fn(s.image)
                if mode == "crop":
                    fc = face_crop(img, margin=margin)
                    img, ok = fc.image, fc.found
                else:
                    ok = None
                imgs.append(img)
                found.append(ok)
            scores = [float(p) for p in predictor.predict_p_ai(imgs)]
            per[name] = {"scores": scores, "face_found": found}
        base = per["baseline"]["scores"]
        results[mode] = {
            name: {
                **summarize(labels, base, d["scores"]),
                "faces_found": None if mode == "whole" else sum(bool(f) for f in d["face_found"]),
                "per_image": [
                    {"file": s.path.name, "label": s.label, "p_ai": p, "face": f}
                    for s, p, f in zip(samples, d["scores"], d["face_found"], strict=True)
                ],
            }
            for name, d in per.items()
        }
    return results


def _fmt(v: Any, pct: bool = False) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.0%}" if pct else f"{v:.4f}"
    return str(v)


def to_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines = [
        f"# Robustness eval: {meta['name']}",
        "",
        f"Model `{meta['model']}` ({meta['model_dir']}), backend `{meta['backend']}`, CPU. "
        f"Fixtures: {meta['n_real']} real + {meta['n_ai']} AI from `{meta['fixtures']}`. "
        f"Generated {meta['generated']} by `tools/robustness_eval.py`.",
        "",
        "Shift = p_ai(perturbed) - p_ai(baseline), averaged per class. Logit shift uses "
        f"log(p/(1-p)) with p clipped to [{LOGIT_EPS}, 1-{LOGIT_EPS}]; it shows movement "
        "that saturated probabilities hide. Flips = images whose real/AI call changed vs. "
        f"baseline. Uncertain = confidence below {UNCERTAIN_BELOW} (the UI's \"too close to "
        'call" band).',
        "",
        "n=20 is far too small for accuracy claims; read this as a sensitivity check.",
    ]
    for mode, rows in report["results"].items():
        title = (
            "Whole image (no face crop)"
            if mode == "whole"
            else (f"Face crop (margin {meta['margin']})")
        )
        lines += [
            "",
            f"## {title}",
            "",
            "| Transform | Acc | Acc real | Acc AI | Mean shift real | Mean shift AI "
            "| Mean abs logit shift | Max abs shift | Flips | Uncertain |"
            + (" Faces |" if mode == "crop" else ""),
            "|---|---|---|---|---|---|---|---|---|---|" + ("---|" if mode == "crop" else ""),
        ]
        for name, r in rows.items():
            cells = [
                name,
                _fmt(r["accuracy"], True),
                _fmt(r["accuracy_real"], True),
                _fmt(r["accuracy_ai"], True),
                f"{r['mean_shift_real']:+.4f}",
                f"{r['mean_shift_ai']:+.4f}",
                f"{r['mean_abs_logit_shift']:.2f}",
                _fmt(r["max_abs_shift"]),
                str(r["flips_vs_baseline"]),
                str(r["uncertain"]),
            ]
            if mode == "crop":
                cells.append(f"{r['faces_found']}/{r['n']}")
            lines.append("| " + " | ".join(cells) + " |")
        misses = {
            name: [
                f"{x['file']} ({x['p_ai']:.3f})"
                for x in r["per_image"]
                if (x["p_ai"] > 0.5) != (x["label"] == "ai")
            ]
            for name, r in rows.items()
        }
        lines += ["", "Misses:", ""]
        lines += [f"- {k}: {', '.join(v) if v else 'none'}" for k, v in misses.items()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--name", default=None, help="report name (default: model dir name)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--modes", default="whole,crop")
    ap.add_argument("--margin", type=float, default=None, help="default: API setting")
    args = ap.parse_args(argv)

    from reality_api.config import Settings
    from reality_api.model import load_predictor, read_manifest

    margin = Settings().face_margin if args.margin is None else args.margin
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if bad := set(modes) - {"whole", "crop"}:
        ap.error(f"unknown modes: {sorted(bad)}")
    manifest = read_manifest(args.model_dir)
    predictor = load_predictor(args.model_dir, args.backend, "cpu")
    samples = load_samples(args.fixtures)
    name = args.name or args.model_dir.name

    def rel(p: Path) -> str:
        try:
            return p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return str(p)

    report = {
        "meta": {
            "name": name,
            "model": f"{manifest.name} {manifest.version}",
            "model_dir": rel(args.model_dir),
            "backend": args.backend,
            "fixtures": rel(args.fixtures),
            "n_real": sum(s.label == "real" for s in samples),
            "n_ai": sum(s.label == "ai" for s in samples),
            "margin": margin,
            "transforms": list(TRANSFORMS),
            "generated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "python": platform.python_version(),
        },
        "results": evaluate(predictor, samples, modes, margin),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    js = args.out_dir / f"robustness-{name}.json"
    md = args.out_dir / f"robustness-{name}.md"
    js.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md.write_text(to_markdown(report), encoding="utf-8")
    print(md.read_text(encoding="utf-8"))
    print(f"wrote {js} and {md}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
