"""Download, normalize and index the v1 datasets.

    uv run python -m rc_train.prepare --config configs/data-v1.yaml [--source NAME] [--dry-run]
    uv run python -m rc_train.prepare --config configs/data-v1.yaml --combine

Per source this writes ``<root>/manifests/<source>.jsonl``; ``--combine``
merges them, drops cross-split duplicates, checks leakage and writes
``<root>/manifest.jsonl`` plus ``<root>/manifest.summary.json``.

Images are stored normalized (``transforms.normalize_for_storage``: RGB,
short side <= 256, lossless PNG) at ``img/<source>/<sha[:2]>/<sha>.png``.
Parquet sources are streamed row group by row group (nothing raw is kept);
DeepFakeFace zips are downloaded once to ``<raw>/``.
Re-running skips images already stored.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from . import manifest as mf
from .sources import SOURCES, Source
from .transforms import normalize_for_storage, png_bytes

Image.MAX_IMAGE_PIXELS = 80_000_000

Item = tuple[bytes, dict[str, Any]]  # original bytes, record fields (no path/hashes/size)


def store(root: Path, source: str, data: bytes, fields: dict[str, Any]) -> mf.Record | None:
    src_sha = mf.sha256_bytes(data)
    try:
        with Image.open(io.BytesIO(data)) as im:
            img = normalize_for_storage(im)
    except Exception as exc:  # corrupt / unsupported image
        print(f"skip {fields.get('group')}: {exc}")
        return None
    if min(img.size) < 64:
        return None
    png = png_bytes(img)
    sha = mf.sha256_bytes(png)
    rel = f"img/{source}/{sha[:2]}/{sha}.png"
    path = root / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(png)
        tmp.replace(path)
    return mf.Record(
        path=rel,
        sha256=sha,
        src_sha256=src_sha,
        source=source,
        width=img.size[0],
        height=img.size[1],
        **fields,
    )


# ---------------------------------------------------------------- parquet sources


def iter_parquet(repo: str, path: str, columns: list[str]) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    with fs.open(f"datasets/{repo}/{path}", block_size=8 << 20) as fh:
        f = pq.ParquetFile(fh)
        for rg in range(f.metadata.num_row_groups):
            yield from f.read_row_group(rg, columns=columns).to_pylist()


def list_files(repo: str, pattern: str) -> list[str]:
    from huggingface_hub import HfFileSystem

    base = f"datasets/{repo}/"
    return sorted(p.removeprefix(base) for p in HfFileSystem().glob(base + pattern))


def take_quota(
    rows: Iterator[Item], quota: Callable[[dict[str, Any]], str | None], caps: dict[str, int]
) -> Iterator[Item]:
    """Pass items whose bucket (``quota(fields)``) is still under its cap."""
    seen: Counter[str] = Counter()
    for data, fields in rows:
        b = quota(fields)
        if b is None or seen[b] >= caps.get(b, caps.get("*", 0)):
            continue
        seen[b] += 1
        yield data, fields
        if all(seen[k] >= v for k, v in caps.items() if k != "*") and "*" not in caps:
            return


def faces140k_items(src: Source, cfg: dict[str, Any]) -> Iterator[Item]:
    split_map = {"train": "train", "validation": "val", "test": "eval"}
    for hf_split, ours in split_map.items():
        n = cfg["per_class"][ours]
        files = list_files(f"{src.repo}@{src.revision}", f"data/{hf_split}-*.parquet")[
            : cfg.get("max_files", 1)
        ]

        def rows(files=files, ours=ours, hf_split=hf_split) -> Iterator[Item]:
            for path in files:
                for i, row in enumerate(
                    iter_parquet(f"{src.repo}@{src.revision}", path, ["image", "label"])
                ):
                    fake = row["label"] == 1
                    yield (
                        row["image"]["bytes"],
                        {
                            "label": "ai" if fake else "real",
                            "generator": "stylegan" if fake else "real",
                            "origin": "gan" if fake else "ffhq",
                            "group": f"{hf_split}:{path.rsplit('/', 1)[-1]}:{i}",
                            "split": ours,
                        },
                    )

        yield from take_quota(rows(), lambda f: f["label"], {"ai": n, "real": n})


OPENFAKE_FAMILY = {"video": "video"}


def openfake_items(src: Source, cfg: dict[str, Any]) -> Iterator[Item]:
    cols = ["image", "label", "model", "type", "row_id"]
    for hf_split, ours in (("train", "train"), ("validation", "val"), ("test", "eval")):
        sc = cfg["splits"][ours]
        files = list_files(f"{src.repo}@{src.revision}", f"core/{hf_split}-*.parquet")
        files = random.Random(cfg.get("seed", 0)).sample(files, min(sc["files"], len(files)))

        def rows(files=files, ours=ours) -> Iterator[Item]:
            for path in files:
                for row in iter_parquet(f"{src.repo}@{src.revision}", path, cols):
                    real = row["label"] == "real"
                    model = str(row["model"]).lower()
                    yield (
                        row["image"]["bytes"],
                        {
                            "label": "real" if real else "ai",
                            "generator": "real" if real else model,
                            "origin": model
                            if real
                            else OPENFAKE_FAMILY.get(str(row["type"]).lower(), "t2i"),
                            "group": str(row["row_id"]),
                            "split": ours,
                        },
                    )

        def bucket(f: dict[str, Any]) -> str:
            return "real:" + f["origin"] if f["label"] == "real" else "ai:" + f["generator"]

        caps = {"*": sc["per_bucket"]}
        yield from take_quota(rows(), bucket, caps)


# ---------------------------------------------------------------- DeepFakeFace


DFF_KINDS = {  # zip -> (generator, family)
    "wiki": ("real", "wiki"),
    "inpainting": ("sd-inpainting", "inpaint"),
    "insight": ("insightface-swap", "faceswap"),
    "text2img": ("sd1.5-t2i", "t2i"),
}


def download(url: str, dest: Path) -> Path:
    import urllib.request

    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"download {url} -> {dest}")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, 8 << 20)
    tmp.replace(dest)
    return dest


def dff_items(src: Source, cfg: dict[str, Any], raw: Path) -> Iterator[Item]:
    zips = {
        k: zipfile.ZipFile(
            download(
                f"https://huggingface.co/datasets/{src.repo}/resolve/{src.revision}/{k}.zip",
                raw / "deepfakeface" / f"{k}.zip",
            )
        )
        for k in DFF_KINDS
    }
    # identity = IMDB-WIKI person id (file stem before the birth date); all
    # four versions of a photo share it, and so does every photo of a person.
    by_id: dict[str, list[str]] = defaultdict(list)
    for name in zips["wiki"].namelist():
        if name.endswith(".jpg"):
            by_id[name.rsplit("/", 1)[-1].split("_", 1)[0]].append(name.split("/", 1)[1])
    ids = sorted(by_id)
    random.Random(cfg.get("seed", 0)).shuffle(ids)
    for pid in ids[: cfg["identities"]]:
        split = mf.group_split(f"dff:{pid}", cfg.get("val_pct", 8), cfg.get("eval_pct", 12))
        for rel in by_id[pid]:
            for kind, (gen, family) in DFF_KINDS.items():
                try:
                    data = zips[kind].read(f"{kind}/{rel}")
                except KeyError:
                    continue
                yield (
                    data,
                    {
                        "label": "real" if gen == "real" else "ai",
                        "generator": gen,
                        "origin": family,
                        "group": pid,
                        "split": split,
                    },
                )


# ---------------------------------------------------------------- driver


def free_bytes(path: Path) -> int:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free


def run_source(name: str, cfg: dict[str, Any], root: Path, raw: Path, workers: int) -> None:
    from huggingface_hub import HfApi

    src = SOURCES[name]
    src = replace(src, revision=HfApi().dataset_info(src.repo).sha or "main")
    scfg = cfg["sources"][name]
    if name == "faces140k":
        items = faces140k_items(src, scfg)
    elif name == "openfake":
        items = openfake_items(src, scfg)
    elif name == "deepfakeface":
        items = dff_items(src, scfg, raw)
    else:
        raise KeyError(name)
    out = root / "manifests" / f"{name}.jsonl"
    recs: list[mf.Record] = []
    with ThreadPoolExecutor(workers) as pool:
        futs = []
        for data, fields in items:
            futs.append(pool.submit(store, root, name, data, fields))
            if len(futs) >= workers * 8:
                recs += [r for f in futs if (r := f.result())]
                futs = []
                if len(recs) % 2000 < workers * 8:
                    print(f"{name}: {len(recs)} stored")
        recs += [r for f in futs if (r := f.result())]
    sha = mf.write(recs, out)
    meta = {
        "source": name,
        "revision": src.revision,
        "records": len(recs),
        "manifest_sha256": sha,
        "config": scfg,
        "counts": mf.counts(recs),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1))


def combine(root: Path) -> None:
    recs: list[mf.Record] = []
    revisions = {}
    for p in sorted((root / "manifests").glob("*.jsonl")):
        recs += mf.read(p)
        revisions[p.stem] = json.loads(p.with_suffix(".meta.json").read_text())["revision"]
    before = len(recs)
    recs = mf.dedupe_across_splits(recs)
    problems = mf.check_leakage(recs)
    if problems:
        raise SystemExit(f"leakage: {problems[:10]} ({len(problems)} total)")
    sha = mf.write(recs, root / "manifest.jsonl")
    size = sum((root / r.path).stat().st_size for r in recs)
    summary = {
        "records": len(recs),
        "dropped_duplicates": before - len(recs),
        "manifest_sha256": sha,
        "bytes": size,
        "counts": mf.counts(recs),
        "sources": {
            k: {**SOURCES[k].card(), "revision": revisions[k]}
            for k in sorted({r.source for r in recs})
        },
    }
    (root / "manifest.summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(
        json.dumps(
            {k: summary[k] for k in ("records", "dropped_duplicates", "manifest_sha256", "bytes")}
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--source", action="append")
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the size estimate and exit")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    root = Path(cfg["root"]).expanduser()
    raw = Path(cfg["raw"]).expanduser()
    if args.combine:
        combine(root)
        return
    names = args.source or list(cfg["sources"])
    est = sum(SOURCES[n].estimate_bytes(cfg["sources"][n]) for n in names)
    free = free_bytes(root)
    budget = cfg.get("max_free_fraction", 0.6) * free
    print(
        f"estimate {est / 1e9:.1f} GB on disk, free {free / 1e9:.1f} GB, "
        f"budget {budget / 1e9:.1f} GB"
    )
    if est > budget:
        raise SystemExit("estimate exceeds the disk budget; lower the counts in the config")
    if args.dry_run:
        return
    for n in names:
        run_source(n, cfg, root, raw, args.workers)


if __name__ == "__main__":
    main()
