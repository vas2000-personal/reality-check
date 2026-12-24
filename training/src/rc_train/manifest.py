"""Dataset manifests: one JSON line per stored image, with hashes.

Record fields:

- ``path``: relative to the data root (``img/<source>/<sha[:2]>/<sha>.png``)
- ``sha256``: hash of the stored (normalized) file
- ``src_sha256``: hash of the original bytes as downloaded
- ``source``: dataset key (see ``sources.py``)
- ``generator``: ``real`` or the generator name (``stylegan``, ``sd15``, ...)
- ``label``: ``ai`` or ``real``
- ``group``: leakage group (identity / origin image); every record of a group
  lands in the same split
- ``split``: ``train``, ``val`` or ``eval``
- ``origin``: real-photo origin or fake generator family (see field comment)
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

SPLITS = ("train", "val", "eval")
LABELS = ("ai", "real")


@dataclass(frozen=True)
class Record:
    path: str
    sha256: str
    src_sha256: str
    source: str
    generator: str
    label: str
    group: str
    split: str
    width: int
    height: int
    # reals: where the photo comes from (ffhq, wiki, imagenet, ...);
    # fakes: generator family (gan, faceswap, inpaint, t2i, video)
    origin: str = ""

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"bad label {self.label!r}")
        if self.split not in SPLITS:
            raise ValueError(f"bad split {self.split!r}")
        if (self.label == "real") != (self.generator == "real"):
            raise ValueError(f"label/generator mismatch: {self.label}/{self.generator}")

    @property
    def y(self) -> int:
        """1 = AI, 0 = real."""
        return 1 if self.label == "ai" else 0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def group_split(group: str, val_pct: int = 8, eval_pct: int = 12, salt: str = "rc-v1") -> str:
    """Deterministic split from the group key (for sources without official splits)."""
    bucket = int(hashlib.sha256(f"{salt}:{group}".encode()).hexdigest()[:8], 16) % 100
    if bucket < eval_pct:
        return "eval"
    if bucket < eval_pct + val_pct:
        return "val"
    return "train"


def write(records: Iterable[Record], path: Path) -> str:
    """Write sorted JSONL; returns the manifest file's sha256."""
    rows = sorted(records, key=lambda r: (r.split, r.source, r.path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(asdict(r), sort_keys=True) + "\n")
    tmp.replace(path)
    return sha256_file(path)


def read(path: Path) -> list[Record]:
    with path.open() as f:
        return [Record(**json.loads(line)) for line in f if line.strip()]


def iter_split(records: Iterable[Record], split: str) -> Iterator[Record]:
    return (r for r in records if r.split == split)


def check_leakage(records: Iterable[Record]) -> list[str]:
    """Problems: a group or an identical source file in more than one split."""
    group_splits: dict[str, set[str]] = {}
    src_splits: dict[str, set[str]] = {}
    for r in records:
        group_splits.setdefault(f"{r.source}:{r.group}", set()).add(r.split)
        src_splits.setdefault(r.src_sha256, set()).add(r.split)
    problems = [f"group {g} in {sorted(s)}" for g, s in group_splits.items() if len(s) > 1]
    problems += [f"file {h[:12]} in {sorted(s)}" for h, s in src_splits.items() if len(s) > 1]
    return problems


def dedupe_across_splits(records: list[Record]) -> list[Record]:
    """Drop exact duplicates (same original bytes) from all but the first split.

    Priority eval > val > train, so the eval set stays intact.
    """
    rank = {"eval": 0, "val": 1, "train": 2}
    keep: dict[str, str] = {}
    for r in sorted(records, key=lambda r: rank[r.split]):
        keep.setdefault(r.src_sha256, r.split)
    seen: set[tuple[str, str]] = set()
    out = []
    for r in records:
        key = (r.src_sha256, r.split)
        if keep[r.src_sha256] == r.split and key not in seen:
            seen.add(key)
            out.append(r)
    return out


def verify(root: Path, records: Iterable[Record]) -> list[str]:
    """Re-hash stored files; returns mismatches / missing paths."""
    bad = []
    for r in records:
        p = root / r.path
        if not p.is_file():
            bad.append(f"missing {r.path}")
        elif sha256_file(p) != r.sha256:
            bad.append(f"sha mismatch {r.path}")
    return bad


def counts(records: Iterable[Record]) -> dict[str, dict[str, int]]:
    c: dict[str, Counter[str]] = {}
    for r in records:
        c.setdefault(r.split, Counter())[f"{r.source}/{r.generator}"] += 1
    return {s: dict(sorted(v.items())) for s, v in sorted(c.items())}
