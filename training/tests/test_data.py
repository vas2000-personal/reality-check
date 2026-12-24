"""Manifests, splits, transforms, sampling weights and metrics."""

from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rc_train import manifest as mf
from rc_train.data import balanced_weights
from rc_train.metrics import accuracy, ece, fit_temperature, roc_auc
from rc_train.prepare import store, take_quota
from rc_train.transforms import (
    PERTURBATIONS,
    TrainAugment,
    normalize_for_storage,
    squash,
    to_chw,
)


def rec(
    i: int,
    split: str = "train",
    label: str = "ai",
    source: str = "s",
    gen: str | None = None,
    group: str | None = None,
    src: str | None = None,
) -> mf.Record:
    gen = gen or ("real" if label == "real" else "g")
    return mf.Record(
        path=f"img/{i}.png",
        sha256=f"{i:064x}",
        src_sha256=src or f"{i:064x}",
        source=source,
        generator=gen,
        label=label,
        group=group or str(i),
        split=split,
        width=10,
        height=10,
    )


def jpeg_bytes(w: int, h: int, seed: int = 0) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=90)
    return buf.getvalue()


# ---------------------------------------------------------------- manifest


def test_record_validation() -> None:
    with pytest.raises(ValueError):
        rec(0, label="fake")
    with pytest.raises(ValueError):
        rec(0, split="test")
    with pytest.raises(ValueError):
        rec(0, label="real", gen="sd")


def test_write_read_roundtrip(tmp_path: Path) -> None:
    rs = [rec(i, split=s) for i, s in enumerate(["eval", "train", "val"])]
    sha = mf.write(rs, tmp_path / "m.jsonl")
    assert sha == mf.sha256_file(tmp_path / "m.jsonl")
    back = mf.read(tmp_path / "m.jsonl")
    assert sorted(back, key=lambda r: r.path) == sorted(rs, key=lambda r: r.path)
    # deterministic: same records, any order -> same file
    assert mf.write(list(reversed(rs)), tmp_path / "m2.jsonl") == sha


def test_group_split_deterministic_and_proportional() -> None:
    splits = [mf.group_split(f"id{i}", 8, 12) for i in range(20000)]
    assert splits == [mf.group_split(f"id{i}", 8, 12) for i in range(20000)]
    frac = {s: splits.count(s) / len(splits) for s in mf.SPLITS}
    assert abs(frac["eval"] - 0.12) < 0.01 and abs(frac["val"] - 0.08) < 0.01


def test_leakage_detected() -> None:
    assert mf.check_leakage([rec(1, "train", group="a"), rec(2, "train", group="a")]) == []
    assert mf.check_leakage([rec(1, "train", group="a"), rec(2, "eval", group="a")])
    assert mf.check_leakage([rec(1, "train", src="f" * 64), rec(2, "val", src="f" * 64)])


def test_dedupe_prefers_eval() -> None:
    a, b = rec(1, "train", src="e" * 64), rec(2, "eval", src="e" * 64)
    assert mf.dedupe_across_splits([a, b, rec(3, "train")]) == [b, rec(3, "train")]


def test_store_and_verify(tmp_path: Path) -> None:
    data = jpeg_bytes(600, 400)
    r = store(
        tmp_path,
        "s",
        data,
        {"label": "ai", "generator": "g", "origin": "t2i", "group": "x", "split": "train"},
    )
    assert r is not None and r.src_sha256 == mf.sha256_bytes(data)
    assert min(r.width, r.height) == 256
    assert mf.verify(tmp_path, [r]) == []
    (tmp_path / r.path).write_bytes(b"x")
    assert mf.verify(tmp_path, [r]) == [f"sha mismatch {r.path}"]
    assert (
        store(
            tmp_path,
            "s",
            b"not an image",
            {"label": "ai", "generator": "g", "group": "y", "split": "train"},
        )
        is None
    )


def test_take_quota() -> None:
    items = [(b"", {"label": lab}) for lab in ["ai", "real"] * 10]
    got = list(take_quota(iter(items), lambda f: f["label"], {"ai": 3, "real": 2}))
    assert [f["label"] for _, f in got].count("ai") == 3
    assert [f["label"] for _, f in got].count("real") == 2


# ---------------------------------------------------------------- transforms


def test_normalize_for_storage() -> None:
    big = Image.new("RGBA", (1000, 3000))
    out = normalize_for_storage(big)
    assert out.mode == "RGB"
    assert out.size[0] == 256 and abs(out.size[1] / out.size[0] - 4 / 3) < 0.01
    small = Image.new("RGB", (100, 120))
    assert normalize_for_storage(small).size == (100, 120)


def test_train_augment_shape_and_determinism() -> None:
    img = Image.open(io.BytesIO(jpeg_bytes(300, 256)))
    aug = TrainAugment(224, p_jpeg=1.0, p_resize=1.0, p_blur=1.0)
    a = aug(img, random.Random(1))
    b = aug(img, random.Random(1))
    assert a.size == (224, 224) and a.mode == "RGB"
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_to_chw_matches_api_preprocessing() -> None:
    from reality_api.model import ModelManifest, to_array

    from rc_train.transforms import IMAGENET_MEAN, IMAGENET_STD

    img = Image.open(io.BytesIO(jpeg_bytes(300, 260)))
    m = ModelManifest(
        name="x",
        version="1",
        weights="w",
        sha256="0",
        weights_npz="n",
        npz_sha256="0",
        input_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        labels=["ai", "real"],
    )
    np.testing.assert_allclose(to_chw(squash(img, 224)), to_array([img], m)[0], atol=1e-6)


@pytest.mark.parametrize("name", list(PERTURBATIONS))
def test_perturbations_keep_rgb(name: str) -> None:
    img = Image.open(io.BytesIO(jpeg_bytes(256, 256))).convert("RGB")
    out = PERTURBATIONS[name](img)
    assert out.mode == "RGB" and min(out.size) >= 64


# ---------------------------------------------------------------- sampling + metrics


def test_balanced_weights() -> None:
    rs = (
        [rec(i, label="ai", source="a", gen="g1") for i in range(90)]
        + [rec(100 + i, label="ai", source="a", gen="g2") for i in range(10)]
        + [rec(200 + i, label="real", source="a") for i in range(30)]
        + [rec(300 + i, label="real", source="b") for i in range(5)]
    )
    w = balanced_weights(rs, {"a": 1.0, "b": 1.0})
    assert w.sum() == pytest.approx(1.0)
    labels = np.array([r.label for r in rs])
    assert w[labels == "ai"].sum() == pytest.approx(0.5)
    g2 = np.array([r.generator == "g2" for r in rs])
    assert w[g2].sum() == pytest.approx(0.5 * np.sqrt(10) / (np.sqrt(10) + np.sqrt(90)))
    src_b = np.array([r.source == "b" for r in rs])
    assert w[src_b].sum() == pytest.approx(0.25)


def test_auc_known_values() -> None:
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc([0, 1], [0.5, 0.5]) == 0.5
    assert roc_auc([1, 1], [0.1, 0.2]) is None
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = rng.random(2000) + 0.3 * y
    # brute-force pairwise AUC
    pos, neg = p[y == 1], p[y == 0]
    brute = (pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()
    assert roc_auc(y, p) == pytest.approx(brute)


def test_accuracy_and_ece() -> None:
    assert accuracy([1, 0, 1], [0.9, 0.2, 0.4]) == pytest.approx(2 / 3)
    assert ece([1, 0], [1.0, 0.0]) == pytest.approx(0.0)
    assert ece([0, 0], [0.9, 0.9]) == pytest.approx(0.9)


def test_fit_temperature_recovers_scale() -> None:
    rng = np.random.default_rng(0)
    true_margin = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-true_margin))).astype(int)
    t = fit_temperature(true_margin * 3.0, y)  # over-confident by 3x
    assert t == pytest.approx(3.0, rel=0.1)
