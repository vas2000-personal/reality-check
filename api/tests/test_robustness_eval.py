from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from reality_api.config import API_ROOT

TOOL = API_ROOT.parent / "tools" / "robustness_eval.py"


@pytest.fixture(scope="module")
def tool():  # type: ignore[no-untyped-def]
    if not TOOL.exists():
        pytest.skip("tools/ is not part of this checkout")
    spec = importlib.util.spec_from_file_location("robustness_eval", TOOL)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["robustness_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_transforms_keep_rgb_and_expected_size(tool) -> None:  # type: ignore[no-untyped-def]
    img = Image.new("RGB", (200, 100), (120, 80, 40))
    out = {name: fn(img) for name, fn in tool.TRANSFORMS.items()}
    assert out["resize_0.5x"].size == (100, 50)
    assert out["center_crop_0.8"].size == (160, 80)
    for name in ("jpeg_q95", "jpeg_q50", "png_to_jpeg_q90"):
        assert out[name].size == (200, 100) and out[name].mode == "RGB"


def test_summarize_counts_shifts_and_flips(tool) -> None:  # type: ignore[no-untyped-def]
    labels = ["real", "real", "ai", "ai"]
    base = [0.1, 0.2, 0.9, 0.8]
    moved = [0.1, 0.6, 0.7, 0.4]
    s = tool.summarize(labels, base, moved)
    assert s["accuracy"] == 0.5
    assert s["flips_vs_baseline"] == 2
    assert s["mean_shift_real"] == pytest.approx(0.2)
    assert s["mean_shift_ai"] == pytest.approx(-0.3)
    assert s["max_abs_shift"] == pytest.approx(0.4)
    assert s["uncertain"] == 2  # confidences 0.9, 0.6, 0.7, 0.6; 0.7 is not uncertain
    assert tool.summarize(labels, base, base)["mean_abs_logit_shift"] == 0


def test_cli_writes_json_and_markdown(tool, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    assert tool.main(["--out-dir", str(tmp_path), "--name", "t", "--modes", "whole"]) == 0
    report = json.loads((tmp_path / "robustness-t.json").read_text())
    rows = report["results"]["whole"]
    assert set(rows) == set(tool.TRANSFORMS)
    assert rows["baseline"]["n"] == 20
    assert rows["baseline"]["flips_vs_baseline"] == 0
    assert rows["baseline"]["accuracy"] >= 0.9  # v0 misses only tpdne_3 on the fixtures
    md = (tmp_path / "robustness-t.md").read_text()
    assert "| jpeg_q50 |" in md and "Misses:" in md
