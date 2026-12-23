from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from reality_api.config import API_ROOT
from reality_api.model import ModelLoadError, TorchPredictor, load_predictor
from reality_api.preprocess import sniff_format, square_crop_box

from .conftest import AI, REAL

MODEL_DIR = API_ROOT / "models" / "v0"


def test_param_count_and_labels(predictor: TorchPredictor) -> None:
    assert sum(p.numel() for p in predictor.model.parameters()) == 32_722
    assert predictor.ai_index == 0


def test_batch_equals_single(predictor: TorchPredictor) -> None:
    imgs = [Image.open(p).convert("RGB") for p in (REAL[0], AI[0])]
    batch = predictor.predict_p_ai(imgs)
    single = [predictor.predict_p_ai([i])[0] for i in imgs]
    assert batch == pytest.approx(single, abs=1e-6)
    assert predictor.predict_p_ai([]) == []


def test_gradcam_shape_and_range(predictor: TorchPredictor) -> None:
    cam = predictor.gradcam(Image.open(AI[0]).convert("RGB"))
    assert cam.shape == (16, 16)
    assert float(cam.min()) >= 0.0 and float(cam.max()) <= 1.0


def _copy_model(tmp_path: Path) -> Path:
    dst = tmp_path / "m"
    shutil.copytree(MODEL_DIR, dst)
    return dst


def test_sha_mismatch_rejected(tmp_path: Path) -> None:
    d = _copy_model(tmp_path)
    manifest = json.loads((d / "model.json").read_text())
    manifest["sha256"] = "0" * 64
    (d / "model.json").write_text(json.dumps(manifest))
    with pytest.raises(ModelLoadError, match="sha256 mismatch"):
        load_predictor(d)


def test_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="manifest"):
        load_predictor(tmp_path)


def test_cuda_requested_without_gpu() -> None:
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA present")
    with pytest.raises(ModelLoadError, match="CUDA"):
        load_predictor(MODEL_DIR, "cuda")


def test_sniff_format() -> None:
    assert sniff_format(b"\xff\xd8\xff\xe0") == "JPEG"
    assert sniff_format(b"\x89PNG\r\n\x1a\nxxxx") == "PNG"
    assert sniff_format(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "WEBP"
    assert sniff_format(b"RIFF\x00\x00\x00\x00WAVEfmt ") is None
    assert sniff_format(b"GIF89a") is None


@pytest.mark.parametrize(
    ("face", "size", "expected"),
    [
        ((40, 40, 20, 20), (200, 200), (24, 24, 76, 76)),  # margin 0.8 -> side 52
        ((0, 0, 50, 50), (200, 100), (0, 0, 100, 100)),  # clamped to the shorter side
        ((180, 80, 20, 20), (200, 100), (148, 48, 200, 100)),  # shifted inside
    ],
)
def test_square_crop_box(
    face: tuple[int, int, int, int], size: tuple[int, int], expected: tuple[int, int, int, int]
) -> None:
    assert square_crop_box(face, *size, margin=0.8) == expected
