from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reality_api.config import API_ROOT
from reality_api.model import ModelLoadError, NumpyPredictor, load_numpy, load_predictor
from reality_api.preprocess import sniff_format, square_crop_box

from .conftest import AI, REAL

MODEL_DIR = API_ROOT / "models" / "v0"
ALL = REAL + AI


def test_param_count_and_labels(predictor: NumpyPredictor) -> None:
    assert sum(v.size for v in predictor.p.values()) == 32_722
    assert predictor.ai_index == 0


def test_batch_equals_single(predictor: NumpyPredictor) -> None:
    imgs = [Image.open(p).convert("RGB") for p in (REAL[0], AI[0])]
    batch = predictor.predict_p_ai(imgs)
    single = [predictor.predict_p_ai([i])[0] for i in imgs]
    assert batch == pytest.approx(single, abs=1e-6)
    assert predictor.predict_p_ai([]) == []


def test_gradcam_shape_and_range(predictor: NumpyPredictor) -> None:
    cam = predictor.gradcam(Image.open(AI[0]).convert("RGB"))
    assert cam.shape == (16, 16)
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) == pytest.approx(1.0)


# --- parity with the original PyTorch model ----------------------------------


@pytest.fixture(scope="module")
def torch_predictor() -> object:
    pytest.importorskip("torch")
    from reality_api.torch_backend import load_torch

    return load_torch(MODEL_DIR)


def test_numpy_matches_torch_probs(predictor: NumpyPredictor, torch_predictor: object) -> None:
    from reality_api.torch_backend import TorchPredictor

    assert isinstance(torch_predictor, TorchPredictor)
    imgs = [Image.open(p).convert("RGB") for p in ALL]
    np_probs = predictor.predict_p_ai(imgs)
    t_probs = torch_predictor.predict_p_ai(imgs)
    assert np_probs == pytest.approx(t_probs, abs=1e-5)
    # Same logits too (probabilities saturate, logits do not).
    img = Image.open(AI[3]).convert("RGB")
    import torch

    from reality_api.model import to_array

    arr = to_array([img], predictor.manifest)
    with torch.inference_mode():
        t_logits = torch_predictor.model(torch.from_numpy(arr)).numpy()
    _, n_logits = predictor.features_and_logits(arr)
    np.testing.assert_allclose(n_logits, t_logits, rtol=1e-4, atol=1e-4)


def test_numpy_matches_torch_gradcam(predictor: NumpyPredictor, torch_predictor: object) -> None:
    from reality_api.torch_backend import TorchPredictor

    assert isinstance(torch_predictor, TorchPredictor)
    for p in (REAL[0], AI[0], AI[3]):
        img = Image.open(p).convert("RGB")
        np.testing.assert_allclose(
            predictor.gradcam(img), torch_predictor.gradcam(img), rtol=1e-3, atol=1e-4
        )


def test_npz_matches_pth(torch_predictor: object) -> None:
    from reality_api.torch_backend import TorchPredictor

    assert isinstance(torch_predictor, TorchPredictor)
    npz = load_numpy(MODEL_DIR)
    for k, v in torch_predictor.model.state_dict().items():
        np.testing.assert_array_equal(npz.p[k], v.numpy())


# --- loader ------------------------------------------------------------------


def _copy_model(tmp_path: Path) -> Path:
    dst = tmp_path / "m"
    shutil.copytree(MODEL_DIR, dst)
    return dst


@pytest.mark.parametrize("key", ["sha256", "npz_sha256"])
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_sha_mismatch_rejected(tmp_path: Path, key: str, backend: str) -> None:
    if backend == "torch":
        pytest.importorskip("torch")
    if (backend, key) in {("numpy", "sha256"), ("torch", "npz_sha256")}:
        pytest.skip("hash not used by this backend")
    d = _copy_model(tmp_path)
    manifest = json.loads((d / "model.json").read_text())
    manifest[key] = "0" * 64
    (d / "model.json").write_text(json.dumps(manifest))
    with pytest.raises(ModelLoadError, match="sha256 mismatch"):
        load_predictor(d, backend)


def test_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="manifest"):
        load_predictor(tmp_path)


def test_unknown_backend() -> None:
    with pytest.raises(ModelLoadError, match="unknown backend"):
        load_predictor(MODEL_DIR, "tensorflow")


def test_cuda_needs_torch_backend() -> None:
    with pytest.raises(ModelLoadError, match="RC_BACKEND=torch"):
        load_predictor(MODEL_DIR, "numpy", "cuda")


def test_cuda_requested_without_gpu() -> None:
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("CUDA present")
    with pytest.raises(ModelLoadError, match="CUDA"):
        load_predictor(MODEL_DIR, "torch", "cuda")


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


def test_export_npz_roundtrip(tmp_path: Path, torch_predictor: object) -> None:
    from reality_api.torch_backend import export_npz

    d = _copy_model(tmp_path)
    (d / "cnn_weights.npz").unlink()
    export_npz(d)
    fresh = load_numpy(d)
    orig = load_numpy(MODEL_DIR)
    for k, v in orig.p.items():
        np.testing.assert_array_equal(fresh.p[k], v)
