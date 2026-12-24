"""Export round trip: exported NumPy graph == torch model within tolerance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from reality_api.graph_backend import GraphPredictor
from reality_api.model import ModelLoadError, load_predictor, softmax, to_array

from rc_train.export import build_graph, export
from rc_train.model import Detector


@pytest.fixture(scope="module")
def model() -> Detector:
    torch.manual_seed(0)
    m = Detector(pretrained=False)
    # non-trivial BN statistics so folding is actually exercised
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.2, 0.2)
    return m.eval()


@pytest.fixture(scope="module")
def images() -> list[Image.Image]:
    rng = np.random.default_rng(0)
    out = []
    for w, h in ((256, 256), (300, 240), (224, 330)):
        arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        arr[: h // 2] //= 2  # some structure
        out.append(Image.fromarray(arr))
    return out


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory, model: Detector) -> Path:
    d = tmp_path_factory.mktemp("v1")
    export(model, d, temperature=1.7, split_mb=4)
    return d


def torch_probs(model: Detector, d: Path, images: list[Image.Image]) -> np.ndarray:
    from reality_api.model import read_manifest

    m = read_manifest(d)
    with torch.no_grad():
        logits = model(torch.from_numpy(to_array(images, m))).numpy()
    return softmax(logits / np.float32(m.temperature))[:, 0]


def test_numpy_matches_torch(model: Detector, exported: Path, images: list[Image.Image]) -> None:
    pred = load_predictor(exported)
    assert isinstance(pred, GraphPredictor)
    got = np.array(pred.predict_p_ai(images))
    want = torch_probs(model, exported, images)
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_logits_match(model: Detector, exported: Path, images: list[Image.Image]) -> None:
    pred = load_predictor(exported)
    x = to_array(images, pred.manifest)
    feat, logits = pred.features_and_logits(x)
    with torch.no_grad():
        tfeat = model.features(torch.from_numpy(x)).numpy()
        tlogits = model(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(feat, tfeat, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(logits, tlogits, rtol=1e-3, atol=1e-3)


def test_split_parts_load(exported: Path, images: list[Image.Image], tmp_path: Path) -> None:
    parts = sorted(exported.glob("model.npz.part-*"))
    assert len(parts) >= 2
    for f in [*parts, exported / "model.json"]:
        (tmp_path / f.name).write_bytes(f.read_bytes())
    a = load_predictor(tmp_path).predict_p_ai(images)
    b = load_predictor(exported).predict_p_ai(images)
    assert a == b


def test_gradcam(exported: Path, images: list[Image.Image]) -> None:
    cam = load_predictor(exported).gradcam(images[0])
    assert cam.shape == (7, 7)
    assert cam.dtype == np.float32
    assert cam.min() >= 0.0 and cam.max() <= 1.0


def test_manifest_fields(exported: Path) -> None:
    m = json.loads((exported / "model.json").read_text())
    assert m["architecture"] == "npgraph"
    assert m["labels"] == ["ai", "real"]
    assert m["input_size"] == 224
    assert m["temperature"] == 1.7


def test_sha_checked(exported: Path, tmp_path: Path) -> None:
    for f in ("model.json", "model.npz"):
        (tmp_path / f).write_bytes((exported / f).read_bytes())
    blob = bytearray((tmp_path / "model.npz").read_bytes())
    blob[-10] ^= 1
    (tmp_path / "model.npz").write_bytes(bytes(blob))
    with pytest.raises(ModelLoadError, match="sha256"):
        load_predictor(tmp_path)


def test_torch_backend_rejects_npgraph(exported: Path) -> None:
    with pytest.raises(ModelLoadError, match="verifier_cnn"):
        load_predictor(exported, backend="torch")


def test_graph_shape(model: Detector) -> None:
    graph, params = build_graph(model)
    assert [op["op"] for op in graph[-3:]] == ["cam", "gap", "linear"]
    assert sum(op["op"] == "push" for op in graph) == sum(op["op"] == "add" for op in graph)
    n_torch = sum(p.numel() for p in model.parameters())
    n_np = sum(v.size for v in params.values())
    assert n_np < n_torch  # BN folded away
