"""Model manifest, loader and the default NumPy inference backend.

The rest of the app only talks to the :class:`Predictor` protocol, so the
model can be replaced by changing ``RC_MODEL_DIR`` (a directory holding
``model.json`` plus weights).

Backends:

- ``numpy`` (default, used in the container): the original ``VerifierCNN``
  re-implemented with NumPy, reading ``cnn_weights.npz`` (exported from the
  original ``cnn_weights.pth``; parity with PyTorch is covered by tests).
  Keeps PyTorch (~1.3 GB) out of the runtime image.
- ``torch``: the original PyTorch module on ``cnn_weights.pth``; needs the
  optional ``torch`` dependency group. Supports ``RC_DEVICE=cuda``.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from pydantic import BaseModel, Field

FloatArray = npt.NDArray[np.float32]


class ModelManifest(BaseModel):
    name: str
    version: str
    architecture: str = "verifier_cnn"
    weights: str
    sha256: str
    weights_npz: str
    npz_sha256: str
    input_size: int = Field(gt=0)
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    labels: list[str]
    temperature: float = Field(default=1.0, gt=0)
    notes: str = ""


class ModelLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelInfo:
    name: str
    version: str
    sha256: str
    backend: str
    device: str


class Predictor(Protocol):
    info: ModelInfo
    input_size: int

    def predict_p_ai(self, images: list[Image.Image]) -> list[float]: ...

    def gradcam(self, image: Image.Image) -> FloatArray: ...


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def to_array(images: list[Image.Image], m: ModelManifest) -> FloatArray:
    """Squash-resize to a square (like the training pipeline), normalize, NCHW float32."""
    size = (m.input_size, m.input_size)
    arr = np.stack(
        [
            np.asarray(img.convert("RGB").resize(size, Image.Resampling.BILINEAR), np.float32)
            for img in images
        ]
    )
    mean = np.asarray(m.mean, np.float32)
    std = np.asarray(m.std, np.float32)
    out = (arr / np.float32(255.0) - mean) / std
    return np.ascontiguousarray(out.transpose(0, 3, 1, 2), dtype=np.float32)


def softmax(logits: FloatArray) -> FloatArray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    out: FloatArray = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    return out


def conv3x3(x: FloatArray, w: FloatArray, b: FloatArray) -> FloatArray:
    """Conv2d(kernel 3, stride 1, padding 1). x: NCHW, w: OI33."""
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = sliding_window_view(padded, (3, 3), axis=(2, 3))  # N C H W 3 3
    out: FloatArray = np.einsum("nchwkl,ockl->nohw", win, w, optimize=True)
    return (out + b[None, :, None, None]).astype(np.float32)


def relu(x: FloatArray) -> FloatArray:
    return np.maximum(x, 0, dtype=np.float32)


def maxpool2(x: FloatArray) -> FloatArray:
    n, c, h, w = x.shape
    out: FloatArray = x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))
    return out


class NumpyPredictor:
    """NumPy implementation of ``VerifierCNN`` (see ``torch_backend.py``)."""

    def __init__(self, params: dict[str, FloatArray], manifest: ModelManifest) -> None:
        self.p = params
        self.manifest = manifest
        self.input_size = manifest.input_size
        self.ai_index = manifest.labels.index("ai")
        self.info = ModelInfo(manifest.name, manifest.version, manifest.sha256, "numpy", "cpu")

    def features_and_logits(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        p = self.p
        for i in (1, 2, 3):
            x = maxpool2(relu(conv3x3(x, p[f"conv{i}.weight"], p[f"conv{i}.bias"])))
        feat = relu(conv3x3(x, p["conv4.weight"], p["conv4.bias"]))
        flat = maxpool2(feat).reshape(feat.shape[0], -1)
        logits = flat @ p["fc1.weight"].T + p["fc1.bias"]
        return feat, logits.astype(np.float32)

    def predict_p_ai(self, images: list[Image.Image]) -> list[float]:
        if not images:
            return []
        _, logits = self.features_and_logits(to_array(images, self.manifest))
        probs = softmax(logits / np.float32(self.manifest.temperature))
        return [float(v) for v in probs[:, self.ai_index]]

    def gradcam(self, image: Image.Image) -> FloatArray:
        """Evidence map on conv4 for the predicted class, HxW in [0, 1].

        HiResCAM-style (gradient x activation, summed over channels) on the
        margin logit[c] - mean(other logits). Because the head is max-pool +
        linear, this is exactly each position's contribution to that margin.
        Plain Grad-CAM (channel-averaged gradients) is all zero for most AI
        fixtures with this model. The gradient is the fc1 row difference,
        routed by max-pool to the first maximum of each 2x2 window (the
        element PyTorch picks).
        """
        feat, logits = self.features_and_logits(to_array([image], self.manifest))
        cls = int(logits[0].argmax())
        f = feat[0]  # C H W
        c, h, w = f.shape
        fc = self.p["fc1.weight"]
        row = fc[cls] - (fc.sum(axis=0) - fc[cls]) / (fc.shape[0] - 1)
        grad_pooled = row.reshape(c, h // 2, w // 2)
        win = (
            f.reshape(c, h // 2, 2, w // 2, 2)
            .transpose(0, 1, 3, 2, 4)
            .reshape(c, h // 2, w // 2, 4)
        )
        arg = win.argmax(axis=-1)
        grad_win = np.zeros_like(win)
        np.put_along_axis(grad_win, arg[..., None], grad_pooled[..., None], axis=-1)
        grad = grad_win.reshape(c, h // 2, w // 2, 2, 2).transpose(0, 1, 3, 2, 4).reshape(c, h, w)
        cam: FloatArray = np.maximum((grad * f).sum(axis=0), 0).astype(np.float32)
        peak = float(cam.max())
        return (cam / peak if peak > 0 else cam).astype(np.float32)


EXPECTED_SHAPES = {
    "conv1.weight": (8, 3, 3, 3),
    "conv1.bias": (8,),
    "conv2.weight": (16, 8, 3, 3),
    "conv2.bias": (16,),
    "conv3.weight": (32, 16, 3, 3),
    "conv3.bias": (32,),
    "conv4.weight": (64, 32, 3, 3),
    "conv4.bias": (64,),
    "fc1.weight": (2, 64 * 8 * 8),
    "fc1.bias": (2,),
}


# verifier_cnn: the v0 student CNN (this module). npgraph: exported op-list
# graphs such as model v1 (graph_backend.py).
ARCHITECTURES = ("verifier_cnn", "npgraph")


def read_manifest(model_dir: Path) -> ModelManifest:
    path = model_dir / "model.json"
    try:
        manifest = ModelManifest.model_validate(json.loads(path.read_text()))
    except (OSError, ValueError) as exc:
        raise ModelLoadError(f"cannot read manifest {path}: {exc}") from exc
    if manifest.architecture not in ARCHITECTURES:
        raise ModelLoadError(f"unknown architecture {manifest.architecture!r}")
    if "ai" not in manifest.labels:
        raise ModelLoadError("manifest labels must include 'ai'")
    return manifest


def verified_file(model_dir: Path, name: str, expected_sha: str) -> Path:
    path = model_dir / name
    if not path.is_file():
        raise ModelLoadError(f"weights file not found: {path}")
    digest = sha256_file(path)
    if digest != expected_sha:
        raise ModelLoadError(f"sha256 mismatch for {name}: {digest} != {expected_sha}")
    return path


def verified_bytes(model_dir: Path, name: str, expected_sha: str) -> bytes:
    """Read a weights file and check its sha256.

    If ``name`` is missing, its numbered parts (``name.part-000``, ``-001``,
    ...) are joined instead. Some upload paths (the Vercel API driven by an
    agent) limit the size of one file, so a deployment may ship the weights
    split; the hash is checked on the joined bytes either way.
    """
    path = model_dir / name
    if path.is_file():
        data = path.read_bytes()
    else:
        parts = sorted(model_dir.glob(f"{name}.part-[0-9][0-9][0-9]"))
        if not parts:
            raise ModelLoadError(f"weights file not found: {path}")
        data = b"".join(p.read_bytes() for p in parts)
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha:
        raise ModelLoadError(f"sha256 mismatch for {name}: {digest} != {expected_sha}")
    return data


def load_numpy(model_dir: Path) -> NumpyPredictor:
    m = read_manifest(model_dir)
    if m.architecture != "verifier_cnn":
        raise ModelLoadError(f"load_numpy expects verifier_cnn, got {m.architecture!r}")
    path = model_dir / m.weights_npz
    blob = verified_bytes(model_dir, m.weights_npz, m.npz_sha256)
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        params = {k: np.ascontiguousarray(data[k], dtype=np.float32) for k in data.files}
    shapes = {k: v.shape for k, v in params.items()}
    if shapes != EXPECTED_SHAPES:
        raise ModelLoadError(f"unexpected parameter shapes in {path.name}: {shapes}")
    return NumpyPredictor(params, m)


def load_predictor(model_dir: Path, backend: str = "numpy", device: str = "cpu") -> Predictor:
    if backend == "numpy":
        if device == "cuda":
            raise ModelLoadError("RC_DEVICE=cuda needs RC_BACKEND=torch")
        m = read_manifest(model_dir)
        if m.architecture == "npgraph":
            from .graph_backend import load_graph

            return load_graph(verified_bytes(model_dir, m.weights_npz, m.npz_sha256), m)
        return load_numpy(model_dir)
    if backend == "torch":
        if read_manifest(model_dir).architecture != "verifier_cnn":
            raise ModelLoadError("RC_BACKEND=torch supports only verifier_cnn models")
        try:
            from .torch_backend import load_torch
        except ImportError as exc:
            raise ModelLoadError("RC_BACKEND=torch but torch is not installed") from exc
        return load_torch(model_dir, device)
    raise ModelLoadError(f"unknown backend {backend!r}")
