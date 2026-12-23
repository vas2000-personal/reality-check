"""Model definition, manifest and loader.

The rest of the app only talks to the :class:`Predictor` protocol, so the
model can be replaced by changing ``RC_MODEL_DIR`` (a directory holding
``model.json`` plus the weights file).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel, Field
from torch import nn


class ModelManifest(BaseModel):
    name: str
    version: str
    architecture: str = "verifier_cnn"
    weights: str
    sha256: str
    input_size: int = Field(gt=0)
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    labels: list[str]
    temperature: float = Field(default=1.0, gt=0)
    notes: str = ""


class VerifierCNN(nn.Module):
    """Original reAlity|check CNN: 4 x (conv3x3, ReLU, maxpool2), then linear."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 8 * 8, 2)

    def features_and_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the last conv activation (before pooling, for Grad-CAM) and logits."""
        for conv in (self.conv1, self.conv2, self.conv3):
            x = self.pool(self.relu(conv(x)))
        feat = self.relu(self.conv4(x))
        logits = self.fc1(self.pool(feat).flatten(1))
        return feat, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features_and_logits(x)[1]


class ModelLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelInfo:
    name: str
    version: str
    sha256: str
    device: str


class Predictor(Protocol):
    info: ModelInfo
    input_size: int

    def predict_p_ai(self, images: list[Image.Image]) -> list[float]: ...

    def gradcam(self, image: Image.Image) -> np.ndarray: ...


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


class TorchPredictor:
    def __init__(self, model: VerifierCNN, manifest: ModelManifest, device: torch.device) -> None:
        self.model = model.to(device).eval()
        self.manifest = manifest
        self.device = device
        self.input_size = manifest.input_size
        self.ai_index = manifest.labels.index("ai")
        self.info = ModelInfo(manifest.name, manifest.version, manifest.sha256, device.type)
        self._mean = torch.tensor(manifest.mean, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(manifest.std, device=device).view(1, 3, 1, 1)

    def to_tensor(self, images: list[Image.Image]) -> torch.Tensor:
        """Resize (squash, like the training pipeline) to a square, normalize, stack."""
        size = (self.input_size, self.input_size)
        arrs = [
            np.asarray(img.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
            for img in images
        ]
        batch = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).to(self.device) / 255.0
        return (batch - self._mean) / self._std

    def predict_p_ai(self, images: list[Image.Image]) -> list[float]:
        if not images:
            return []
        with torch.inference_mode():
            logits = self.model(self.to_tensor(images)) / self.manifest.temperature
            probs = torch.softmax(logits, dim=1)[:, self.ai_index]
        return [float(p) for p in probs.cpu()]

    def gradcam(self, image: Image.Image) -> np.ndarray:
        """Grad-CAM for the predicted class on conv4. Returns HxW floats in [0, 1]."""
        x = self.to_tensor([image])
        with torch.enable_grad():
            feat, logits = self.model.features_and_logits(x)
            cls = int(logits.argmax(dim=1).item())
            (grad,) = torch.autograd.grad(logits[0, cls], feat)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * feat).sum(dim=1))[0].detach().cpu().numpy()
        peak = float(cam.max())
        return (cam / peak if peak > 0 else cam).astype(np.float32)


def resolve_device(choice: str) -> torch.device:
    if choice == "cuda" or (choice == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise ModelLoadError("RC_DEVICE=cuda but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cpu")


def load_predictor(model_dir: Path, device: str = "cpu") -> TorchPredictor:
    manifest_path = model_dir / "model.json"
    try:
        manifest = ModelManifest.model_validate(json.loads(manifest_path.read_text()))
    except (OSError, ValueError) as exc:
        raise ModelLoadError(f"cannot read manifest {manifest_path}: {exc}") from exc
    if manifest.architecture != "verifier_cnn":
        raise ModelLoadError(f"unknown architecture {manifest.architecture!r}")
    if "ai" not in manifest.labels:
        raise ModelLoadError("manifest labels must include 'ai'")
    weights = model_dir / manifest.weights
    if not weights.is_file():
        raise ModelLoadError(f"weights file not found: {weights}")
    digest = sha256_file(weights)
    if digest != manifest.sha256:
        raise ModelLoadError(f"sha256 mismatch for {weights.name}: {digest} != {manifest.sha256}")
    model = VerifierCNN()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return TorchPredictor(model, manifest, resolve_device(device))
