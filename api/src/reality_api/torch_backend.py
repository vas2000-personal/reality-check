"""Original PyTorch model (optional backend; needs the ``torch`` dependency group).

Also exports the PyTorch weights to the ``.npz`` file used by the default
NumPy backend::

    uv run --group torch python -m reality_api.torch_backend export models/v0
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from .model import (
    FloatArray,
    ModelInfo,
    ModelLoadError,
    ModelManifest,
    read_manifest,
    sha256_file,
    to_array,
    verified_file,
)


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


class TorchPredictor:
    def __init__(self, model: VerifierCNN, manifest: ModelManifest, device: torch.device) -> None:
        self.model = model.to(device).eval()
        self.manifest = manifest
        self.device = device
        self.input_size = manifest.input_size
        self.ai_index = manifest.labels.index("ai")
        self.info = ModelInfo(
            manifest.name, manifest.version, manifest.sha256, "torch", device.type
        )

    def _tensor(self, images: list[Image.Image]) -> torch.Tensor:
        return torch.from_numpy(to_array(images, self.manifest)).to(self.device)

    def predict_p_ai(self, images: list[Image.Image]) -> list[float]:
        if not images:
            return []
        with torch.inference_mode():
            logits = self.model(self._tensor(images)) / self.manifest.temperature
            probs = torch.softmax(logits, dim=1)[:, self.ai_index]
        return [float(p) for p in probs.cpu()]

    def gradcam(self, image: Image.Image) -> FloatArray:
        with torch.enable_grad():
            feat, logits = self.model.features_and_logits(self._tensor([image]))
            cls = int(logits.argmax(dim=1).item())
            others = torch.cat([logits[0, :cls], logits[0, cls + 1 :]])
            (grad,) = torch.autograd.grad(logits[0, cls] - others.mean(), feat)
        # Same evidence map as NumpyPredictor.gradcam (gradient x activation).
        cam = torch.relu((grad * feat).sum(dim=1))[0].detach().cpu().numpy()
        peak = float(cam.max())
        return (cam / peak if peak > 0 else cam).astype(np.float32)


def resolve_device(choice: str) -> torch.device:
    if choice == "cuda" or (choice == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise ModelLoadError("RC_DEVICE=cuda but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cpu")


def load_state(path: Path) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = torch.load(path, map_location="cpu", weights_only=True)
    return state


def load_torch(model_dir: Path, device: str = "cpu") -> TorchPredictor:
    m = read_manifest(model_dir)
    model = VerifierCNN()
    model.load_state_dict(load_state(verified_file(model_dir, m.weights, m.sha256)))
    return TorchPredictor(model, m, resolve_device(device))


def export_npz(model_dir: Path) -> None:
    """Write ``cnn_weights.npz`` from the .pth and record its sha256 in model.json."""
    manifest_path = model_dir / "model.json"
    raw = json.loads(manifest_path.read_text())
    pth = model_dir / raw["weights"]
    if sha256_file(pth) != raw["sha256"]:
        raise ModelLoadError(f"sha256 mismatch for {pth.name}")
    state = load_state(pth)
    VerifierCNN().load_state_dict(state)  # validates keys and shapes
    name = raw.get("weights_npz", "cnn_weights.npz")
    arrays = {k: v.numpy().astype(np.float32) for k, v in state.items()}
    np.savez(model_dir / name, allow_pickle=False, **arrays)
    raw["weights_npz"] = name
    raw["npz_sha256"] = sha256_file(model_dir / name)
    manifest_path.write_text(json.dumps(raw, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "export":
        sys.exit("usage: python -m reality_api.torch_backend export MODEL_DIR")
    export_npz(Path(sys.argv[2]))
