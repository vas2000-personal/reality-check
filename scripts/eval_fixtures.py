"""Evaluate api/models/v0/cnn_weights.pth on the face fixtures.

Usage: python scripts/eval_fixtures.py [fixtures_dir] [--crop]

Mirrors the preprocessing of the original Flask api/app.py (Resize 128x128, ToTensor,
Normalize with the hard-coded mean/std). Label convention:
softmax index 0 = "AI-generated", index 1 = "real".
--crop first crops the largest Haar-cascade face (with 30% margin), which is
what the planned backend will do. Requires torch, torchvision, pillow
(+ opencv-python-headless for --crop).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


class VerifierCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 8 * 8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in (self.conv1, self.conv2, self.conv3, self.conv4):
            x = self.pool(self.relu(conv(x)))
        return self.fc1(x.flatten(1))


TRANSFORM = T.Compose(
    [
        T.Resize((128, 128)),
        T.ToTensor(),
        T.Normalize((0.5647, 0.4770, 0.4273), (0.2724, 0.2619, 0.2676)),
    ]
)


def face_crop(img: Image.Image) -> tuple[Image.Image, bool]:
    import cv2
    import numpy as np

    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    if len(faces) == 0:
        return img, False
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(0.3 * max(w, h))
    box = (max(0, x - m), max(0, y - m), min(img.width, x + w + m), min(img.height, y + h + m))
    return img.crop(box), True


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    crop = "--crop" in sys.argv
    fixtures = Path(args[0]) if args else ROOT / "api/tests/fixtures"
    model = VerifierCNN()
    sd = torch.load(ROOT / "api/models/v0/cnn_weights.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    print(f"params={sum(p.numel() for p in model.parameters())} crop={crop}")
    correct = total = 0
    for label in ("real", "ai"):
        for path in sorted((fixtures / label).glob("*")):
            img = Image.open(path).convert("RGB")
            found = None
            if crop:
                img, found = face_crop(img)
            with torch.no_grad():
                p_ai = torch.softmax(model(TRANSFORM(img).unsqueeze(0)), 1)[0, 0].item()
            pred = "ai" if p_ai > 0.5 else "real"
            correct += pred == label
            total += 1
            face = "" if found is None else f" face={'y' if found else 'n'}"
            print(f"{label:4} p_ai={p_ai:.4f} pred={pred:4}{face} {path.name}")
    print(f"accuracy={correct}/{total} = {correct / max(total, 1):.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
