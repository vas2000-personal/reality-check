"""Export a trained Detector to the API's NumPy format (``architecture: npgraph``).

Writes into ``out_dir``: ``model.npz`` (BN-folded parameters + ``__graph__``),
``model.pt`` (raw state_dict, for provenance / further training) and
``model.json``. Optionally also ``model.npz.part-NNN`` pieces (the API joins
them when the whole file is absent).

    uv run python -m rc_train.export --ckpt runs/v1/best.pt --out ~/models/reality-check/v1
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torchvision.models.mobilenetv3 import InvertedResidual
from torchvision.ops.misc import Conv2dNormActivation, SqueezeExcitation

from .manifest import sha256_bytes
from .model import LABELS, Detector
from .transforms import IMAGENET_MEAN, IMAGENET_STD

GRAPH_KEY = "__graph__"


class GraphBuilder:
    def __init__(self) -> None:
        self.ops: list[dict[str, Any]] = []
        self.params: dict[str, np.ndarray] = {}
        self.n = 0

    def _name(self) -> str:
        self.n += 1
        return f"p{self.n:03d}"

    def add_param(self, name: str, t: torch.Tensor | np.ndarray) -> str:
        arr = t.detach().cpu().double().numpy() if isinstance(t, torch.Tensor) else t
        self.params[name] = np.ascontiguousarray(arr, dtype=np.float32)
        return name

    def conv_bn_act(self, block: Conv2dNormActivation) -> None:
        conv, bn = block[0], block[1]
        assert isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d)
        act = "none"
        if len(block) > 2:
            act = {nn.ReLU: "relu", nn.Hardswish: "hardswish"}[type(block[2])]
        assert conv.dilation == (1, 1) and conv.stride[0] == conv.stride[1]
        w = conv.weight.detach().double()
        b = conv.bias.detach().double() if conv.bias is not None else torch.zeros(w.shape[0])
        scale = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
        wf = w * scale[:, None, None, None]
        bf = bn.bias.detach().double() + (b.double() - bn.running_mean.double()) * scale
        name = self._name()
        self.ops.append(
            {
                "op": "conv",
                "w": self.add_param(f"{name}.w", wf),
                "b": self.add_param(f"{name}.b", bf),
                "stride": conv.stride[0],
                "pad": conv.padding[0],
                "groups": conv.groups,
                "act": act,
            }
        )

    def se(self, m: SqueezeExcitation) -> None:
        assert isinstance(m.activation, nn.ReLU) and isinstance(m.scale_activation, nn.Hardsigmoid)
        name = self._name()
        self.ops.append(
            {
                "op": "se",
                "w1": self.add_param(f"{name}.w1", m.fc1.weight.flatten(1)),
                "b1": self.add_param(f"{name}.b1", m.fc1.bias),
                "w2": self.add_param(f"{name}.w2", m.fc2.weight.flatten(1)),
                "b2": self.add_param(f"{name}.b2", m.fc2.bias),
            }
        )

    def block(self, m: nn.Module) -> None:
        if isinstance(m, Conv2dNormActivation):
            self.conv_bn_act(m)
        elif isinstance(m, InvertedResidual):
            if m.use_res_connect:
                self.ops.append({"op": "push"})
            for sub in m.block:
                if isinstance(sub, SqueezeExcitation):
                    self.se(sub)
                else:
                    self.conv_bn_act(sub)
            if m.use_res_connect:
                self.ops.append({"op": "add"})
        else:
            raise TypeError(f"unsupported module {type(m).__name__}")


def build_graph(model: Detector) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    model = model.eval()
    g = GraphBuilder()
    for m in model.features:
        g.block(m)
    g.ops += [{"op": "cam"}, {"op": "gap"}]
    g.ops.append(
        {
            "op": "linear",
            "w": g.add_param("head.w", model.head.weight),
            "b": g.add_param("head.b", model.head.bias),
        }
    )
    return g.ops, g.params


def npz_bytes(graph: list[dict[str, Any]], params: dict[str, np.ndarray]) -> bytes:
    gbytes = np.frombuffer(json.dumps(graph, separators=(",", ":")).encode(), dtype=np.uint8)
    buf = io.BytesIO()
    np.savez(buf, **params, **{GRAPH_KEY: gbytes})
    return buf.getvalue()


def export(
    model: Detector,
    out_dir: Path,
    *,
    temperature: float = 1.0,
    input_size: int = 224,
    version: str = "1.0.0",
    notes: str = "",
    split_mb: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    graph, params = build_graph(model)
    blob = npz_bytes(graph, params)
    (out_dir / "model.npz").write_bytes(blob)
    if split_mb:
        step = int(split_mb * 1024 * 1024)
        for i in range(0, len(blob), step):
            (out_dir / f"model.npz.part-{i // step:03d}").write_bytes(blob[i : i + step])
    pt = io.BytesIO()
    torch.save(model.state_dict(), pt)
    (out_dir / "model.pt").write_bytes(pt.getvalue())
    manifest = {
        "name": "reality-check-v1",
        "version": version,
        "architecture": "npgraph",
        "weights": "model.pt",
        "sha256": sha256_bytes(pt.getvalue()),
        "weights_npz": "model.npz",
        "npz_sha256": sha256_bytes(blob),
        "input_size": input_size,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "labels": LABELS,
        "temperature": round(float(temperature), 4),
        "notes": notes,
        **(extra or {}),
    }
    (out_dir / "model.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_checkpoint(path: Path) -> tuple[Detector, dict[str, Any]]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = Detector(pretrained=False)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--temperature", type=float, default=None, help="default: from checkpoint")
    ap.add_argument("--split-mb", type=float, default=None)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    model, ck = load_checkpoint(args.ckpt)
    temp = args.temperature if args.temperature is not None else ck.get("temperature", 1.0)
    m = export(
        model,
        args.out,
        temperature=temp,
        input_size=ck.get("input_size", 224),
        notes=args.notes,
        split_mb=args.split_mb,
        extra={"train_run": ck.get("run_name", ""), "train_step": ck.get("step", 0)},
    )
    print(json.dumps({k: m[k] for k in ("sha256", "npz_sha256", "temperature")}, indent=2))


if __name__ == "__main__":
    main()
