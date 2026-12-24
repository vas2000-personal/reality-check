"""NumPy executor for exported conv-net graphs (model v1 and later).

``architecture: "npgraph"`` in ``model.json`` selects this backend. The
``.npz`` weights file holds the parameters plus a ``__graph__`` entry: the
UTF-8 JSON op list, stored as a uint8 array so the file hash covers it.
Batch norm is folded into the convolutions at export time
(``training/src/rc_train/export.py``), so only these ops exist:

- ``conv``: ``x = act(conv(x, w, b, stride, pad, groups))``; groups is 1
  (dense) or the channel count (depthwise).
- ``se``: squeeze-excite, ``x * hardsigmoid(fc2(relu(fc1(mean_hw(x)))))``.
- ``push`` / ``add``: save ``x`` / ``x = x + saved`` (residual).
- ``cam``: remember ``x`` as the feature map for the evidence map.
- ``gap``: global average pool to ``N x C``.
- ``linear``: ``x = x @ w.T + b``.

The head after ``cam`` must be ``gap`` then ``linear`` (plain CAM is then
exact: each position's contribution to the class margin).
"""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

from .model import (
    FloatArray,
    ModelInfo,
    ModelLoadError,
    ModelManifest,
    softmax,
    to_array,
)

GRAPH_KEY = "__graph__"
ACTS = ("none", "relu", "hardswish")


def hardsigmoid(x: FloatArray) -> FloatArray:
    out: FloatArray = (np.clip(x + 3.0, 0.0, 6.0) / 6.0).astype(np.float32)
    return out


def activate(x: FloatArray, act: str) -> FloatArray:
    if act == "relu":
        return np.maximum(x, 0, dtype=np.float32)
    if act == "hardswish":
        return (x * hardsigmoid(x)).astype(np.float32)
    return x


def conv2d(
    x: FloatArray, w: FloatArray, b: FloatArray, stride: int, pad: int, groups: int
) -> FloatArray:
    """x: NCHW, w: O x (C/groups) x k x k. groups is 1 or C (depthwise)."""
    o, _, k, _ = w.shape
    if k == 1 and groups == 1:
        if stride > 1:
            x = x[:, :, ::stride, ::stride]
        n, c, h, wd = x.shape
        out = np.matmul(w.reshape(o, c), x.reshape(n, c, h * wd)).reshape(n, o, h, wd)
    else:
        if pad:
            x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
        win = sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::stride, ::stride]
        if groups == 1:
            out = np.einsum("nchwkl,ockl->nohw", win, w, optimize=True)
        else:
            out = np.einsum("nchwkl,ckl->nchw", win, w[:, 0], optimize=True)
    res: FloatArray = (out + b[None, :, None, None]).astype(np.float32)
    return res


def validate_graph(graph: list[dict[str, Any]], params: dict[str, FloatArray]) -> None:
    """Check op names, parameter references and conv shapes before use."""
    depth = 0
    for i, op in enumerate(graph):
        kind = op.get("op")
        if kind == "conv":
            w = params.get(op["w"])
            if w is None or op["b"] not in params or w.ndim != 4:
                raise ModelLoadError(f"op {i}: bad conv parameters")
            if op["groups"] not in (1, w.shape[0]) or (op["groups"] > 1 and w.shape[1] != 1):
                raise ModelLoadError(f"op {i}: unsupported groups {op['groups']}")
            if op.get("act", "none") not in ACTS:
                raise ModelLoadError(f"op {i}: unknown activation {op.get('act')!r}")
        elif kind == "se":
            for key in ("w1", "b1", "w2", "b2"):
                if op[key] not in params:
                    raise ModelLoadError(f"op {i}: missing {op[key]}")
        elif kind == "linear":
            if op["w"] not in params or op["b"] not in params:
                raise ModelLoadError(f"op {i}: bad linear parameters")
        elif kind == "push":
            depth += 1
        elif kind == "add":
            depth -= 1
            if depth < 0:
                raise ModelLoadError(f"op {i}: add without push")
        elif kind not in ("cam", "gap"):
            raise ModelLoadError(f"op {i}: unknown op {kind!r}")
    tail = [op["op"] for op in graph[-3:]]
    if tail != ["cam", "gap", "linear"]:
        raise ModelLoadError(f"graph must end with cam, gap, linear (got {tail})")


class GraphPredictor:
    """Runs an exported op list; implements the ``Predictor`` protocol."""

    def __init__(
        self,
        graph: list[dict[str, Any]],
        params: dict[str, FloatArray],
        manifest: ModelManifest,
    ) -> None:
        validate_graph(graph, params)
        self.graph = graph
        self.p = params
        self.manifest = manifest
        self.input_size = manifest.input_size
        self.ai_index = manifest.labels.index("ai")
        self.info = ModelInfo(manifest.name, manifest.version, manifest.sha256, "numpy", "cpu")

    def features_and_logits(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        p = self.p
        stack: list[FloatArray] = []
        feat = x
        for op in self.graph:
            kind = op["op"]
            if kind == "conv":
                x = activate(
                    conv2d(x, p[op["w"]], p[op["b"]], op["stride"], op["pad"], op["groups"]),
                    op.get("act", "none"),
                )
            elif kind == "se":
                s = x.mean(axis=(2, 3))
                s = np.maximum(s @ p[op["w1"]].T + p[op["b1"]], 0)
                s = hardsigmoid((s @ p[op["w2"]].T + p[op["b2"]]).astype(np.float32))
                x = (x * s[:, :, None, None]).astype(np.float32)
            elif kind == "push":
                stack.append(x)
            elif kind == "add":
                x = (x + stack.pop()).astype(np.float32)
            elif kind == "cam":
                feat = x
            elif kind == "gap":
                x = x.mean(axis=(2, 3), dtype=np.float32)
            elif kind == "linear":
                x = (x @ p[op["w"]].T + p[op["b"]]).astype(np.float32)
        return feat, x

    def predict_p_ai(self, images: list[Image.Image]) -> list[float]:
        if not images:
            return []
        _, logits = self.features_and_logits(to_array(images, self.manifest))
        probs = softmax(logits / np.float32(self.manifest.temperature))
        return [float(v) for v in probs[:, self.ai_index]]

    def gradcam(self, image: Image.Image) -> FloatArray:
        """CAM for the predicted class on the last feature map, HxW in [0, 1].

        The head is global-average-pool + linear, so the margin
        logit[c] - mean(other logits) is exactly the mean over positions of
        (weight-row difference . features); that per-position term is the map.
        """
        feat, logits = self.features_and_logits(to_array([image], self.manifest))
        cls = int(logits[0].argmax())
        fc = self.p[self.graph[-1]["w"]]
        row = fc[cls] - (fc.sum(axis=0) - fc[cls]) / (fc.shape[0] - 1)
        cam: FloatArray = np.maximum(np.einsum("c,chw->hw", row, feat[0]), 0).astype(np.float32)
        peak = float(cam.max())
        return (cam / peak if peak > 0 else cam).astype(np.float32)


def load_graph(blob: bytes, manifest: ModelManifest) -> GraphPredictor:
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        if GRAPH_KEY not in data.files:
            raise ModelLoadError(f"{manifest.weights_npz} has no {GRAPH_KEY} entry")
        graph = json.loads(bytes(data[GRAPH_KEY].astype(np.uint8)).decode("utf-8"))
        params = {
            k: np.ascontiguousarray(data[k], dtype=np.float32) for k in data.files if k != GRAPH_KEY
        }
    return GraphPredictor(graph, params, manifest)
