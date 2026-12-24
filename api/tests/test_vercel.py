"""Behavior the Vercel deployment relies on (see docs/VERCEL.md)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from reality_api.config import API_ROOT, Settings
from reality_api.main import create_app
from reality_api.model import ModelLoadError, load_numpy

from .conftest import AI, REAL

MODEL_DIR = API_ROOT / "models" / "v0"


def _split_model(tmp_path: Path, parts: int = 4) -> Path:
    d = tmp_path / "v0"
    d.mkdir()
    shutil.copy(MODEL_DIR / "model.json", d / "model.json")
    blob = (MODEL_DIR / "cnn_weights.npz").read_bytes()
    step = -(-len(blob) // parts)
    for i in range(parts):
        (d / f"cnn_weights.npz.part-{i:03d}").write_bytes(blob[i * step : (i + 1) * step])
    return d


def test_split_weights_load_the_same_model(tmp_path: Path) -> None:
    split = load_numpy(_split_model(tmp_path))
    orig = load_numpy(MODEL_DIR)
    for k, v in orig.p.items():
        np.testing.assert_array_equal(split.p[k], v)


def test_split_weights_are_hash_checked(tmp_path: Path) -> None:
    d = _split_model(tmp_path)
    part = d / "cnn_weights.npz.part-002"
    data = bytearray(part.read_bytes())
    data[10] ^= 0xFF
    part.write_bytes(bytes(data))
    with pytest.raises(ModelLoadError, match="sha256 mismatch"):
        load_numpy(d)


def test_missing_part_fails_the_hash(tmp_path: Path) -> None:
    d = _split_model(tmp_path)
    (d / "cnn_weights.npz.part-001").unlink()
    with pytest.raises(ModelLoadError, match="sha256 mismatch"):
        load_numpy(d)


def test_no_weights_at_all(tmp_path: Path) -> None:
    d = _split_model(tmp_path)
    for p in d.glob("*.part-*"):
        p.unlink()
    with pytest.raises(ModelLoadError, match="not found"):
        load_numpy(d)


def test_works_without_lifespan(tmp_path: Path) -> None:
    """Serverless runtimes may skip ASGI startup; the model loads on first use."""
    app = create_app(Settings(model_dir=_split_model(tmp_path)))
    client = TestClient(app)  # not entered: lifespan does not run
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    files = [("files", (p.name, p.read_bytes(), "image/jpeg")) for p in (AI[0], REAL[0])]
    r = client.post("/api/predict", files=files)
    assert r.status_code == 200
    labels = [x["label"] for x in r.json()["results"]]
    assert labels == ["ai", "real"]


def test_vercel_entrypoint_exposes_the_app() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("vercel_index", API_ROOT / "index.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.app.title == "reAlity|check API"


def test_vercel_requirements_match_the_lock() -> None:
    """api/requirements.txt pins the same versions as uv.lock, without torch or uvicorn."""
    import tomllib

    lock = tomllib.loads((API_ROOT / "uv.lock").read_text())
    locked = {p["name"]: p["version"] for p in lock["package"]}
    pins = {}
    for line in (API_ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, _, version = line.partition("==")
            pins[name.strip().lower()] = version.split(";", 1)[0].strip()
    assert {"fastapi", "numpy", "pillow", "opencv-python-headless"} <= pins.keys()
    assert not {"torch", "uvicorn"} & pins.keys()
    for name, version in pins.items():
        assert locked.get(name) == version, name


def test_cold_concurrent_requests_load_the_model_once(
    monkeypatch: pytest.MonkeyPatch, predictor: object
) -> None:
    """Without lifespan, simultaneous first requests must share one model load."""
    import threading
    import time

    import reality_api.main as main_mod

    calls: list[int] = []

    def slow_load(*_: object) -> object:
        calls.append(1)
        time.sleep(0.3)
        return predictor

    monkeypatch.setattr(main_mod, "load_predictor", slow_load)
    client = TestClient(create_app(Settings()))  # not entered: lifespan does not run
    codes: list[int] = []
    threads = [
        threading.Thread(target=lambda: codes.append(client.get("/api/health").status_code))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert codes == [200] * 4
    assert len(calls) == 1
