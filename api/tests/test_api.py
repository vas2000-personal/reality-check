from __future__ import annotations

import base64
import io
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from .conftest import AI, FIXTURES, REAL, MakeClient, image_bytes, noise_png, png_header_only, solid

# Regression snapshot of the v0 model on the fixtures (see docs/BUILDOUT.md 1.3).
# This records current behavior, it is not ground truth.
EXPECTED_MISSES = {"tpdne_3"}


def post(client: TestClient, *files: tuple[str, bytes], query: str = "") -> Any:
    payload = [("files", (name, data, "application/octet-stream")) for name, data in files]
    return client.post(f"/api/predict{query}", files=payload)


def test_health(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["device"] == "cpu"
    assert body["backend"] == "numpy"
    assert body["model"]["name"] == "verifier-cnn"
    assert len(body["model"]["sha256"]) == 64


@pytest.mark.parametrize("crop", ["true", "false"])
def test_fixture_snapshot(client: TestClient, crop: str) -> None:
    paths = REAL + AI
    misses: set[str] = set()
    # Max 10 files per request.
    for chunk in (paths[:10], paths[10:]):
        r = post(client, *((p.name, p.read_bytes()) for p in chunk), query=f"?crop={crop}")
        assert r.status_code == 200
        body = r.json()
        assert "disclaimer" in body
        for path, res in zip(chunk, body["results"], strict=True):
            assert res["ok"] is True
            assert res["filename"] == path.name
            assert 0.0 <= res["p_ai"] <= 1.0
            assert res["confidence"] == pytest.approx(max(res["p_ai"], 1 - res["p_ai"]), abs=1e-5)
            assert res["verdict"] in {"very_likely", "likely", "uncertain"}
            assert res["face"]["found"] is (crop == "true")
            truth = path.parent.name
            if res["label"] != truth:
                misses.add(path.stem)
            if truth == "real":
                assert res["p_ai"] <= 0.05
    assert misses == EXPECTED_MISSES


def test_legacy_endpoint_matches_old_contract(client: TestClient) -> None:
    path = AI[0]
    r = client.post("/predict", files={"image": (path.name, path.read_bytes(), "image/jpeg")})
    assert r.status_code == 200
    assert set(r.json()) == {"percent_ai"}
    assert r.json()["percent_ai"] > 0.9


def test_legacy_can_be_disabled(make_client: MakeClient) -> None:
    c = make_client(legacy_endpoint=False)
    r = c.post("/predict", files={"image": ("a.png", solid(), "image/png")})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"


def test_no_face_found_warning(client: TestClient) -> None:
    r = post(client, ("blank.png", solid()))
    res = r.json()["results"][0]
    assert res["ok"] is True
    assert res["face"] == {"found": False, "count": 0, "box": None, "crop_box": None}
    assert "no_face_found" in res["warnings"]


def test_crop_off_by_config(make_client: MakeClient) -> None:
    c = make_client(face_crop="off")
    res = post(c, ("a.jpg", REAL[0].read_bytes())).json()["results"][0]
    assert res["face"]["found"] is False
    assert "no_face_found" not in res["warnings"]


def test_face_box_reported(client: TestClient) -> None:
    res = post(client, ("a.jpg", REAL[0].read_bytes())).json()["results"][0]
    x, y, w, h = res["face"]["box"]
    left, top, right, bottom = res["face"]["crop_box"]
    assert right - left == bottom - top  # square
    assert left <= x and top <= y and x + w <= right and y + h <= bottom
    assert left >= 0 and right <= res["image"]["width"] and bottom <= res["image"]["height"]


def test_heatmap(client: TestClient) -> None:
    r = post(client, ("a.jpg", AI[0].read_bytes()), query="?heatmap=true")
    b64 = r.json()["results"][0]["heatmap_png_b64"]
    img = Image.open(io.BytesIO(base64.b64decode(b64)))
    assert img.format == "PNG"
    assert img.size == (256, 256)


def test_no_heatmap_by_default(client: TestClient) -> None:
    res = post(client, ("a.jpg", AI[0].read_bytes())).json()["results"][0]
    assert res["heatmap_png_b64"] is None


def test_formats_accepted(client: TestClient) -> None:
    src = Image.open(REAL[0]).convert("RGB")
    files = [(f"x.{f.lower()}", image_bytes(src, f)) for f in ("PNG", "WEBP", "JPEG")]
    results = post(client, *files).json()["results"]
    assert [r["image"]["format"] for r in results] == ["PNG", "WEBP", "JPEG"]
    assert all(r["label"] == "real" for r in results)


def test_exif_orientation_applied(client: TestClient) -> None:
    src = Image.new("RGB", (300, 200), (10, 20, 30))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    data = image_bytes(src, "JPEG", exif=exif.tobytes())
    res = post(client, ("rot.jpg", data)).json()["results"][0]
    assert (res["image"]["width"], res["image"]["height"]) == (200, 300)


def test_low_resolution_warning(client: TestClient) -> None:
    res = post(client, ("tiny.png", solid((64, 64)))).json()["results"][0]
    assert "low_resolution" in res["warnings"]


# --- validation -------------------------------------------------------------


def _single_error(r: Any) -> dict[str, Any]:
    assert r.status_code == 200
    (res,) = r.json()["results"]
    assert res["ok"] is False
    assert set(res["error"]) == {"code", "message"}
    return dict(res)


@pytest.mark.parametrize(
    "data",
    [b"hello world", b"GIF89a" + b"\x00" * 64, b"<svg xmlns='http://www.w3.org/2000/svg'/>", b""],
    ids=["text", "gif", "svg", "empty"],
)
def test_non_image_415(client: TestClient, data: bytes) -> None:
    res = _single_error(post(client, ("fake.jpg", data)))
    assert res["status"] == 415
    assert res["error"]["code"] == "unsupported_media_type"


def test_type_sniffed_not_trusted_from_name(client: TestClient) -> None:
    res = post(client, ("photo.gif", solid())).json()["results"][0]
    assert res["ok"] is True
    assert res["image"]["format"] == "PNG"


def test_truncated_jpeg_422(client: TestClient) -> None:
    data = AI[0].read_bytes()
    res = _single_error(post(client, ("cut.jpg", data[: len(data) // 2])))
    assert res["status"] == 422
    assert res["error"]["code"] == "corrupt_image"


@pytest.mark.parametrize("size", [(30000, 30000), (7000, 7000), (9000, 16)])
def test_dimension_limits_413(client: TestClient, size: tuple[int, int]) -> None:
    res = _single_error(post(client, ("bomb.png", png_header_only(*size))))
    assert res["status"] == 413
    assert res["error"]["code"] == "image_dimensions_too_large"


def test_file_too_large_413(make_client: MakeClient) -> None:
    c = make_client(max_upload_mb=0.05)
    res = _single_error(post(c, ("big.png", noise_png(300))))
    assert res["status"] == 413
    assert res["error"]["code"] == "file_too_large"


def test_body_too_large_413(make_client: MakeClient) -> None:
    c = make_client(max_upload_mb=0.05, max_files=1)  # body limit ~1.05 MB
    r = post(c, ("huge.png", noise_png(1200)))
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "request_too_large"


def test_chunked_body_too_large_413(make_client: MakeClient) -> None:
    c = make_client(max_upload_mb=0.05, max_files=1)

    def gen() -> Any:
        yield b'--b\r\nContent-Disposition: form-data; name="files"; filename="x"\r\n\r\n'
        for _ in range(40):
            yield b"\x00" * 65536
        yield b"\r\n--b--\r\n"

    r = c.post(
        "/api/predict", content=gen(), headers={"content-type": "multipart/form-data; boundary=b"}
    )
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "request_too_large"


def test_batch_with_one_bad_file(client: TestClient) -> None:
    r = post(client, ("good.jpg", AI[0].read_bytes()), ("bad.txt", b"nope"), ("ok.png", solid()))
    assert r.status_code == 200
    results = r.json()["results"]
    assert [x["ok"] for x in results] == [True, False, True]
    assert [x["filename"] for x in results] == ["good.jpg", "bad.txt", "ok.png"]
    assert results[1]["status"] == 415


def test_too_many_files_422(make_client: MakeClient) -> None:
    c = make_client(max_files=2)
    r = post(c, *[(f"{i}.png", solid()) for i in range(3)])
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "too_many_files"


def test_missing_files_422(client: TestClient) -> None:
    r = client.post("/api/predict", data={"other": "x"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_request"


def test_legacy_errors_use_http_status(client: TestClient) -> None:
    r = client.post("/predict", files={"image": ("x.jpg", b"nope", "image/jpeg")})
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_media_type"


def test_unknown_route_structured(client: TestClient) -> None:
    r = client.get("/api/nope")
    assert r.status_code == 404
    assert r.json() == {"error": {"code": "not_found", "message": "Not Found"}}


# --- CORS -------------------------------------------------------------------


@pytest.mark.parametrize(
    "origin", ["https://reality.vas-anbu.dev", "http://localhost:5173", "http://localhost:3000"]
)
def test_cors_allowed(client: TestClient, origin: str) -> None:
    r = client.options(
        "/api/predict",
        headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == origin


@pytest.mark.parametrize("origin", ["https://evil.example", "null", "http://localhost:8080"])
def test_cors_denied(client: TestClient, origin: str) -> None:
    r = client.get("/api/health", headers={"Origin": origin})
    assert "access-control-allow-origin" not in r.headers
    pre = client.options(
        "/api/predict", headers={"Origin": origin, "Access-Control-Request-Method": "POST"}
    )
    assert pre.status_code == 400
    assert "access-control-allow-origin" not in pre.headers


def test_fixtures_present() -> None:
    assert len(REAL) == 10 and len(AI) == 10
    assert (FIXTURES / "SOURCES.md").is_file()


def test_docs_served_by_default(client: TestClient) -> None:
    assert client.get("/api/docs").status_code == 200
    assert client.get("/api/openapi.json").status_code == 200


def test_docs_can_be_disabled(make_client: MakeClient) -> None:
    c = make_client(docs_enabled=False)
    assert c.get("/api/docs").status_code == 404
    assert c.get("/api/openapi.json").status_code == 404
    assert c.get("/api/health").status_code == 200
