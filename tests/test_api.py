"""API contract tests for the FastAPI service (run with an UNTRAINED model)."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from PIL import Image

from .conftest import make_document_png, upload


# ------------------------------- /health ---------------------------------- #
def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["device"] == "cpu"
    assert "version" in body


# ------------------------------ /denoise ---------------------------------- #
def test_denoise_returns_png_same_size(client, dirty_png):
    r = upload(client, dirty_png)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png"
    img = Image.open(io.BytesIO(r.content))
    src = Image.open(io.BytesIO(dirty_png))
    assert img.format == "PNG"
    assert img.size == src.size                     # aspect/size preserved
    assert img.mode == "L"


def test_denoise_json_format_with_base64(client, dirty_png):
    r = upload(client, dirty_png, format="json")
    assert r.status_code == 200, r.text
    js = r.json()
    for key in ("status", "image_base64", "processing_time_s", "input_size",
                "output_size", "device", "filename"):
        assert key in js, key
    png = base64.b64decode(js["image_base64"])
    img = Image.open(io.BytesIO(png))
    assert img.format == "PNG" and img.mode == "L"
    assert js["output_size"] == list(img.size)


def test_denoise_accepts_rgb_jpeg_and_converts_gray(client):
    rng = np.random.default_rng(1)
    rgb = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buf, format="JPEG")
    r = upload(client, buf.getvalue(), "photo.jpg")
    assert r.status_code == 200, r.text
    assert Image.open(io.BytesIO(r.content)).mode == "L"


@pytest.mark.parametrize("ext", ["png", "jpg", "jpeg", "bmp", "webp", "tiff"])
def test_supported_extensions(client, ext):
    data = make_document_png(96, 96)
    if ext != "png":
        img = Image.open(io.BytesIO(data))
        buf = io.BytesIO()
        img.save(buf, format={"jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP",
                              "tiff": "TIFF"}.get(ext, ext.upper()))
        data = buf.getvalue()
    r = upload(client, data, f"doc.{ext}")
    assert r.status_code == 200, r.text


def test_denoise_large_image_is_downscaled_not_cropped(client):
    """A huge image must be resized to <= MAX_SIDE on the long side."""
    from app.inference import MAX_SIDE
    big = make_document_png(MAX_SIDE + 900, MAX_SIDE + 400, seed=7)
    r = upload(client, big, format="json")
    assert r.status_code == 200, r.text
    w, h = r.json()["input_size"]
    assert max(w, h) == MAX_SIDE
    out_w, out_h = r.json()["output_size"]
    assert (out_w, out_h) == (w, h)


# --------------------------- error handling ------------------------------- #
def test_no_file_returns_400(client):
    r = client.post("/denoise")
    assert r.status_code == 400
    assert "file" in r.json()["detail"].lower()


def test_empty_file_returns_400(client):
    r = client.post("/denoise", files={"file": ("empty.png", b"", "image/png")})
    assert r.status_code == 400
    assert "empty" in r.json()["detail"].lower()


def test_unsupported_extension_returns_415(client, dirty_png):
    r = upload(client, dirty_png, "document.pdf")
    assert r.status_code == 415
    assert "Unsupported" in r.json()["detail"]


def test_too_large_file_returns_413(client):
    # MAX_UPLOAD_MB=1 in tests; craft ~1.5 MB of valid PNG bytes
    data = make_document_png(1200, 1400, seed=3)
    while len(data) < 1.2 * 1024 * 1024:
        data += data
    r = upload(client, data[: int(1.5 * 1024 * 1024)], "huge.png")
    assert r.status_code == 413
    assert "too large" in r.json()["detail"].lower()


def test_garbage_content_returns_422(client):
    r = upload(client, b"this is definitely not an image", "fake.png")
    assert r.status_code == 422
    assert "decode" in r.json()["detail"].lower()


def test_tiny_image_returns_422(client):
    buf = io.BytesIO()
    Image.new("L", (8, 8), 128).save(buf, format="PNG")
    r = upload(client, buf.getvalue(), "tiny.png")
    assert r.status_code == 422
    assert "too small" in r.json()["detail"].lower()


def test_unknown_route_returns_json_404(client):
    r = client.get("/nope")
    assert r.status_code == 404
    assert r.json()["detail"] == "Not found"


# ------------------------------ misc / UX ---------------------------------- #
def test_root_serves_frontend(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Document Denoiser" in r.text


def test_openapi_docs_available(client):
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    paths = {p["post"] for p in [spec["paths"]["/denoise"]]}
    assert paths                                            # POST /denoise exists


def test_process_time_header(client, dirty_png):
    r = upload(client, dirty_png)
    assert float(r.headers["x-process-time"]) > 0


def test_requests_are_logged_to_file(client, dirty_png):
    upload(client, dirty_png, filename="logged.png")
    log_file = client.log_dir / "api.log"
    assert log_file.exists(), "log file was not created"
    text = log_file.read_text(encoding="utf-8")
    assert "POST /denoise" in text
    assert "logged.png" in text


def test_concurrent_requests(client, dirty_png):
    from concurrent.futures import ThreadPoolExecutor

    def _req(i):
        return upload(client, make_document_png(80, 80, seed=i)).status_code

    with ThreadPoolExecutor(max_workers=4) as ex:
        codes = list(ex.map(_req, range(8)))
    assert codes == [200] * 8
