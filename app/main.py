"""FastAPI document-denoising service.

Endpoints
---------
GET  /            -> redirect to the bundled frontend (if present)
GET  /health      -> liveness/readiness probe with model metadata
POST /denoise     -> multipart image upload, returns PNG (+ optional JSON/base64)

Logging goes both to the console and to a rotating file (logs/api.log).
"""

from __future__ import annotations

import base64
import logging
import logging.handlers
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

from . import inference
from .inference import InferenceError, get_predictor

APP_NAME = "document-denoiser"
VERSION = "1.0.0"

# --------------------------------------------------------------------------- #
# Configuration via environment variables (see docker-compose.yml)
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = Path(os.getenv("MODEL_WEIGHTS_PATH", BASE_DIR / "models" / "best_model.pt"))
DEVICE = os.getenv("DEVICE", "auto")
MODEL_BASE = int(os.getenv("MODEL_BASE", "32"))
MODEL_DEPTH = int(os.getenv("MODEL_DEPTH", "4"))
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
LOG_DIR = Path(os.getenv("LOG_DIR", BASE_DIR / "logs"))
FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR", BASE_DIR / "frontend"))

logger = logging.getLogger(APP_NAME)


def setup_logging() -> None:
    """Console + rotating file logging."""
    if logger.handlers:
        return
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            LOG_DIR / "api.log", maxBytes=5 * 1024 * 1024, backupCount=3,
            encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError as e:                       # read-only fs in some containers
        print(f"[warn] file logging disabled: {e}")


setup_logging()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load model weights at startup; keep the app alive even if missing."""
    try:
        if not WEIGHTS_PATH.exists():
            raise FileNotFoundError(f"weights not found at {WEIGHTS_PATH}")
        t0 = time.perf_counter()
        p = inference.init_predictor(str(WEIGHTS_PATH), device_str=DEVICE,
                                     base=MODEL_BASE, depth=MODEL_DEPTH)
        logger.info("Model loaded from %s on %s in %.2fs",
                    WEIGHTS_PATH, p.device, time.perf_counter() - t0)
    except Exception as e:                     # noqa: BLE001
        inference.set_unloaded(str(e))
        logger.error("Failed to load model: %s — /denoise will return 503", e)
    yield
    logger.info("Shutting down %s", APP_NAME)


app = FastAPI(
    title="Document Denoiser API",
    description="U-Net autoencoder that cleans noisy scans of dirty documents.",
    version=VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:                          # noqa: BLE001
        logger.exception("%s %s failed after %.3fs",
                         request.method, request.url.path, time.perf_counter() - t0)
        raise
    dt = time.perf_counter() - t0
    logger.info("%s %s -> %d in %.3fs", request.method, request.url.path,
                response.status_code, dt)
    response.headers["X-Process-Time"] = f"{dt:.3f}"
    return response


def _require_predictor():
    p = get_predictor()
    if p is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model is not loaded ({inference.get_init_error()}). "
                   "Place trained weights and restart the service.")
    return p


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/health", tags=["system"])
def health():
    p = get_predictor()
    body = {
        "status": "ok" if p else "degraded",
        "model_loaded": bool(p),
        "model_ready": bool(p and p.ready),
        "weights_path": str(WEIGHTS_PATH),
        "device": str(p.device) if p else DEVICE,
        "arch": {"base": MODEL_BASE, "depth": MODEL_DEPTH},
        "version": VERSION,
    }
    return JSONResponse(body, status_code=200 if p else 503)


@app.post("/denoise", tags=["vision"])
async def denoise(
    file: UploadFile | None = File(default=None,
                                   description="Dirty document image (png/jpg/bmp/webp/tiff)"),
    response_format: str = Query("image", alias="format",
                                 pattern="^(image|json)$",
                                 description="'image' — PNG binary, "
                                             "'json' — metadata + base64 PNG"),
):
    p = _require_predictor()

    if file is None or file.filename == "":
        raise HTTPException(status_code=400, detail="No file uploaded. "
                            "Send a multipart form field named 'file'.")

    ext = Path(file.filename).suffix.lower().lstrip(".")
    if ext not in inference.SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file extension '.{ext}'. "
                   f"Allowed: {sorted(inference.SUPPORTED_FORMATS)}")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(data) / 1e6:.1f} MB). "
                   f"Limit is {MAX_UPLOAD_MB:.0f} MB.")

    t0 = time.perf_counter()
    try:
        png, meta = p.denoise(data)
    except InferenceError as e:
        logger.warning("Denoise rejected input %r: %s", file.filename, e)
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:                     # noqa: BLE001
        logger.exception("Denoise crashed on %r", file.filename)
        raise HTTPException(status_code=500,
                            detail=f"Inference error: {e}") from e
    dt = time.perf_counter() - t0

    meta.update({
        "filename": file.filename,
        "processing_time_s": round(dt, 3),
        "original_size_bytes": len(data),
        "result_size_bytes": len(png),
    })
    logger.info("Denoised %r %s -> %s in %.3fs", file.filename,
                meta["input_size"], meta["output_size"], dt)

    if response_format == "json":
        return {"status": "ok", **meta,
                "image_base64": base64.b64encode(png).decode("ascii")}
    return Response(content=png, media_type="image/png",
                    headers={"Content-Disposition":
                             'inline; filename="denoised.png"'})


# Serve the static frontend directly from the API container as a fallback
# (in Docker Compose nginx serves it and proxies /api -> this app).
_INDEX = FRONTEND_DIR / "index.html"


@app.get("/", include_in_schema=False)
def root():
    if _INDEX.exists():
        return FileResponse(_INDEX)
    return RedirectResponse("/docs")


@app.get("/favicon.svg", include_in_schema=False)
def favicon():
    f = FRONTEND_DIR / "favicon.svg"
    if f.exists():
        return FileResponse(f, media_type="image/svg+xml")
    raise HTTPException(status_code=404)


@app.exception_handler(404)
async def not_found(_: Request, __):
    return JSONResponse({"detail": "Not found"}, status_code=404)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
