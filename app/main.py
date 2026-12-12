"""FastAPI document-denoising service (async, batch-aware, GPU-friendly).

Endpoints
---------
GET  /                     -> bundled frontend (if present)
GET  /health               -> liveness/readiness probe with device metadata
POST /denoise              -> single image, PNG binary or JSON+base64
POST /denoise/batch        -> many images at once, JSON with base64 results
GET  /download/{job_id}/{item_id}  -> cached denoised PNG for direct download
POST /jobs                 -> async batch job (returns job_id immediately)
GET  /jobs/{job_id}        -> job status / progress / per-item results
GET  /jobs/{job_id}/zip    -> all finished results packed into a ZIP archive

Concurrency model
-----------------
* request handlers are ``async def``; blocking PyTorch work runs on a bounded
  ThreadPoolExecutor (default 4 workers), so uploads/decoding overlap with
  inference and the event loop never stalls;
* a per-image "patch" forward pass is serialised by a predictor-level lock to
  protect the GPU/CPU;
* finished jobs (denoised PNGs) live in an in-memory LRU cache.

Logging goes both to the console and to a rotating file (logs/api.log).
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import logging.handlers
import os
import time
import uuid
import zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

from . import inference
from .inference import (MAX_SIDE, MIN_SIDE, PATCH_BATCH, PATCH_OVERLAP,
                        PATCH_SIZE, InferenceError, SUPPORTED_FORMATS,
                        get_predictor, resolve_device)

APP_NAME = "document-denoiser"
VERSION = "2.0.0"

# --------------------------------------------------------------------------- #
# Configuration via environment variables (see docker-compose.yml)
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = Path(os.getenv("MODEL_WEIGHTS_PATH", BASE_DIR / "models" / "best_model.pt"))
DEVICE = os.getenv("DEVICE", "auto")            # auto | cpu | cuda | mps
MODEL_BASE = int(os.getenv("MODEL_BASE", "32"))
MODEL_DEPTH = int(os.getenv("MODEL_DEPTH", "4"))
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_FILES_PER_REQUEST = int(os.getenv("MAX_FILES_PER_REQUEST", "16"))
INFER_WORKERS = int(os.getenv("INFER_WORKERS", "4"))
LOG_DIR = Path(os.getenv("LOG_DIR", BASE_DIR / "logs"))
FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR", BASE_DIR / "frontend"))
JOB_TTL_S = float(os.getenv("JOB_TTL_S", "3600"))       # keep results 1h
JOB_CACHE_MAX = int(os.getenv("JOB_CACHE_MAX", "32"))   # max cached jobs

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

# Bounded pool for CPU/GPU-heavy inference calls (thread-safety of the model
# forward pass itself is guaranteed by Predictor.lock).
executor = ThreadPoolExecutor(max_workers=INFER_WORKERS, thread_name_prefix="infer")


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
    executor.shutdown(wait=False)
    logger.info("Shutting down %s", APP_NAME)


app = FastAPI(
    title="Document Denoiser API",
    description="U-Net autoencoder that cleans noisy scans of dirty documents. "
                "Supports single & batch uploads, sliding-window patch inference "
                "(no downscaling) and CUDA/MPS/CPU devices.",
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
# Async job store (LRU + TTL)
# --------------------------------------------------------------------------- #
@dataclass
class JobItem:
    id: str
    filename: str
    status: str = "pending"          # pending | running | done | error
    png: bytes | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class Job:
    id: str
    items: list[JobItem]
    mode: str
    created: float
    finished: float | None = None

    @property
    def status(self) -> str:
        st = {i.status for i in self.items}
        if st <= {"done"}:
            return "done"
        if "error" in st and st <= {"done", "error"}:
            return "partial" if "done" in st else "failed"
        if "running" in st or ("done" in st and "pending" in st):
            return "running"
        return "pending"


_jobs: "OrderedDict[str, Job]" = OrderedDict()
_jobs_lock = asyncio.Lock()


async def _store_job(job: Job) -> None:
    async with _jobs_lock:
        _jobs[job.id] = job
        _evict_jobs_locked()


def _evict_jobs_locked() -> None:
    now = time.time()
    stale = [jid for jid, j in _jobs.items()
             if j.finished and now - j.finished > JOB_TTL_S]
    for jid in stale:
        _jobs.pop(jid, None)
    while len(_jobs) > JOB_CACHE_MAX:
        _jobs.popitem(last=False)


def _get_job(job_id: str) -> Job:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404,
                            detail="Job not found or expired.")
    return job


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _validate_upload(file: UploadFile) -> None:
    ext = Path(file.filename or "").suffix.lower().lstrip(".")
    if ext not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file extension '.{ext}'. "
                   f"Allowed: {sorted(SUPPORTED_FORMATS)}")


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(data) / 1e6:.1f} MB). "
                   f"Limit is {MAX_UPLOAD_MB:.0f} MB per file.")
    return data


async def _run_denoise(p, data: bytes, mode: str) -> tuple[bytes, dict]:
    """Offload the blocking pipeline to the inference thread pool."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, p.denoise, data, mode)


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
        "device": str(p.device) if p else str(resolve_device(DEVICE)),
        "arch": {"base": MODEL_BASE, "depth": MODEL_DEPTH},
        "defaults": {
            "mode": "patch",
            "patch_size": PATCH_SIZE,
            "patch_overlap": PATCH_OVERLAP,
            "patch_batch": PATCH_BATCH,
            "max_side_resize_mode": MAX_SIDE,
            "min_side": MIN_SIDE,
        },
        "workers": INFER_WORKERS,
        "version": VERSION,
    }
    return JSONResponse(body, status_code=200 if p else 503)


# ------------------------------ single image ------------------------------- #
@app.post("/denoise", tags=["vision"])
async def denoise(
    file: UploadFile | None = File(default=None,
                                   description="Dirty document image (png/jpg/bmp/webp/tiff)"),
    response_format: str = Query("image", alias="format",
                                 pattern="^(image|json)$",
                                 description="'image' — PNG binary, "
                                             "'json' — metadata + base64 PNG"),
    mode: str = Query("patch", pattern="^(patch|resize)$",
                      description="'patch' — overlapping full-res crops "
                                  "(no downscaling, default); "
                                  "'resize' — legacy longest-side resize"),
):
    p = _require_predictor()

    if file is None or file.filename == "":
        raise HTTPException(status_code=400, detail="No file uploaded. "
                            "Send a multipart form field named 'file'.")
    _validate_upload(file)
    data = await _read_upload(file)

    t0 = time.perf_counter()
    try:
        png, meta = await _run_denoise(p, data, mode)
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
    logger.info("Denoised %r %s -> %s (%s, %s patches) in %.3fs",
                file.filename, meta["input_size"], meta["output_size"],
                meta["mode"], meta.get("patches"), dt)

    if response_format == "json":
        return {"status": "ok", **meta,
                "image_base64": base64.b64encode(png).decode("ascii")}
    return Response(content=png, media_type="image/png",
                    headers={"Content-Disposition":
                             'inline; filename="denoised.png"'})


# ------------------------------ batch (sync) ------------------------------- #
@app.post("/denoise/batch", tags=["vision"])
async def denoise_batch(
    files: list[UploadFile] = File(...,
                                   description="Two or more dirty document images"),
    mode: str = Query("patch", pattern="^(patch|resize)$"),
    include_base64: bool = Query(True, description="Include base64 PNG per item"),
):
    """Process several images concurrently; returns JSON with one entry per file."""
    p = _require_predictor()
    if not files or all(f.filename in (None, "") for f in files):
        raise HTTPException(status_code=400,
                            detail="No files uploaded. Send multipart fields "
                                   "named 'files' (repeatable).")
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=422,
            detail=f"Too many files in one request ({len(files)}); "
                   f"limit is {MAX_FILES_PER_REQUEST}. Use POST /jobs instead.")

    payloads: list[tuple[str, bytes]] = []
    for f in files:
        if f.filename and f.filename != "":
            _validate_upload(f)
            payloads.append((f.filename, await _read_upload(f)))

    t0 = time.perf_counter()

    async def _one(name: str, blob: bytes):
        try:
            png, meta = await _run_denoise(p, blob, mode)
            meta.update({"filename": name, "original_size_bytes": len(blob),
                         "result_size_bytes": len(png)})
            return {"filename": name, "status": "ok", **meta, "_png": png,
                    "image_base64": (base64.b64encode(png).decode("ascii")
                                     if include_base64 else None)}
        except InferenceError as e:
            return {"filename": name, "status": "error", "detail": str(e)}
        except Exception as e:                 # noqa: BLE001
            logger.exception("Batch denoise crashed on %r", name)
            return {"filename": name, "status": "error",
                    "detail": f"Inference error: {e}"}

    results = await asyncio.gather(*(_one(n, b) for n, b in payloads))
    dt = time.perf_counter() - t0
    ok = sum(1 for r in results if r["status"] == "ok")

    # Cache the batch as a job too, so every result gets a stable download URL
    # and can be fetched later (individually or as a ZIP).
    job = Job(id=uuid.uuid4().hex, mode=mode, created=t0, finished=time.time(),
              items=[JobItem(id=f"{i:04d}", filename=r["filename"],
                             status="done" if r["status"] == "ok" else "error",
                             png=r.pop("_png", None),
                             meta={k: v for k, v in r.items()
                                   if k not in ("filename", "status",
                                                "image_base64", "detail")},
                             error=r.get("detail"))
                     for i, r in enumerate(results)])
    await _store_job(job)
    for r, it in zip(results, job.items):
        if it.status == "done":
            r["download_url"] = f"/download/{job.id}/{it.id}"

    logger.info("Batch of %d files: %d ok in %.3fs", len(results), ok, dt)
    return {"status": "ok" if ok == len(results) else "partial",
            "count": len(results), "succeeded": ok,
            "total_time_s": round(dt, 3), "device": str(p.device),
            "job_id": job.id, "zip_url": f"/jobs/{job.id}/zip",
            "results": list(results)}


# ------------------------------ async jobs --------------------------------- #
@app.post("/jobs", tags=["vision"], status_code=202)
async def create_job(
    files: list[UploadFile] = File(..., description="Images to denoise"),
    mode: str = Query("patch", pattern="^(patch|resize)$"),
):
    """Start a background batch job; poll GET /jobs/{id} for progress."""
    p = _require_predictor()
    if not files or all(f.filename in (None, "") for f in files):
        raise HTTPException(status_code=400, detail="No files uploaded.")

    payloads: list[tuple[str, bytes]] = []
    for f in files:
        if f.filename and f.filename != "":
            _validate_upload(f)
            payloads.append((f.filename, await _read_upload(f)))
    if not payloads:
        raise HTTPException(status_code=400, detail="No valid files uploaded.")

    job = Job(id=uuid.uuid4().hex, mode=mode, created=time.time(),
              items=[JobItem(id=f"{i:04d}", filename=n)
                     for i, (n, _) in enumerate(payloads)])
    await _store_job(job)

    async def _process():
        async def _run_one(item: JobItem, blob: bytes):
            item.status = "running"
            try:
                png, meta = await _run_denoise(p, blob, job.mode)
                item.png, item.meta, item.status = png, meta, "done"
                item.meta["original_size_bytes"] = len(blob)
                item.meta["result_size_bytes"] = len(png)
            except Exception as e:             # noqa: BLE001
                item.error = str(e)
                item.status = "error"
                logger.warning("Job %s item %s failed: %s",
                               job.id, item.id, e)
        await asyncio.gather(*(_run_one(it, b) for it, b in zip(job.items,
                                                                [x[1] for x in payloads])))
        job.finished = time.time()
        async with _jobs_lock:
            _evict_jobs_locked()
        logger.info("Job %s finished: %s", job.id, job.status)

    asyncio.create_task(_process())
    return {"status": "accepted", "job_id": job.id, "count": len(job.items),
            "poll_url": f"/jobs/{job.id}"}


def _job_payload(job: Job, include_b64: bool) -> dict:
    items = []
    for it in job.items:
        d = {"id": it.id, "filename": it.filename, "status": it.status}
        if it.error:
            d["error"] = it.error
        if it.status == "done":
            d.update(it.meta)
            d["download_url"] = f"/download/{job.id}/{it.id}"
            if include_b64 and it.png:
                d["image_base64"] = base64.b64encode(it.png).decode("ascii")
        items.append(d)
    return {"job_id": job.id, "status": job.status, "mode": job.mode,
            "count": len(job.items),
            "succeeded": sum(1 for i in job.items if i.status == "done"),
            "failed": sum(1 for i in job.items if i.status == "error"),
            "zip_url": f"/jobs/{job.id}/zip", "items": items}


@app.get("/jobs/{job_id}", tags=["vision"])
def get_job(job_id: str, include_base64: bool = Query(False)):
    job = _get_job(job_id)
    return _job_payload(job, include_base64)


@app.get("/jobs/{job_id}/zip", tags=["vision"])
def download_job_zip(job_id: str):
    job = _get_job(job_id)
    done = [i for i in job.items if i.status == "done" and i.png]
    if not done:
        raise HTTPException(status_code=409,
                            detail="No finished results in this job yet.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for it in done:
            stem = Path(it.filename).stem or it.id
            zf.writestr(f"{stem}_denoised.png", it.png)
    return Response(
        content=buf.getvalue(), media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="denoised_{job.id[:8]}.zip"'})


@app.get("/download/{job_id}/{item_id}", tags=["vision"])
def download_item(job_id: str, item_id: str,
                  attach: bool = Query(True, description="Force file download")):
    job = _get_job(job_id)
    item = next((i for i in job.items if i.id == item_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail="Item not found in job.")
    if item.status != "done" or not item.png:
        raise HTTPException(status_code=409,
                            detail=f"Item is not ready (status={item.status}).")
    stem = Path(item.filename).stem or item_id
    disp = "attachment" if attach else "inline"
    return Response(content=item.png, media_type="image/png",
                    headers={"Content-Disposition":
                             f'{disp}; filename="{stem}_denoised.png"'})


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
