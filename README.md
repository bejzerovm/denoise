# Lab 4 — Document Denoising Web Service (Part 2)

FastAPI backend + trivial frontend for the **BaselineUNet** denoising
autoencoder from Part 1 (*Denoising Dirty Documents*). Backend and frontend run
in Docker containers and communicate through **Docker Compose**.

```
Browser ── http://localhost:8080 ──> nginx (frontend container)
                                        │  static files: index.html / app.js / style.css
                                        └─ proxy /api/* ──> FastAPI (api container, :8000)
                                                              └── PyTorch BaselineUNet (models/best_model.pt)
```

## Project layout

```
.
├── app/                    # FastAPI backend
│   ├── main.py             # routes: GET /health, POST /denoise, logging, errors
│   ├── model.py            # BaselineUNet (identical to the training notebook)
│   └── inference.py        # preprocess → model → postprocess pipeline
├── frontend/               # static HTML/CSS/JS served by nginx
│   ├── index.html, app.js, style.css, favicon.svg
│   ├── nginx.conf.template # proxies /api/ -> api:8000 (compose service name)
│   ├── entrypoint.sh       # renders config, injects API_URL env into config.js
│   └── Dockerfile
├── models/                 # <-- put your trained best_model.pt HERE
├── scripts/
│   ├── make_dummy_weights.py  # untrained checkpoint for testing without weights
│   └── smoke_test.py          # end-to-end HTTP check against a running server
├── tests/                  # pytest suite (runs with an UNTRAINED model)
├── docker-compose.yml
├── Dockerfile              # backend image (CPU torch)
└── requirements.txt / requirements-dev.txt
```

## Quick start (Docker Compose)

```bash
# 1) Put trained weights into ./models/best_model.pt
#    (or generate an untrained placeholder for testing:)
python scripts/make_dummy_weights.py

# 2) Build & run  (default is the CPU build of PyTorch — works on macOS too)
docker compose build
docker compose up
# or: docker compose up --build -d

# On a Linux/WSL2 host with an NVIDIA GPU, build the CUDA variant instead:
#   TORCH_VARIANT=cu124 docker compose up --build -d
# Note: Docker Desktop on macOS (Apple Silicon) has no NVIDIA GPU support,
# so keep the default "cpu" there (run natively with python to use MPS).

# 3) Open the app
#    Frontend:  http://localhost:8080     (nginx, proxies /api -> backend)
#    API docs:  http://localhost:8000/docs
#    Health:    http://localhost:8000/health
```

Usage scenario: open the frontend → choose a dirty document image (PNG/JPG/BMP/WEBP/TIFF,
≤ 10 MB) → press **Denoise** → original and cleaned images are shown side by side,
plus response metadata (device, sizes, server time).

## API

| Method | Path      | Description                                                        |
|--------|-----------|--------------------------------------------------------------------|
| GET    | `/health` | liveness/readiness; `503` + `"model_loaded": false` if no weights  |
| POST   | `/denoise`| multipart field `file`; returns PNG (`?format=image`, default) or JSON with base64 PNG + metadata (`?format=json`) |

Error contract:

| HTTP | When                                                   |
|------|--------------------------------------------------------|
| 400  | no file / empty file                                   |
| 413  | file larger than `MAX_UPLOAD_MB`                       |
| 415  | unsupported extension                                  |
| 422  | undecodable content, image too small                   |
| 503  | model weights not loaded                               |

Environment variables (backend): `MODEL_WEIGHTS_PATH`, `DEVICE` (`auto|cpu|cuda`),
`MODEL_BASE`, `MODEL_DEPTH`, `MAX_UPLOAD_MB`, `LOG_DIR`.
Frontend: `API_UPSTREAM` (default `api:8000`), `API_URL` (default `/api`).

Logs go to **console and rotating file** `logs/api.log` (mounted volume).

## Local development (without Docker)

```bash
pip install -r requirements.txt -r requirements-dev.txt
python scripts/make_dummy_weights.py          # skip if you have real weights
uvicorn app.main:app --reload --port 8000     # frontend also served at /
```

## Tests

The whole suite runs against an **untrained** randomly-initialised model
(contract/robustness testing does not require trained weights):

```bash
pytest                # unit + API + inference + degraded-mode tests
python scripts/smoke_test.py --url http://localhost:8000   # e2e vs running server/compose
```

## Notes on preprocessing parity with Part 1

* grayscale conversion (`L`), normalization to `[0, 1]`;
* longest side capped at 2048 px (LANCZOS), aspect ratio preserved, no crop;
* arbitrary input sizes supported — the network pads internally and crops back;
* output is saved as lossless PNG in the same pixel size as the fed input.
