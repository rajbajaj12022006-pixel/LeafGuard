# LeafGuard — Offline Local ML Plant Disease Detector & Botanical Logbook

LeafGuard is a lightweight FastAPI + ONNX Runtime web application for diagnosing plant leaf diseases 100% locally on CPU, tracking individual plants over time, and printing clean botanical care reports. It uses `onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX` (~9 MB, 38 PlantVillage classes across 14 crops) with zero PyTorch or Transformers dependencies.

**Live Demo:** https://leafguard-8yxs.onrender.com

## Run Locally

1. Create and activate a virtual environment (Python 3.11–3.13):

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the server:

```bash
python -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser. On the first real prediction, the ONNX model and config files are downloaded once into `model_cache/` and reused offline.

## Low-Confidence Guard (`CONFIDENCE_THRESHOLD`)

Predictions with top softmax confidence below `CONFIDENCE_THRESHOLD` (default `0.60`) are marked `status="uncertain"` and `is_low_confidence=true`. Instead of guessing a chemical or organic treatment plan, LeafGuard warns that the leaf may be outside the 38 known PlantVillage crop classes or unclear, and shows 4 concrete photo-retake steps (single leaf framing, plain background, indirect daylight, sharp focus).

## Free Render Deployment (3 Steps)

1. Push this repository to GitHub and create a new **Blueprint** on Render pointing to `render.yaml` (`plan: free`, `MOCK_ML=false`, `CONFIDENCE_THRESHOLD=0.60`).
2. _(Optional for persistent history)_ Create a free PostgreSQL database (such as Neon) and set `DATABASE_URL` in Render's Environment settings (`postgres://` URLs are automatically normalized to `postgresql://`).
3. Deploy — Render builds with `pip install -r requirements.txt` and starts `uvicorn app.main:app --host 0.0.0.0 --port $PORT` well within the 512 MB RAM tier.

## Tests & Linting

```bash
ruff check .
pytest -v --tb=short
```
