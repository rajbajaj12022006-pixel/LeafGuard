# LeafGuard Build Plan

Offline Local ML Plant Disease Detector & Botanical Logbook (ONNX Runtime CPU + FastAPI + Notion-style Workspace UI).

## Folder Structure

```text
leafguard/
├── .claude/
│   └── napkin.md
├── PLAN.md
├── README.md
├── .env.example
├── .gitignore
├── render.yaml
├── requirements.txt
├── pyproject.toml
├── uploads/
├── model_cache/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   ├── database.py
│   ├── models.py
│   ├── schemas.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── classifier.py
│   │   └── remedies.py
│   └── routers/
│       ├── __init__.py
│       └── scans.py
├── frontend/
│   └── index.html
└── tests/
    ├── conftest.py
    ├── test_classifier.py
    └── test_scans.py
```

## Database Schema (`scan_records`)

- `id`: Integer PK
- `plant_label`: String(100), indexed, non-null, default `"Unlabeled Plant"`
- `notes`: String(500), nullable
- `filename`: String(255), non-null
- `image_url`: String(255), non-null
- `raw_label`: String(255), non-null
- `plant_name`: String(100), non-null
- `disease_name`: String(150), non-null
- `status`: String(20), indexed, non-null (`"healthy" | "diseased" | "uncertain"`)
- `confidence`: Float, non-null
- `is_low_confidence`: Boolean, non-null, default `False`
- `top_predictions_json`: Text, non-null
- `remedy_json`: Text, non-null
- `created_at`: UTC DateTime, indexed, non-null

## FastAPI Endpoints

- `GET /health`
- `POST /scans/predict`
- `GET /scans` (`plant_label`, `status`, `limit`)
- `GET /scans/{scan_id}`
- `PATCH /scans/{scan_id}`
- `DELETE /scans/{scan_id}`
- `GET /plants`
- `GET /plants/{plant_label}/timeline`
- `GET /uploads/{filename}` (StaticFiles)
- `GET /` (`frontend/index.html`)

## Phased Checklist & Validators

### Phase 0 — Plan, Napkin & Project Scaffold
- [x] Create `.claude/napkin.md`
- [x] Create `PLAN.md`
- [x] Create `requirements.txt`, `pyproject.toml`, `.env.example`, `.gitignore`, `render.yaml`
- [x] Install dependencies in the active Python environment
- Validator: `python -c "import fastapi, sqlalchemy, PIL, numpy, onnxruntime, huggingface_hub, pytest"`

### Phase 1 — Database, ONNX Classifier, Low-Confidence Guard & Remedies
- [x] Implement `app/__init__.py`, `app/config.py`, `app/database.py`, `app/models.py`, `app/schemas.py`
- [x] Implement `app/services/__init__.py`, `app/services/classifier.py`, `app/services/remedies.py`
- [x] Write `tests/conftest.py` and `tests/test_classifier.py`
- Validators:
  - `ruff check app tests`
  - `pytest tests/test_classifier.py -v --tb=short`

### Phase 2 — FastAPI Endpoints, Plant Labels & Recovery Timeline
- [x] Implement `app/routers/__init__.py`, `app/routers/scans.py`, `app/main.py`
- [x] Write `tests/test_scans.py`
- Validators:
  - `ruff check app tests`
  - `pytest -v --tb=short`

### Phase 3 — Notion-Style Botanical Workspace UI & Printable Report
- [x] Build `frontend/index.html` with Notion design tokens and `@media print` sheet
- [x] Mount `frontend/index.html` at `GET /` in `app/main.py`
- [x] Run foreground smoke test on `GET /` and `GET /health`
- Validators:
  - `ruff check app tests`
  - `pytest -v --tb=short`

### Phase 4 — Live ONNX Sanity Check, README & Closeout
- [x] Run live ONNX inference sanity check (`MOCK_ML=false`) on synthetic RGB image
- [x] Write `README.md`
- [x] Check off all phases in `PLAN.md` and curate `.claude/napkin.md`
- Validators:
  - `ruff check .`
  - `pytest -v --tb=short`
