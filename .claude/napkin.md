# LeafGuard Engineering Napkin

Priority-sorted operational runbook. Max 10 items per category. Update only on reusable repo or toolchain discoveries.

## Execution & Validation
- [2026-12-09] Never claim a phase or criterion is complete from memory or stale output.
  Do instead: Run every phase validator directly in the foreground after the final edit and record the observed PASS.
- [2026-12-09] Keep `ruff` and `pytest` fast and deterministic during local development.
  Do instead: Run tests with `MOCK_ML=true` via `tests/conftest.py` so ONNX weights are never downloaded during unit/API tests.

## Shell & Command Reliability
- [2026-12-09] Windows PowerShell 5.1 does not support bash `&&` or `||` command chaining.
  Do instead: Use `;` between commands and check `$LASTEXITCODE` explicitly.
- [2026-12-09] Python 3.15 lacks prebuilt `onnxruntime` wheels on Windows.
  Do instead: Use the project `.venv` backed by Python 3.13 (`.\.venv\Scripts\python.exe`) for all installs, linting, and tests.
- [2026-12-09] Starlette `StaticFiles(directory=...)` caches `all_directories` at instantiation time.
  Do instead: Update both `.directory` and `.all_directories` inside FastAPI `lifespan` so test overrides to `settings.UPLOAD_DIR` serve uploaded files cleanly.

## Domain Behavior Guardrails
- [2026-12-09] Never install `torch` or `transformers`; Render free tier is capped at 512 MB RAM.
  Do instead: Use only `onnxruntime`, `huggingface-hub`, `numpy`, and `pillow` for inference.
- [2026-12-09] `onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX` uses `size.shortest_edge=256` with `do_center_crop=true` (`224x224`) and human-readable `id2label` strings like `"Tomato with Late Blight"`.
  Do instead: Resize shortest edge to `256` and center-crop to `224x224` (matching fixed ONNX input dims), check local `model_cache/` before calling `hf_hub_download`, and parse both `___`/`_` and `" with "`/`"Healthy ... Plant"` label formats.
- [2026-12-09] Low-confidence predictions (`confidence < CONFIDENCE_THRESHOLD`) must not emit disease treatment advice.
  Do instead: Force `status="uncertain"`, `is_low_confidence=True`, and return photo retake guidance (`is_retake_guidance=True`).
- [2026-12-09] SQLite `check_same_thread=False` breaks PostgreSQL engines, and `postgres://` fails SQLAlchemy 2.x.
  Do instead: Normalize `postgres://` to `postgresql://` and only pass `connect_args={"check_same_thread": False}` when the URL starts with `sqlite`.

## User Directives
- [2026-12-09] Follow the locked LeafGuard specification literally without adding unrequested frameworks, Viva/FAQ tabs, or marketing sections.
  Do instead: Implement one phase at a time strictly inside that phase's allowed write scope.
- [2026-12-09] Follow the anti-AI-slop Notion Botanical Workspace UI rules in `frontend/index.html`.
  Do instead: Use `#ffffff` / `#f6f5f4` / `#fafaf9` light canvas, `#5645d4` rectangular `rounded-[8px]` primary buttons, and dedicated `@media print` styling.
