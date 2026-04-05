# Project Architecture - SHRED

## Overview
SHRED is an email spam detection system with a FastAPI service layer and ML inference pipeline. Users submit raw email text, the system extracts features, runs a trained model, and returns spam classification with confidence.

## Request Flow
1. Client sends email content to `POST /predict`
2. API validates input (`text` must be non-empty)
3. Feature extraction converts text into model-ready vectors
4. `XGBoostClassifier` predicts class and probability
5. API returns:
   - `is_spam` (boolean)
   - `confidence` (float)

## Key Directories
- `src/api/`
  - `app.py`: FastAPI app entrypoint and static UI mount
  - `routes.py`: `/health` and `/predict` routes
  - `static/index.html`: web UI

- `src/models/`
  - model wrappers and ensemble logic (`xgboost_classifier.py`, `ensemble.py`, etc.)

- `src/`
  - preprocessing, feature extraction, and training utilities

- `data/`
  - dataset inputs used by training/inference pipeline

- `models/`
  - serialized model artifacts (expected by runtime model loader)

- `tests/`
  - test modules for preprocessing, API, and models

## Main Endpoints
- `GET /` -> serves UI
- `GET /health` -> health status
- `POST /predict` -> spam prediction

## Local Run Commands
```bash
pip install -r requirements.txt
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

## Suggested Demo Script (External Review)
1. Open `/health` and show status is `ok`
2. Submit a normal email sample and show prediction
3. Submit a spam-like sample and compare confidence
4. Submit blank input to show validation (`400` handling)
