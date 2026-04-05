# SHRED - Email Spam Detection

SHRED is a FastAPI-based spam detection project that predicts whether an email text is spam (`is_spam=true`) or not, and returns a confidence score.

## Features
- FastAPI backend with prediction endpoint
- Web UI for quick manual testing
- Health check endpoint for service monitoring
- Trained model loading through `XGBoostClassifier`
- Input validation for empty email text

## Tech Stack
- Python
- FastAPI + Uvicorn
- scikit-learn / XGBoost
- pandas, numpy, nltk, spaCy

## Project Structure
See `project-email-spam-detection.md` for architecture and folder-level details.

## Architecture Flow
1. User enters email text in the web UI or sends JSON to `POST /predict`.
2. FastAPI validates request input (rejects empty/whitespace text with `400`).
3. Text is converted into features using the project feature extraction pipeline.
4. `XGBoostClassifier` loads trained artifacts and performs prediction.
5. API returns:
   - `is_spam` (`true`/`false`)
   - `confidence` (probability score)
6. UI renders the result card with prediction and confidence.

## Folder-by-Folder Explanation
- `src/api/` - FastAPI app, routes, and static UI files.
- `src/models/` - Model wrappers and ensemble-related implementation.
- `src/` - Core ML pipeline code: preprocessing, feature extraction, training helpers.
- `data/` - Input datasets and data resources used for training/inference.
- `models/` - Saved model/vectorizer artifacts loaded at runtime.
- `tests/` - Unit/integration tests for API, preprocessing, and models.
- `notebooks/` - Experimental notebooks for analysis/training iterations.

## Demo Steps for External Review
1. Start server:
   ```bash
   uvicorn src.api.app:app --host 127.0.0.1 --port 8000
   ```
2. Open `http://127.0.0.1:8000` and show the UI.
3. Submit a normal email sample and show safe/ham output.
4. Submit a spam-like sample and show spam output + confidence.
5. Open `http://127.0.0.1:8000/health` and show `{"status":"ok"}`.
6. Send blank input to demonstrate validation (`400` from backend).
7. Optionally show API docs at `http://127.0.0.1:8000/docs`.

## Getting Started

### 1) Clone and enter project
```bash
git clone https://github.com/VuraSindhu/SHRED.git
cd SHRED
```

### 2) Create virtual environment (recommended)
```bash
python -m venv .venv
```

On Windows:
```bash
.venv\Scripts\activate
```

On Linux/macOS:
```bash
source .venv/bin/activate
```

### 3) Install dependencies
```bash
pip install -r requirements.txt
```

### 4) Run the API server
```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

### 5) Open the app
- UI: `http://127.0.0.1:8000`
- Health: `http://127.0.0.1:8000/health`
- Swagger docs: `http://127.0.0.1:8000/docs`

## API Usage

### POST `/predict`
Request:
```json
{
  "text": "Congratulations! You won a free prize."
}
```

Response:
```json
{
  "is_spam": true,
  "confidence": 0.78
}
```

Validation:
- Returns `400` if `text` is empty or only whitespace.

## Notes
- If model/vectorizer files are missing, prediction may fail with `500` until model artifacts are generated.
- Large local folders such as `.venv/` and `python-embed/` are excluded via `.gitignore`.
