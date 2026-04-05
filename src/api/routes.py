from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from src.feature_extraction import extract_features
from src.models.xgboost_classifier import XGBoostClassifier
import pandas as pd

router = APIRouter()

# Load model and vectorizer on startup (or lazily)
model = XGBoostClassifier()
model.load()

class EmailRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    is_spam: bool
    confidence: float

@router.get("/health")
async def health_check():
    return {"status": "ok"}

@router.post("/predict", response_model=PredictionResponse)
async def predict_spam(email: EmailRequest):
    if not email.text or not email.text.strip():
        raise HTTPException(status_code=400, detail="Email text cannot be empty.")

    # 1. Preprocess text (basic wrapper)
    text_data = pd.Series([email.text.strip()])

    try:
        # 2. Extract features (using the saved vectorizer implicitly)
        features, _ = extract_features(text_data, save_vectorizer=False)

        # 3. Predict
        prediction = model.predict(features)[0]
        proba = model.predict_proba(features)[0]

        # Get confidence of the predicted class
        confidence = float(proba[prediction])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return {"is_spam": bool(prediction), "confidence": confidence}
