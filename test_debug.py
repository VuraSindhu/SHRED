import sys
sys.path.insert(0, '.')
import joblib
import pandas as pd
from src.feature_extraction import extract_features
from src.models.xgboost_classifier import XGBoostClassifier

print("Debugging API issue...\n")

# Load vectorizer
vec = joblib.load('models/tfidf_vectorizer.pkl')
print(f"✓ Vectorizer loaded: {len(vec.get_feature_names_out())} features")

# Load model
model = joblib.load('models/xgboost_model.pkl')
print(f"✓ Model loaded: {type(model)}")

# Test extraction
test_text = pd.Series(["Verify your identity"])
try:
    features, vec_ret = extract_features(test_text, save_vectorizer=False)
    print(f"✓ Features extracted: shape {features.shape}")
except Exception as e:
    print(f"✗ Feature extraction error: {e}")

# Test prediction directly
try:
    clf = XGBoostClassifier()
    clf.load()
    pred = clf.predict(features)
    proba = clf.predict_proba(features)
    print(f"✓ Prediction: {pred[0]} ({max(proba[0])*100:.1f}%)")
except Exception as e:
    print(f"✗ Prediction error: {e}")
