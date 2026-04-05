import sys
sys.path.insert(0, r'c:\Users\lenovo\Desktop\Spam Detection\Spam Detection\email-spam-detection')

import joblib
import os

# Check vectorizer
vectorizer_path = 'models/tfidf_vectorizer.pkl'
if os.path.exists(vectorizer_path):
    vec = joblib.load(vectorizer_path)
    print(f"Vectorizer loaded: {type(vec)}")
    print(f"Vocabulary size: {len(vec.vocabulary_)}")
else:
    print("Vectorizer not found!")

# Check model
model_path = 'models/xgboost_model.pkl'
if os.path.exists(model_path):
    model = joblib.load(model_path)
    print(f"\nModel loaded: {type(model)}")
    print(f"Model classes: {model.classes_}")
    print(f"n_estimators: {model.n_estimators}")
    
    # Test prediction
    from src.models.xgboost_classifier import XGBoostClassifier
    clf = XGBoostClassifier()
    clf.load()
    
    # Test with a simple feature vector
    import numpy as np
    test_features = np.zeros((1, 5000))  # 5000 features like vectorizer
    pred = clf.predict(test_features)
    proba = clf.predict_proba(test_features)
    print(f"\nZero vector prediction: {pred[0]}")
    print(f"Zero vector probabilities: {proba[0]}")
else:
    print("Model not found!")
