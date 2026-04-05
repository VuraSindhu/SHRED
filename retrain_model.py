import sys
sys.path.insert(0, '.')
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Load data without aggressive cleaning
print("=== LOADING DATA ===")
df = pd.read_csv('data/raw/email_dataset.csv')
# Only remove rows with NaN values, NOT duplicates
df = df.dropna()
print(f"Total samples: {len(df)}")
print(f"Spam (1): {(df['label']==1).sum()}, Ham (0): {(df['label']==0).sum()}\n")

# Split
X = df['text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
print(f"Train - Spam: {(y_train==1).sum()}, Ham: {(y_train==0).sum()}")
print(f"Test - Spam: {(y_test==1).sum()}, Ham: {(y_test==0).sum()}\n")

# Vectorize
print("=== VECTORIZING TEXT ===")
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', min_df=2, max_df=0.9)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print(f"Features generated: {X_train_vec.shape[1]}\n")

# Save vectorizer
os.makedirs('models', exist_ok=True)
joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
print("Vectorizer saved\n")

# Train
print("=== TRAINING MODEL ===")
model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.05, random_state=42, eval_metric='logloss')
model.fit(X_train_vec, y_train, verbose=0)

# Evaluate
y_pred = model.predict(X_test_vec)
y_pred_proba = model.predict_proba(X_test_vec)
acc = accuracy_score(y_test, y_pred)

print(f"Test Accuracy: {acc:.4f}\n")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# Save
joblib.dump(model, 'models/xgboost_model.pkl')
print("Model saved\n")

# Test spam samples
print("=== QUICK TEST ===")
test_samples = [
    ("Verify your identity Click here to verify your account immediately", "SPAM"),
    ("Hi, it was great meeting you yesterday", "HAM"),
    ("Urgent! Update banking details https://fake-bank.com/login", "SPAM"),
    ("The meeting is rescheduled to 3 PM", "HAM"),
]

for text, expected in test_samples:
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    pred_label = "SPAM" if pred == 1 else "HAM"
    conf = max(proba) * 100
    status = "✓" if (pred == 1 and expected == "SPAM") or (pred == 0 and expected == "HAM") else "✗"
    print(f"{status} {pred_label} ({conf:.1f}%) - {text[:50]}...")
