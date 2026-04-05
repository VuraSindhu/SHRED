from src.data_preprocessing import load_data, clean_data, split_data
from src.feature_extraction import extract_features
from src.models.xgboost_classifier import XGBoostClassifier
from sklearn.metrics import accuracy_score, classification_report

def train_pipeline():
    # 1. Load Data
    print("Loading data...")
    df = load_data('data/raw/email_dataset.csv')
    
    # 2. Clean Data
    print("Cleaning data...")
    df = clean_data(df)
    
    # 3. Split Data
    print("Splitting data...")
    X_train_text, X_test_text, y_train, y_test = split_data(df)
    
    # 4. Feature Extraction
    print("Extracting features...")
    # Fit vectorizer on training data and save it
    X_train_features, _ = extract_features(X_train_text, save_vectorizer=True)
    # Transform test data using the saved vectorizer (loaded implicitly or we could pass it)
    X_test_features, _ = extract_features(X_test_text, save_vectorizer=False)
    
    # 5. Train Model
    print("Training XGBoost model...")
    xgb_model = XGBoostClassifier()
    xgb_model.train(X_train_features, y_train)
    
    # 6. Evaluate
    print("Evaluating model...")
    predictions = xgb_model.predict(X_test_features)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, predictions))
    
    # 7. Save Model
    print("Saving model...")
    xgb_model.save()
    print("Training complete!")

if __name__ == "__main__":
    train_pipeline()
