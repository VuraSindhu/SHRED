import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

def extract_features(text_data, save_vectorizer=False, vectorizer_path='models/tfidf_vectorizer.pkl'):
    """
    Extract features from text data using TF-IDF.
    """
    if save_vectorizer:
        vectorizer = TfidfVectorizer(max_features=5000)
        features = vectorizer.fit_transform(text_data)
        os.makedirs(os.path.dirname(vectorizer_path), exist_ok=True)
        joblib.dump(vectorizer, vectorizer_path)
    else:
        if os.path.exists(vectorizer_path):
            vectorizer = joblib.load(vectorizer_path)
            features = vectorizer.transform(text_data)
        else:
             # Fallback if no vectorizer exists (e.g. during initial testing)
            vectorizer = TfidfVectorizer(max_features=5000)
            features = vectorizer.fit_transform(text_data)

    return features, vectorizer

def extract_metadata_features(df):
    """
    Extract metadata features like email length, etc.
    """
    df['length'] = df['text'].apply(len)
    # Add more metadata extraction logic here
    return df[['length']]
