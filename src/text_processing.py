import nltk
import spacy
import re

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('stopwords')

nlp = spacy.load("en_core_web_sm")

def preprocess_text(text):
    """
    Preprocess text: lowercase, remove special characters, tokenization, stopword removal.
    """
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if not token.is_stop]
    
    return " ".join(tokens)
