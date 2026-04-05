import pandas as pd
import numpy as np

def load_data(filepath):
    """
    Load data from a CSV file.
    """
    return pd.read_csv(filepath)

def clean_data(df):
    """
    Clean the dataframe.
    """
    # Drop duplicates
    df = df.drop_duplicates()
    # Drop missing values
    df = df.dropna()
    return df

def split_data(df, test_size=0.2):
    """
    Split data into training and testing sets.
    """
    from sklearn.model_selection import train_test_split
    X = df['text']
    y = df['label']
    return train_test_split(X, y, test_size=test_size, random_state=42)
