import pandas as pd
import numpy as np
import random
import time
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

def generate_mock_data(n_samples=5000):
    comments = []
    labels = []
    toxic_phrases = ["you are an idiot", "stupid idea", "i hate you", "this is garbage", "moron"]
    safe_phrases = ["great job", "i agree", "thanks for sharing", "hello everyone", "well done"]
    for _ in range(n_samples):
        if random.random() < 0.3:
            comments.append(random.choice(toxic_phrases) + " " + str(random.random()))
            labels.append(1)
        else:
            comments.append(random.choice(safe_phrases) + " " + str(random.random()))
            labels.append(0)
    return pd.DataFrame({'text': comments, 'is_toxic': labels})

class SafeTruncatedSVD(BaseEstimator, TransformerMixin):
    def __init__(self, target_components=100, random_state=None):
        self.target_components = target_components
        self.random_state = random_state
        self.svd = None
    def fit(self, X, y=None):
        n_features = X.shape[1]
        n_components = min(self.target_components, n_features - 1)
        n_components = max(1, n_components) if n_features > 1 else n_features
        self.svd = TruncatedSVD(n_components=n_components, random_state=self.random_state)
        self.svd.fit(X, y)
        return self
    def transform(self, X):
        return self.svd.transform(X)

def run_unoptimized(X_train, y_train, X_test):
    start = time.time()
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    model = LogisticRegression(random_state=42)
    model.fit(X_train_vec, y_train)
    model.predict(X_test_vec)
    return time.time() - start

def run_optimized(X_train, y_train, X_test, memory):
    start = time.time()
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000)),
        ('svd', SafeTruncatedSVD(target_components=100, random_state=42)),
        ('clf', LogisticRegression(random_state=42))
    ], memory=memory)
    pipeline.fit(X_train, y_train)
    pipeline.predict(X_test)
    return time.time() - start

def main():
    df = generate_mock_data(20000) # Larger dataset to show difference
    X = df['text'].str.lower()
    y = df['is_toxic']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("--- 1. Baseline (Unoptimized) Run ---")
    t_unopt = run_unoptimized(X_train, y_train, X_test)
    print(f"Time: {t_unopt:.4f} seconds\n")

    print("--- 2. Optimized Run (First time, populating cache) ---")
    cache_dir = './sustainability_cache'
    os.makedirs(cache_dir, exist_ok=True)
    memory = joblib.Memory(location=cache_dir, verbose=0)
    t_opt_1 = run_optimized(X_train, y_train, X_test, memory)
    print(f"Time: {t_opt_1:.4f} seconds (- SVD dimensionality reduction applied)\n")

    print("--- 3. Optimized Run (Second time, reading from joblib cache) ---")
    t_opt_2 = run_optimized(X_train, y_train, X_test, memory)
    print(f"Time: {t_opt_2:.4f} seconds (- Cached intermediate steps utilized)\n")
    
    # Save the report
    with open('Sustainability_Report.txt', 'w') as f:
        f.write("Sustainability & Performance Optimization Report\n")
        f.write("================================================\n")
        f.write(f"1. Unoptimized Runtime (Memory/CPU heavy): {t_unopt:.4f}s\n")
        f.write(f"2. Optimized (SVD Compression) Initial Target Runtime: {t_opt_1:.4f}s\n")
        f.write(f"3. Optimized + Cached (Joblib) Runtime: {t_opt_2:.4f}s\n")
        f.write("\nKey Improvements:\n")
        f.write("- TruncatedSVD reduces the dimensionality of the TF-IDF matrix, decreasing the memory footprint required for Logistic Regression.\n")
        f.write("- Joblib caches the heavy vectorization and SVD steps on disk. Subsequent runs (e.g., hyperparameter tuning) bypass redundant computation, saving significant energy and time.\n")
        
    print("Report saved to Sustainability_Report.txt")

if __name__ == "__main__":
    main()
