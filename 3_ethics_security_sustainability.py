import pandas as pd
import numpy as np
import random
import time
import re
import logging
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from fairlearn.metrics import MetricFrame, selection_rate, false_positive_rate
import joblib
import warnings
import os
from sklearn.base import BaseEstimator, TransformerMixin

# Filter warnings for cleaner output
warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# Set up logging for Security (Step 4)
logging.basicConfig(
    filename='security_audit.log', 
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Custom Transformer for safe SVD with small datasets
class SafeTruncatedSVD(BaseEstimator, TransformerMixin):
    def __init__(self, target_components=100, random_state=None):
        self.target_components = target_components
        self.random_state = random_state
        self.svd = None
        
    def fit(self, X, y=None):
        n_features = X.shape[1]
        n_components = min(self.target_components, n_features - 1)
        # Ensure at least 1 component if features exist
        n_components = max(1, n_components) if n_features > 1 else n_features
        
        self.svd = TruncatedSVD(n_components=n_components, random_state=self.random_state)
        self.svd.fit(X, y)
        return self
        
    def transform(self, X):
        return self.svd.transform(X)

# --- CONFIGURATION ---
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# Set up logging for Security (Step 4)
logging.basicConfig(
    filename='security_audit.log', 
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def generate_mock_data_with_demographics(n_samples=1000) -> pd.DataFrame:
    """
    Generate mock data with synthetic demographic labels to demonstrate fairness checks.
    """
    comments = []
    labels = []
    # Synthetic demographic for fairness testing (e.g., A = Majority group, B = Minority group)
    sensitive_features = [] 
    
    toxic_phrases = ["you are an idiot", "stupid idea", "i hate you", "this is garbage", "moron"]
    safe_phrases = ["great job", "i agree", "thanks for sharing", "hello everyone", "well done"]
    identity_phrases = ["i am a woman", "black lives matter", "muslim community", "asian american"]
    
    # We purposefully inject a bias: Identity phrases (often from Group B) are more likely to be 
    # incorrectly labeled as toxic in historical data or by naive models.
    for _ in range(n_samples):
        r = random.random()
        group = random.choice(['Group_A', 'Group_B'])
        
        if r < 0.4:  # Toxic
            comments.append(random.choice(toxic_phrases))
            labels.append(1)
        elif r < 0.8:  # Safe
            comments.append(random.choice(safe_phrases))
            labels.append(0)
        else:  # Identity/nuanced (Often Group B)
            comments.append(random.choice(identity_phrases))
            # Artificial bias: if group B mentions identity, label might be noisy (1) due to past bias
            labels.append(1 if group == 'Group_B' and random.random() < 0.3 else 0)
            
        sensitive_features.append(group)
            
    return pd.DataFrame({
        'text': comments, 
        'is_toxic': labels,
        'demographic_group': sensitive_features
    })

# --- STEP 4: SECURITY ENHANCEMENTS ---
def validate_input(text: str) -> bool:
    """
    Validate input to prevent injection or processing of malicious payloads.
    Returns True if valid, False if suspicious.
    """
    if not isinstance(text, str):
        logging.error(f"Invalid input type: {type(text)}")
        return False
    
    if len(text.strip()) == 0 or len(text) > 2000: # Too short or extremely long (buffer overflow risk)
        logging.warning("Input length out of bounds.")
        return False
    
    # Check for script injection patterns (basic XSS/HTML injection check)
    if re.search(r'<script.*?>|javascript:|onload=', text, re.IGNORECASE):
        logging.critical(f"Suspicious script payload detected: {text[:50]}...")
        return False
        
    return True

def clean_and_validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Filter out malicious inputs before processing."""
    valid_mask = df['text'].apply(validate_input)
    invalid_count = (~valid_mask).sum()
    if invalid_count > 0:
        print(f"[SECURITY] Filtered out {invalid_count} suspicious or invalid inputs.")
    return df[valid_mask].copy()

def main():
    print("--- 3. Ethics, 4. Security, 5. Sustainability Model ---")
    start_time = time.time()
    
    print("Loading data...")
    df = generate_mock_data_with_demographics(5000)
    
    # 1. Evaluate Security: Validate Inputs (Step 4)
    # Let's inject a malicious payload to see the security filter work
    malicious_row = pd.DataFrame({'text': ["<script>alert('XSS')</script>"], 'is_toxic': [1], 'demographic_group': ['Group_A']})
    df = pd.concat([df, malicious_row], ignore_index=True)
    
    df = clean_and_validate_data(df)
    
    # Pre-processing
    df['clean_text'] = df['text'].str.lower()
    
    X = df['clean_text']
    y = df['is_toxic']
    A = df['demographic_group'] # Sensitive attribute for Fairlearn
    
    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y, A, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    
    # --- STEP 5: SUSTAINABILITY OPTIMIZATIONS ---
    # We use joblib memory caching. If we run this exact pipeline again, 
    # the transformations and model fitting can be loaded from cache, saving compute energy.
    cache_dir = './pipeline_cache'
    os.makedirs(cache_dir, exist_ok=True)
    memory = joblib.Memory(location=cache_dir, verbose=0)
    
    print("Building cached, compressed pipeline (Sustainability)...")
    # Using TruncatedSVD for Model Compression (Dimensionality Reduction)
    # Reduces the memory footprint and speeds up inference significantly for large vocabularies.
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english')),
        ('svd', SafeTruncatedSVD(target_components=100, random_state=RANDOM_SEED)), # Compression
        ('clf', LogisticRegression(random_state=RANDOM_SEED))
    ], memory=memory)  # Caching intermediate steps!
    
    # Train the pipeline
    pipeline.fit(X_train, y_train)
    
    # Save the full model artifact
    joblib.dump(pipeline, 'compressed_toxic_model.joblib')
    
    print("Evaluating model...")
    predictions = pipeline.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    print(f"Overall Accuracy: {acc:.4f}\n")
    
    # --- STEP 3: ETHICS & FAIRNESS (Fairlearn) ---
    print("--- Fairness Analysis (Step 3) ---")
    # We want to check if our model unfairly flags "Group B" (e.g., minorities) as toxic more often than "Group A".
    # We measure False Positive Rate: predicting 'toxic' when it is actually 'safe'.
    
    metrics = {
        'accuracy': accuracy_score,
        'false_positive_rate': false_positive_rate,
        'selection_rate': selection_rate # Rate at which it predicts 1 (toxic)
    }
    
    metric_frame = MetricFrame(
        metrics=metrics,
        y_true=y_test,
        y_pred=predictions,
        sensitive_features=A_test
    )
    
    print("Metrics by Demographic Group:")
    print(metric_frame.by_group)
    print("\nFairness Disparity (Difference between groups):")
    print(metric_frame.difference())
    
    print("\n[Ethics Note]: If the False Positive Rate is significantly higher for one group,")
    print("the model is exhibiting bias. This requires careful re-sampling or debiasing before deployment.")
    
    end_time = time.time()
    print(f"\nExecution Time: {end_time - start_time:.4f} seconds")

if __name__ == "__main__":
    main()
