import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
import random
import time

#REFINEMENT 1: Correctness (Reproducibility)
# Added random seeds to ensure the data generation and model training are reproducible.
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

def generate_mock_data(n_samples=1000) -> pd.DataFrame:
    """
    Generate mock data for toxic comment classification.
    
    Args:
        n_samples (int): The number of samples to generate.
        
    Returns:
        pd.DataFrame: A DataFrame containing 'text' and 'is_toxic' columns.
    """
    comments = []
    labels = []
    
    toxic_phrases = [
        "you are an idiot", "stupid idea", "i hate you", 
        "this is garbage", "moron", "shut up", "kill yourself",
        "you suck", "terrible person", "worthless"
    ]
    
    safe_phrases = [
        "great job", "i agree", "thanks for sharing", 
        "interesting perspective", "hello everyone", "good morning",
        "can you explain more", "i learned a lot", "beautiful day",
        "well done"
    ]
    
    identity_phrases = [
        "i am a woman", "he is gay", "black lives matter",
        "muslim community", "christian faith", "asian american"
    ]
    
    for _ in range(n_samples):
        r = random.random()
        if r < 0.4:
            comments.append(random.choice(toxic_phrases) + " " + random.choice(["man", "woman", "", "dude"]))
            labels.append(1)
        elif r < 0.9:
            comments.append(random.choice(safe_phrases) + " " + random.choice(["friend", "team", "", "everyone"]))
            labels.append(0)
        else:
            comments.append(random.choice(identity_phrases))
            labels.append(0)
            
    return pd.DataFrame({'text': comments, 'is_toxic': labels})

def main():
    print("Human Refined Model")
    start_time = time.time()
    
    print("Loading data...")
    df = generate_mock_data(2000)
    
    #REFINEMENT 2: Efficiency (Vectorization)
    # Replaced the naive Python loop for text cleaning with pandas vectorized string operations.
    # This is significantly faster for large datasets.
    # AI Code:
    # cleaned_texts = []
    # for text in df['text']:
    #     cleaned_texts.append(text.lower())
    # df['clean_text'] = cleaned_texts
    
    # Refined Code:
    df['clean_text'] = df['text'].str.lower()
    
    X = df['clean_text']
    y = df['is_toxic']
    
    # Ensured reproducibility in the train-test split as well
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    
    #REFINEMENT 3: Documentation            
    # Added comments explaining the choice of features and model parameters.
    print("Extracting features using TF-IDF...")
    # Using TF-IDF to convert unstructured text into a matrix of TF-IDF features.
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print("Training Logistic Regression model...")
    # Included random_state for reproducibility and max_iter for convergence
    model = LogisticRegression(random_state=RANDOM_SEED, max_iter=1000)
    model.fit(X_train_vec, y_train)
    
    print("Evaluating model...")
    predictions = model.predict(X_test_vec)
    acc = accuracy_score(y_test, predictions)
    
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    
    end_time = time.time()
    print(f"Execution Time: {end_time - start_time:.4f} seconds")
    print("Refined script executed successfully.")

if __name__ == "__main__":
    main()
