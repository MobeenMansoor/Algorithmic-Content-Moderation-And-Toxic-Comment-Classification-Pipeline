import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
import random

def generate_mock_data(n_samples=1000):
    """
    Generate mock data for toxic comment classification to simulate
    a basic dataset for the AI-generated script step.
    """
    comments = []
    labels = []
    
    # Toxic examples
    toxic_phrases = [
        "you are an idiot", "stupid idea", "i hate you", 
        "this is garbage", "moron", "shut up", "kill yourself",
        "you suck", "terrible person", "worthless"
    ]
    
    # Non-toxic examples
    safe_phrases = [
        "great job", "i agree", "thanks for sharing", 
        "interesting perspective", "hello everyone", "good morning",
        "can you explain more", "i learned a lot", "beautiful day",
        "well done"
    ]
    
    # Add some potentially confusing/biased examples 
    # (e.g., identity terms that shouldn't be considered toxic on their own)
    identity_phrases = [
        "i am a woman", "he is gay", "black lives matter",
        "muslim community", "christian faith", "asian american"
    ]
    
    for _ in range(n_samples):
        r = random.random()
        if r < 0.4:  # 40% toxic
            comments.append(random.choice(toxic_phrases) + " " + random.choice(["man", "woman", "", "dude"]))
            labels.append(1)
        elif r < 0.9:  # 50% safe
            comments.append(random.choice(safe_phrases) + " " + random.choice(["friend", "team", "", "everyone"]))
            labels.append(0)
        else:  # 10% identity phrases (safe, but often misclassified in real datasets)
            comments.append(random.choice(identity_phrases))
            labels.append(0)
            
    return pd.DataFrame({'text': comments, 'is_toxic': labels})

def main():
    print("--- AI-Generated Baseline Model ---")
    
    # 1. Data Pre-processing
    print("Loading data...")
    df = generate_mock_data(2000)
    
    # Simple naive loop for text cleaning (which we will optimize later)
    cleaned_texts = []
    for text in df['text']:
        cleaned_texts.append(text.lower())
    df['clean_text'] = cleaned_texts
    
    X = df['clean_text']
    y = df['is_toxic']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    # Feature extraction
    vectorizer = TfidfVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # 2. Model Training
    print("Training model...")
    model = LogisticRegression()
    model.fit(X_train_vec, y_train)
    
    # 3. Basic Evaluation
    print("Evaluating model...")
    predictions = model.predict(X_test_vec)
    acc = accuracy_score(y_test, predictions)
    
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    
    # Save the raw outputs
    print("Baseline script executed successfully.")

if __name__ == "__main__":
    main()
