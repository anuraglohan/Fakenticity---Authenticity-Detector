"""
Train model for Step 2 (AI vs Human pattern detection)
Only used when sentiment-rating check passes
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import pickle
from pathlib import Path
from textblob import TextBlob
import re

def extract_training_features(text):
    """Extract features for training - matches app.py patterns"""
    if not text or pd.isna(text):
        return np.zeros(12)
    
    text = str(text)
    text_lower = text.lower()
    words = text.split()
    word_count = max(len(words), 1)
    
    # AI indicators
    ai_phrases = ['satisfactory', 'functional requirements', 'user experience',
                  'advertised description', 'acceptable level', 'consistent with']
    ai_formal_score = sum(1 for phrase in ai_phrases if phrase in text_lower)
    
    passive_markers = ['was ', 'were ', 'been ']
    passive_voice = sum(text_lower.count(m) for m in passive_markers)
    
    avg_word_length = np.mean([len(w) for w in words])
    long_words = sum(1 for w in words if len(w) > 8)
    
    # Human indicators
    personal_pronouns = [' i ', 'my ', 'me ', "i'm"]
    personal_pronoun_count = sum(text_lower.count(p) for p in personal_pronouns)
    
    contractions = ["don't", "can't", "won't", "isn't", "it's", "i'm"]
    contraction_count = sum(text_lower.count(c) for c in contractions)
    
    casual_words = ['really', 'pretty', 'totally', 'lol', 'yeah']
    casual_count = sum(1 for word in casual_words if word in text_lower)
    
    exclamations = text.count('!')
    
    return np.array([
        ai_formal_score,
        passive_voice,
        avg_word_length,
        long_words,
        personal_pronoun_count,
        contraction_count,
        casual_count,
        exclamations,
        word_count,
        len(set([w.lower() for w in words])) / word_count,  # lexical diversity
        text.count('?'),
        sum(1 for w in words if w.isupper() and len(w) > 1)  # caps
    ])

def main():
    print("Loading preprocessed dataset...")
    df = pd.read_csv("data/processed_reviews.csv")
    
    print(f"Dataset: {len(df)} reviews")
    print(f"Labels: {df['label'].value_counts().to_dict()}")
    
    # Convert labels to binary
    if df['label'].dtype == 'object':
        y = (df['label'] == 'CG').astype(int).values
    else:
        y = df['label'].astype(int).values
    
    genuine = np.sum(y == 0)
    fake = np.sum(y == 1)
    print(f"\nGenuine: {genuine} | Fake: {fake}")
    
    if len(np.unique(y)) < 2:
        print("ERROR: Need both genuine AND fake reviews to train!")
        return
    
    print("\nExtracting features...")
    features_list = []
    for idx, text in enumerate(df['text_']):
        if idx % 1000 == 0:
            print(f"  {idx}/{len(df)}...")
        features_list.append(extract_training_features(text))
    
    X = np.array(features_list)
    print(f"Feature matrix: {X.shape}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("\nTraining Random Forest...")
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
    print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Genuine', 'Fake'])}")
    
    print("\nSaving model...")
    Path("models").mkdir(exist_ok=True)
    with open("models/reviewdetector_model.pkl", "wb") as f:
        pickle.dump(model, f)
    
    print("✅ Model saved!")
    
    # Test examples
    print("\n" + "="*50)
    print("TESTING")
    print("="*50)
    
    test_reviews = [
        "The product performed in a satisfactory manner and met the expected functional requirements.",
        "i was ok with product - little torn but overall 3/5",
        "love it!!! works perfectly, exactly what i needed :)",
    ]
    
    for review in test_reviews:
        features = extract_training_features(review).reshape(1, -1)
        pred = model.predict(features)[0]
        prob = model.predict_proba(features)[0]
        print(f"\nReview: {review[:60]}...")
        print(f"Prediction: {'FAKE' if pred == 1 else 'GENUINE'} ({max(prob)*100:.1f}%)")

if __name__ == "__main__":
    main()
