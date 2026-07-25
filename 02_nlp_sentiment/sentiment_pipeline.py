"""
Project 2: Enterprise NLP Sentiment & Topic Intelligence System
Author: Murtaza Ali Khan
Description: Scikit-Learn TF-IDF N-gram vectorizer pipeline with Calibrated LinearSVC classifier
             and Latent Dirichlet Allocation (LDA) for unsupervised topic mining.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score
import joblib

def generate_synthetic_reviews(n_samples=3000):
    np.random.seed(42)
    pos_templates = [
        "Outstanding product quality, highly recommend!",
        "Fast shipping and excelente customer support response.",
        "Works smoothly, incredible battery life and durable design.",
        "Very satisfied with this purchase, worth every single dollar.",
        "Top tier performance, sleek modern look and easy setup."
    ]
    neu_templates = [
        "Average product, met basic expectations but nothing special.",
        "Delivery took four days, packaging was decent.",
        "Acceptable quality for the price point.",
        "Standard functionality, works as described in manual.",
        "Neutral impression, works fine so far."
    ]
    neg_templates = [
        "Terrible experience, battery died after two days!",
        "Defective packaging, arrived damaged and broken.",
        "Horrible customer service, refund request ignored.",
        "Overpriced waste of money, stopped working immediately.",
        "Poor build quality, cheap plastic and slow response."
    ]
    
    reviews = []
    labels = []
    for _ in range(n_samples):
        sentiment = np.random.choice(['Positive', 'Neutral', 'Negative'], p=[0.45, 0.25, 0.30])
        if sentiment == 'Positive':
            text = np.random.choice(pos_templates) + " " + np.random.choice(pos_templates)
        elif sentiment == 'Neutral':
            text = np.random.choice(neu_templates)
        else:
            text = np.random.choice(neg_templates) + " " + np.random.choice(neg_templates)
        reviews.append(text)
        labels.append(sentiment)
        
    return pd.DataFrame({'Review_Text': reviews, 'Sentiment': labels})

def build_nlp_pipeline(df):
    X_train, X_test, y_train, y_test = train_test_split(df['Review_Text'], df['Sentiment'], 
                                                        test_size=0.2, random_state=42, stratify=df['Sentiment'])
    
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    svc = LinearSVC(C=1.0, random_state=42)
    calibrated_svc = CalibratedClassifierCV(svc, method='sigmoid', cv=3)
    calibrated_svc.fit(X_train_tfidf, y_train)
    
    y_pred = calibrated_svc.predict(X_test_tfidf)
    f1 = f1_score(y_test, y_pred, average='macro')
    
    print("=== NLP SENTIMENT MODEL EVALUATION ===")
    print(f"Macro F1-Score: {f1:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    # LDA Topic Modeling
    lda = LatentDirichletAllocation(n_components=5, random_state=42)
    lda.fit(X_train_tfidf)
    
    artifacts = {
        'vectorizer': vectorizer,
        'classifier': calibrated_svc,
        'lda': lda
    }
    
    joblib.dump(artifacts, 'projects/02_nlp_sentiment/sentiment_model.joblib')
    print("NLP artifacts successfully saved to projects/02_nlp_sentiment/sentiment_model.joblib")
    return artifacts

if __name__ == '__main__':
    df = generate_synthetic_reviews()
    build_nlp_pipeline(df)
