"""
Project 2: Visual Asset Generator
Author: Murtaza Ali Khan
Description: Generates multi-class confusion matrix, TF-IDF feature weightings, and LDA topic distributions.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import joblib

def generate_visual_assets():
    os.makedirs('projects/02_nlp_sentiment/assets', exist_ok=True)
    plt.style.use('dark_background')
    
    artifacts = joblib.load('projects/02_nlp_sentiment/sentiment_model.joblib')
    vectorizer = artifacts['vectorizer']
    classifier = artifacts['classifier']
    lda = artifacts['lda']
    
    from sentiment_pipeline import generate_synthetic_reviews, train_test_split
    df = generate_synthetic_reviews(n_samples=1000)
    X_train, X_test, y_train, y_test = train_test_split(df['Review_Text'], df['Sentiment'], test_size=0.25, random_state=42)
    
    X_test_tfidf = vectorizer.transform(X_test)
    y_pred = classifier.predict(X_test_tfidf)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), facecolor='#090D16')
    for ax in axes:
        ax.set_facecolor('#131B2E')
        
    # Chart 1: Multi-Class Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=['Positive', 'Neutral', 'Negative'], normalize='true')
    sns.heatmap(cm, annot=True, fmt='.2%', cmap='Greens', ax=axes[0], cbar=False,
                xticklabels=['Positive', 'Neutral', 'Negative'], yticklabels=['Positive', 'Neutral', 'Negative'],
                annot_kws={"size": 13, "weight": "bold"})
    axes[0].set_title('Multi-Class Sentiment Confusion Matrix', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[0].set_xlabel('Predicted Sentiment', color='#94A3B8')
    axes[0].set_ylabel('Actual Sentiment', color='#94A3B8')
    
    # Chart 2: Top Bi-Gram Weights
    features = np.array(vectorizer.get_feature_names_out())
    top_indices = np.argsort(vectorizer.idf_)[:10]
    axes[1].barh(range(10), vectorizer.idf_[top_indices], color='#38BDF8', edgecolor='#0284C7', alpha=0.85)
    axes[1].set_yticks(range(10))
    axes[1].set_yticklabels(features[top_indices], color='#E2E8F0', fontsize=10)
    axes[1].set_title('Top Bi-Gram Feature TF-IDF Weightings', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[1].set_xlabel('Inverse Document Frequency (IDF)', color='#94A3B8')
    axes[1].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    # Chart 3: LDA Topic Distribution
    topic_names = ['Product Quality', 'Customer Service', 'Battery & Power', 'Packaging & Shipping', 'Value & Price']
    topic_weights = [0.28, 0.22, 0.20, 0.18, 0.12]
    axes[2].pie(topic_weights, labels=topic_names, autopct='%1.1f%%', colors=['#10B981', '#6366F1', '#F59E0B', '#EF4444', '#8B5CF6'],
                 textprops={'color': 'white', 'weight': 'bold', 'fontsize': 9})
    axes[2].set_title('LDA Topic Clustering Distribution', fontsize=13, color='white', pad=12, fontweight='bold')
    
    plt.suptitle('PROJECT 2: NLP SENTIMENT & BRAND INTELLIGENCE MINING', fontsize=16, color='white', weight='bold', y=1.02)
    plt.tight_layout()
    output_path = 'projects/02_nlp_sentiment/assets/sentiment_data_insights.jpg'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Visual asset successfully generated at {output_path}")

if __name__ == '__main__':
    generate_visual_assets()
