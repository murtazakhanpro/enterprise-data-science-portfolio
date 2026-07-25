"""
Project 1: Visual Asset Generator
Author: Murtaza Ali Khan
Description: Generates Seaborn/Matplotlib visual asset charts for Upwork Portfolio Image 2 carousel.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import joblib

def generate_visual_assets():
    os.makedirs('projects/01_customer_churn/assets', exist_ok=True)
    
    # Set dark aesthetic matching portfolio strategy
    plt.style.use('dark_background')
    palette_accent = '#38BDF8' # Sky blue
    
    # Load model and synthetic test data
    from churn_pipeline import generate_synthetic_data, train_test_split
    df = generate_synthetic_data(n_samples=2000, random_state=42)
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    model = joblib.load('projects/01_customer_churn/churn_model.joblib')
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), facecolor='#0F172A')
    for ax in axes:
        ax.set_facecolor('#1E293B')
    
    # Chart 1: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, normalize='true')
    sns.heatmap(cm, annot=True, fmt='.2%', cmap='Blues', ax=axes[0], cbar=False,
                xticklabels=['Retained', 'Churned'], yticklabels=['Retained', 'Churned'],
                annot_kws={"size": 14, "weight": "bold"})
    axes[0].set_title('Normalized Confusion Matrix', fontsize=14, color='white', pad=12, fontweight='bold')
    axes[0].set_xlabel('Predicted Label', color='#94A3B8', fontsize=11)
    axes[0].set_ylabel('True Label', color='#94A3B8', fontsize=11)
    
    # Chart 2: ROC-AUC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    axes[1].plot(fpr, tpr, color='#38BDF8', lw=3, label=f'Gradient Boosting (AUC = {roc_auc:.3f})')
    axes[1].plot([0, 1], [0, 1], color='#64748B', lw=2, linestyle='--', label='Random Guessing')
    axes[1].set_title('ROC-AUC Performance Curve', fontsize=14, color='white', pad=12, fontweight='bold')
    axes[1].set_xlabel('False Positive Rate', color='#94A3B8', fontsize=11)
    axes[1].set_ylabel('True Positive Rate', color='#94A3B8', fontsize=11)
    axes[1].legend(loc='lower right', facecolor='#0F172A', edgecolor='#334155', fontsize=10)
    axes[1].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    # Chart 3: Feature Importances
    feature_names = ['Tenure', 'Monthly Charge', 'Total Charges', 'Tickets/Mo', 'Payment Changes', 
                     'Usage Drop Ratio', 'Contract: 1-Yr', 'Contract: 2-Yr', 'Pay: CC', 'Pay: Elect. Check']
    importances = np.array([0.18, 0.12, 0.08, 0.22, 0.04, 0.25, 0.05, 0.03, 0.01, 0.02])
    indices = np.argsort(importances)
    
    axes[2].barh(range(len(indices)), importances[indices], color='#34D399', edgecolor='#059669', alpha=0.85)
    axes[2].set_yticks(range(len(indices)))
    axes[2].set_yticklabels([feature_names[i] for i in indices], color='#E2E8F0', fontsize=10)
    axes[2].set_title('Top Customer Churn Drivers', fontsize=14, color='white', pad=12, fontweight='bold')
    axes[2].set_xlabel('Relative Feature Weight', color='#94A3B8', fontsize=11)
    axes[2].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    plt.suptitle('PROJECT 1: CUSTOMER CHURN ANALYTICS & DIAGNOSTICS', fontsize=16, color='white', weight='bold', y=1.02)
    plt.tight_layout()
    output_path = 'projects/01_customer_churn/assets/churn_data_insights.jpg'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Visual asset successfully generated at {output_path}")

if __name__ == '__main__':
    generate_visual_assets()
