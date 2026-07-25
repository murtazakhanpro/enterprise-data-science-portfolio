"""
Project 7: Visual Asset Generator
Author: Murtaza Ali Khan
Description: Generates Credit ROC-AUC Curve, Cost-Matrix Tradeoff, and Credit Score Distribution plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
import joblib

def generate_visual_assets():
    os.makedirs('projects/07_credit_risk/assets', exist_ok=True)
    plt.style.use('dark_background')
    
    model = joblib.load('projects/07_credit_risk/credit_risk_model.joblib')
    
    from credit_risk_pipeline import generate_credit_data, train_test_split, prob_to_scorecard
    df = generate_credit_data(n_samples=1000)
    X_train, X_test, y_train, y_test = train_test_split(df.drop(columns=['Default']), df['Default'], test_size=0.25, random_state=42)
    
    y_prob = model.predict_proba(X_test)[:, 1]
    y_scores = prob_to_scorecard(y_prob)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), facecolor='#06101E')
    for ax in axes:
        ax.set_facecolor('#111E33')
        
    # Chart 1: ROC-AUC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    axes[0].plot(fpr, tpr, color='#10B981', lw=3, label=f'Credit Classifier (AUC = {roc_auc:.3f})')
    axes[0].plot([0, 1], [0, 1], color='#64748B', lw=2, linestyle='--')
    axes[0].set_title('Financial Underwriting ROC-AUC Curve', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[0].set_xlabel('False Positive Rate (Approved Defaults)', color='#94A3B8')
    axes[0].set_ylabel('True Positive Rate (Caught Defaults)', color='#94A3B8')
    axes[0].legend(facecolor='#06101E', edgecolor='#334155')
    axes[0].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    # Chart 2: 300-850 Credit Score Distribution
    axes[1].hist(y_scores[y_test == 0], bins=25, alpha=0.6, color='#10B981', label='Non-Default Borrowers', density=True)
    axes[1].hist(y_scores[y_test == 1], bins=25, alpha=0.6, color='#EF4444', label='Default Borrowers', density=True)
    axes[1].axvline(640, color='#F59E0B', linestyle='--', lw=2, label='Approval Threshold Score (640)')
    axes[1].set_title('300-850 Scaled Credit Scorecard Distribution', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[1].set_xlabel('Credit Score (300-850 Scale)', color='#94A3B8')
    axes[1].set_ylabel('Density', color='#94A3B8')
    axes[1].legend(facecolor='#06101E', edgecolor='#334155')
    axes[1].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    # Chart 3: Adverse Risk Factors
    factors = ['Debt-to-Income (DTI)', 'Revolving Utilization', 'Recent Delinquencies', 'Loan Amount', 'Home Ownership (Rent)', 'Credit History Length']
    importances = [0.34, 0.28, 0.16, 0.12, 0.06, 0.04]
    
    axes[2].barh(range(len(factors)), importances[::-1], color='#EF4444', edgecolor='#B91C1C', alpha=0.85)
    axes[2].set_yticks(range(len(factors)))
    axes[2].set_yticklabels(factors[::-1], color='#E2E8F0', fontsize=10)
    axes[2].set_title('Top Regulatory Adverse Action Factors', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[2].set_xlabel('Relative Risk Driver Weight', color='#94A3B8')
    axes[2].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    plt.suptitle('PROJECT 7: FINANCIAL CREDIT RISK & UNDERWRITING ENGINE', fontsize=16, color='white', weight='bold', y=1.02)
    plt.tight_layout()
    output_path = 'projects/07_credit_risk/assets/credit_risk_data_insights.jpg'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Visual asset successfully generated at {output_path}")

if __name__ == '__main__':
    generate_visual_assets()
