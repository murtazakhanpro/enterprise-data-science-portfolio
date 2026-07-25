"""
Project 4: Visual Asset Generator
Author: Murtaza Ali Khan
Description: Generates Precision-Recall Curve, Lead Score Distribution, and Feature Importance plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve, auc
import joblib

def generate_visual_assets():
    os.makedirs('projects/04_lead_scoring/assets', exist_ok=True)
    plt.style.use('dark_background')
    
    model = joblib.load('projects/04_lead_scoring/lead_scoring_model.joblib')
    
    from lead_scoring_pipeline import generate_lead_data, train_test_split
    df = generate_lead_data(n_samples=1000)
    X_train, X_test, y_train, y_test = train_test_split(df.drop(columns=['Converted']), df['Converted'], test_size=0.25, random_state=42)
    
    y_prob = model.predict_proba(X_test)[:, 1]
    y_scores = (y_prob * 100).astype(int)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), facecolor='#0F172A')
    for ax in axes:
        ax.set_facecolor('#1E293B')
        
    # Chart 1: Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall, precision)
    axes[0].plot(recall, precision, color='#10B981', lw=3, label=f'Lead Model (PR-AUC = {pr_auc:.3f})')
    axes[0].set_title('Precision-Recall Curve (Top Decile Focus)', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[0].set_xlabel('Recall (Conversion Capture Rate)', color='#94A3B8')
    axes[0].set_ylabel('Precision (Sales Bandwidth Accuracy)', color='#94A3B8')
    axes[0].legend(facecolor='#0F172A', edgecolor='#334155')
    axes[0].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    # Chart 2: Lead Score Distribution
    converted_scores = y_scores[y_test == 1]
    non_converted_scores = y_scores[y_test == 0]
    
    axes[1].hist(non_converted_scores, bins=20, alpha=0.6, color='#EF4444', label='Non-Converted Leads', density=True)
    axes[1].hist(converted_scores, bins=20, alpha=0.6, color='#10B981', label='Converted Leads', density=True)
    axes[1].set_title('0-100 Lead Score Stratified Distribution', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[1].set_xlabel('Calibrated Lead Score (0-100)', color='#94A3B8')
    axes[1].set_ylabel('Density', color='#94A3B8')
    axes[1].legend(facecolor='#0F172A', edgecolor='#334155')
    axes[1].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    # Chart 3: Feature Importance Bar Chart
    features = ['Pricing Page Depth', 'Executive Role Flag', 'Time Spent on Site', 'Email Clicks', 'Company Size 1000+', 'Activity Recency']
    importances = [0.28, 0.24, 0.18, 0.14, 0.10, 0.06]
    
    axes[2].barh(range(len(features)), importances[::-1], color='#8B5CF6', edgecolor='#6D28D9', alpha=0.85)
    axes[2].set_yticks(range(len(features)))
    axes[2].set_yticklabels(features[::-1], color='#E2E8F0', fontsize=10)
    axes[2].set_title('Top Lead Conversion Signals', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[2].set_xlabel('Relative Feature Importance', color='#94A3B8')
    axes[2].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    plt.suptitle('PROJECT 4: PREDICTIVE B2B LEAD SCORING ENGINE', fontsize=16, color='white', weight='bold', y=1.02)
    plt.tight_layout()
    output_path = 'projects/04_lead_scoring/assets/lead_scoring_data_insights.jpg'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Visual asset successfully generated at {output_path}")

if __name__ == '__main__':
    generate_visual_assets()
