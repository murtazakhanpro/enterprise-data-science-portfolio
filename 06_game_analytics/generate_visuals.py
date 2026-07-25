"""
Project 6: Visual Asset Generator
Author: Murtaza Ali Khan
Description: Generates 2D PCA Cluster Scatter plot, Silhouette score curve, and cognitive profile heatmap.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

def generate_visual_assets():
    os.makedirs('projects/06_game_analytics/assets', exist_ok=True)
    plt.style.use('dark_background')
    
    artifacts = joblib.load('projects/06_game_analytics/game_analytics_model.joblib')
    scaler = artifacts['scaler']
    pca = artifacts['pca']
    kmeans = artifacts['kmeans']
    
    from game_analytics_engine import generate_gameplay_telemetry
    df = generate_gameplay_telemetry(n_sessions=1000)
    scaled_data = scaler.transform(df)
    pca_data = pca.transform(scaled_data)
    clusters = kmeans.predict(scaled_data)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), facecolor='#0D0814')
    for ax in axes:
        ax.set_facecolor('#1A1028')
        
    # Chart 1: PCA 2D Cluster Scatter Plot
    palette = ['#10B981', '#38BDF8', '#F59E0B', '#EF4444']
    cluster_labels = ['Novice Solvers', 'Analytical Solvers', 'Rapid Guessers', 'Master Strategists']
    for i in range(4):
        mask = clusters == i
        axes[0].scatter(pca_data[mask, 0], pca_data[mask, 1], color=palette[i], label=cluster_labels[i], alpha=0.7, s=30)
        
    axes[0].set_title('PCA 2D Cognitive Cluster Projection', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[0].set_xlabel('Principal Component 1', color='#94A3B8')
    axes[0].set_ylabel('Principal Component 2', color='#94A3B8')
    axes[0].legend(facecolor='#0D0814', edgecolor='#334155')
    axes[0].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    # Chart 2: Silhouette Score Curve
    k_range = range(2, 8)
    sil_scores = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=5)
        preds = km.fit_predict(scaled_data)
        sil_scores.append(silhouette_score(scaled_data, preds))
        
    axes[1].plot(k_range, sil_scores, color='#A855F7', lw=3, marker='o', markersize=8)
    axes[1].axvline(4, color='#F59E0B', linestyle='--', label='Optimal K = 4')
    axes[1].set_title('Silhouette Score vs Cluster Count (K)', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[1].set_xlabel('Number of Clusters (K)', color='#94A3B8')
    axes[1].set_ylabel('Silhouette Score', color='#94A3B8')
    axes[1].legend(facecolor='#0D0814', edgecolor='#334155')
    axes[1].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    # Chart 3: Cluster Feature Heatmap
    df_clustered = df.copy()
    df_clustered['Cluster'] = [cluster_labels[c] for c in clusters]
    normalized_means = (df_clustered.groupby('Cluster').mean() - df.mean()) / df.std()
    
    sns.heatmap(normalized_means, annot=True, fmt='.2f', cmap='Purples', ax=axes[2], cbar=False,
                annot_kws={"size": 11, "weight": "bold"})
    axes[2].set_title('Cognitive Behavioral Feature Heatmap', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[2].set_xlabel('Telemetry Features', color='#94A3B8')
    axes[2].set_ylabel('Player Archetype', color='#94A3B8')
    
    plt.suptitle('PROJECT 6: GAMIFIED COGNITIVE ANALYTICS & PLAYER PROFILING', fontsize=16, color='white', weight='bold', y=1.02)
    plt.tight_layout()
    output_path = 'projects/06_game_analytics/assets/game_analytics_data_insights.jpg'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Visual asset successfully generated at {output_path}")

if __name__ == '__main__':
    generate_visual_assets()
