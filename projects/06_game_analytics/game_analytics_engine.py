"""
Project 6: Gamified Cognitive Assessment Analytics Engine
Author: Murtaza Ali Khan
Description: Unsupervised ML pipeline incorporating StandardScaler, PCA, KMeans player profiling,
             and Silhouette Score evaluation for game telemetry analytics.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
import joblib

def generate_gameplay_telemetry(n_sessions=4000):
    np.random.seed(42)
    avg_response_time = np.random.uniform(0.8, 4.5, size=n_sessions) # seconds
    vowel_ratio = np.random.beta(a=3, b=3, size=n_sessions)
    mistake_count = np.random.poisson(lam=2, size=n_sessions)
    word_complexity = np.random.uniform(1.0, 10.0, size=n_sessions)
    error_recovery_speed = np.random.uniform(0.5, 3.0, size=n_sessions)
    session_completion_time = avg_response_time * (6 + mistake_count)
    
    df = pd.DataFrame({
        'Avg_Response_Time_Sec': avg_response_time,
        'Vowel_Guess_Ratio': vowel_ratio,
        'Mistake_Count': mistake_count,
        'Word_Complexity_Score': word_complexity,
        'Error_Recovery_Speed': error_recovery_speed,
        'Session_Completion_Time': session_completion_time
    })
    return df

def build_game_analytics_pipeline(df):
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df)
    
    pca = PCA(n_components=2, random_state=42)
    pca_features = pca.fit_transform(scaled_features)
    
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled_features)
    
    sil_score = silhouette_score(scaled_features, clusters)
    print("=== GAMIFIED COGNITIVE ANALYTICS EVALUATION ===")
    print(f"Silhouette Score (K=4): {sil_score:.4f}")
    print(f"PCA Variance Explained (2 Components): {np.sum(pca.explained_variance_ratio_)*100:.2f}%")
    
    df['Cluster'] = clusters
    cluster_means = df.groupby('Cluster').mean()
    print("\nPlayer Cluster Characteristics:\n", cluster_means)
    
    artifacts = {
        'scaler': scaler,
        'pca': pca,
        'kmeans': kmeans,
        'cluster_means': cluster_means
    }
    
    joblib.dump(artifacts, 'projects/06_game_analytics/game_analytics_model.joblib')
    print("Game analytics artifacts saved to projects/06_game_analytics/game_analytics_model.joblib")
    return artifacts

if __name__ == '__main__':
    df = generate_gameplay_telemetry()
    build_game_analytics_pipeline(df)
