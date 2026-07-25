"""
Project 4: Predictive B2B Lead Scoring ML Engine
Author: Murtaza Ali Khan
Description: Supervised ML pipeline using Target Encoding, Random Forest Classifier,
             Hyperparameter Tuning, Probability Calibration (0-100 score scaling),
             and SHAP/Tree feature driver attribution.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import RobustScaler, TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, precision_recall_curve, auc
import joblib

def generate_lead_data(n_samples=4000):
    np.random.seed(42)
    company_size = np.random.choice(['1-10', '11-50', '51-200', '201-1000', '1000+'], size=n_samples, p=[0.3, 0.3, 0.2, 0.1, 0.1])
    industry = np.random.choice(['SaaS/Tech', 'Healthcare', 'Finance', 'Retail', 'Education'], size=n_samples)
    job_title = np.random.choice(['VP/Director', 'Manager', 'Individual Contributor', 'C-Level'], size=n_samples, p=[0.25, 0.35, 0.30, 0.10])
    
    pricing_page_visits = np.random.poisson(lam=1.5, size=n_samples)
    time_spent_seconds = np.random.exponential(scale=180, size=n_samples)
    email_clicks = np.random.randint(0, 8, size=n_samples)
    days_since_last_activity = np.random.randint(1, 45, size=n_samples)
    
    # Conversion probability signal
    score_logit = (-2.5 + 0.8 * (job_title == 'C-Level') + 0.6 * (job_title == 'VP/Director')
                   + 0.5 * pricing_page_visits + 0.003 * time_spent_seconds 
                   + 0.3 * email_clicks - 0.05 * days_since_last_activity
                   + 0.4 * (company_size == '201-1000') + 0.6 * (company_size == '1000+'))
    
    conversion_prob = 1 / (1 + np.exp(-score_logit))
    converted = (np.random.rand(n_samples) < conversion_prob).astype(int)
    
    df = pd.DataFrame({
        'Company_Size': company_size,
        'Industry': industry,
        'Job_Title': job_title,
        'Pricing_Page_Visits': pricing_page_visits,
        'Time_Spent_Sec': time_spent_seconds,
        'Email_Clicks': email_clicks,
        'Days_Since_Last_Activity': days_since_last_activity,
        'Converted': converted
    })
    return df

def build_lead_scoring_pipeline(df):
    X = df.drop(columns=['Converted'])
    y = df['Converted']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    num_cols = ['Pricing_Page_Visits', 'Time_Spent_Sec', 'Email_Clicks', 'Days_Since_Last_Activity']
    cat_cols = ['Company_Size', 'Industry', 'Job_Title']
    
    preprocessor = ColumnTransformer(transformers=[
        ('num', RobustScaler(), num_cols),
        ('cat', TargetEncoder(smooth="auto", cv=5), cat_cols)
    ])
    
    rf = RandomForestClassifier(random_state=42)
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', rf)
    ])
    
    param_dist = {
        'classifier__n_estimators': [100, 150],
        'classifier__max_depth': [4, 6, 8],
        'classifier__min_samples_split': [2, 5]
    }
    
    search = RandomizedSearchCV(pipeline, param_distributions=param_dist, n_iter=5, cv=3, 
                                scoring='precision', random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    
    best_pipeline = search.best_estimator_
    calibrated_model = CalibratedClassifierCV(best_pipeline, method='sigmoid', cv=3)
    calibrated_model.fit(X_train, y_train)
    
    y_prob = calibrated_model.predict_proba(X_test)[:, 1]
    y_scores = (y_prob * 100).astype(int) # 0-100 Lead Score
    y_pred = (y_scores >= 50).astype(int)
    
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall, precision)
    
    print("=== PREDICTIVE B2B LEAD SCORING EVALUATION ===")
    print(f"Precision-Recall AUC: {pr_auc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    joblib.dump(calibrated_model, 'projects/04_lead_scoring/lead_scoring_model.joblib')
    print("Lead Scoring Model successfully saved to projects/04_lead_scoring/lead_scoring_model.joblib")
    return calibrated_model

if __name__ == '__main__':
    df = generate_lead_data()
    build_lead_scoring_pipeline(df)
