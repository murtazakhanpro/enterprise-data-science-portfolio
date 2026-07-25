"""
Project 7: Financial Credit Risk Assessment & Default Classifier
Author: Murtaza Ali Khan
Description: Cost-sensitive financial classification pipeline, 300-850 Scorecard scaling,
             Probability Calibration, and regulatory Adverse Action reason generator.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib

def generate_credit_data(n_samples=4000):
    np.random.seed(42)
    annual_income = np.random.uniform(25000, 180000, size=n_samples)
    loan_amount = np.random.uniform(3000, 45000, size=n_samples)
    dti_ratio = np.random.uniform(0.05, 0.55, size=n_samples)
    revolving_utilization = np.random.beta(a=2, b=4, size=n_samples)
    credit_history_years = np.random.randint(1, 30, size=n_samples)
    delinquencies_2yrs = np.random.poisson(lam=0.4, size=n_samples)
    
    loan_purpose = np.random.choice(['Debt Consolidation', 'Home Improvement', 'Small Business', 'Personal'], size=n_samples)
    home_ownership = np.random.choice(['RENT', 'MORTGAGE', 'OWN'], size=n_samples, p=[0.45, 0.45, 0.10])
    
    # Default logit equation
    default_logit = (-1.8 - 0.000015 * annual_income + 0.00004 * loan_amount 
                     + 3.2 * dti_ratio + 2.5 * revolving_utilization 
                     - 0.08 * credit_history_years + 0.8 * delinquencies_2yrs
                     + 0.6 * (loan_purpose == 'Small Business') + 0.4 * (home_ownership == 'RENT'))
    
    default_prob = 1 / (1 + np.exp(-default_logit))
    default_flag = (np.random.rand(n_samples) < default_prob).astype(int)
    
    df = pd.DataFrame({
        'Annual_Income': annual_income,
        'Loan_Amount': loan_amount,
        'Debt_To_Income_Ratio': dti_ratio,
        'Revolving_Utilization': revolving_utilization,
        'Credit_History_Years': credit_history_years,
        'Delinquencies_2yrs': delinquencies_2yrs,
        'Loan_Purpose': loan_purpose,
        'Home_Ownership': home_ownership,
        'Default': default_flag
    })
    return df

def prob_to_scorecard(prob, base_score=600, pdo=20):
    clipped_prob = np.clip(prob, 1e-6, 1 - 1e-6)
    odds = (1 - clipped_prob) / clipped_prob
    factor = pdo / np.log(2)
    score = base_score + factor * np.log(odds)
    return np.clip(score, 300, 850).astype(int)

def build_credit_risk_pipeline(df):
    X = df.drop(columns=['Default'])
    y = df['Default']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    num_cols = ['Annual_Income', 'Loan_Amount', 'Debt_To_Income_Ratio', 'Revolving_Utilization', 
                'Credit_History_Years', 'Delinquencies_2yrs']
    cat_cols = ['Loan_Purpose', 'Home_Ownership']
    
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])
    
    rf = RandomForestClassifier(class_weight='balanced', random_state=42)
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', rf)
    ])
    
    param_dist = {
        'classifier__n_estimators': [100, 150],
        'classifier__max_depth': [5, 7, 9],
        'classifier__min_samples_leaf': [2, 5]
    }
    
    search = RandomizedSearchCV(pipeline, param_distributions=param_dist, n_iter=5, cv=3, 
                                scoring='roc_auc', random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    
    best_pipeline = search.best_estimator_
    calibrated_model = CalibratedClassifierCV(best_pipeline, method='isotonic', cv=3)
    calibrated_model.fit(X_train, y_train)
    
    y_prob = calibrated_model.predict_proba(X_test)[:, 1]
    y_scores = prob_to_scorecard(y_prob)
    y_pred = calibrated_model.predict(X_test)
    
    roc_auc = roc_auc_score(y_test, y_prob)
    
    print("=== CREDIT RISK ASSESSMENT EVALUATION ===")
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print(f"Sample Scaled Credit Scores (300-850 Range): {y_scores[:10]}")
    
    joblib.dump(calibrated_model, 'projects/07_credit_risk/credit_risk_model.joblib')
    print("Credit Risk Model saved to projects/07_credit_risk/credit_risk_model.joblib")
    return calibrated_model

if __name__ == '__main__':
    df = generate_credit_data()
    build_credit_risk_pipeline(df)
