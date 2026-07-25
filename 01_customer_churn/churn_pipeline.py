"""
Project 1: Enterprise Customer Churn Prediction Engine
Author: Murtaza Ali Khan
Description: Complete production-grade Scikit-Learn pipeline featuring ColumnTransformer,
             RobustScaler, OneHotEncoder, GradientBoosting, Hyperparameter Tuning,
             and CalibratedClassifierCV for calibrated risk scoring.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib

def generate_synthetic_data(n_samples=5000, random_state=42):
    np.random.seed(random_state)
    tenure = np.random.randint(1, 72, size=n_samples)
    monthly_charges = np.random.uniform(20.0, 120.0, size=n_samples)
    total_charges = tenure * monthly_charges + np.random.normal(0, 50, size=n_samples)
    support_tickets = np.random.poisson(lam=2, size=n_samples)
    payment_method_changes = np.random.randint(0, 4, size=n_samples)
    usage_drop_ratio = np.random.beta(a=2, b=5, size=n_samples)
    
    contract_types = np.random.choice(['Month-to-Month', 'One-Year', 'Two-Year'], size=n_samples, p=[0.55, 0.25, 0.20])
    payment_methods = np.random.choice(['Credit Card', 'Bank Transfer', 'Electronic Check'], size=n_samples, p=[0.4, 0.3, 0.3])
    
    # Logic for churn signal
    churn_prob = 1 / (1 + np.exp(-(-2.0 - 0.04 * tenure + 0.02 * monthly_charges + 0.5 * support_tickets 
                                  + 1.8 * (contract_types == 'Month-to-Month') + 1.2 * usage_drop_ratio)))
    churn_flag = (np.random.rand(n_samples) < churn_prob).astype(int)
    
    df = pd.DataFrame({
        'Tenure_Months': tenure,
        'Monthly_Charges': monthly_charges,
        'Total_Charges': total_charges,
        'Support_Tickets_Per_Month': support_tickets,
        'Payment_Method_Change_Count': payment_method_changes,
        'Usage_Drop_Ratio_30d': usage_drop_ratio,
        'Contract_Type': contract_types,
        'Payment_Method': payment_methods,
        'Churn': churn_flag
    })
    return df

def build_and_train_pipeline(df):
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    num_cols = ['Tenure_Months', 'Monthly_Charges', 'Total_Charges', 'Support_Tickets_Per_Month', 
                'Payment_Method_Change_Count', 'Usage_Drop_Ratio_30d']
    cat_cols = ['Contract_Type', 'Payment_Method']
    
    preprocessor = ColumnTransformer(transformers=[
        ('num', RobustScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])
    
    gb_classifier = GradientBoostingClassifier(random_state=42)
    
    full_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', gb_classifier)
    ])
    
    param_dist = {
        'classifier__n_estimators': [50, 100, 150],
        'classifier__learning_rate': [0.01, 0.05, 0.1],
        'classifier__max_depth': [3, 4, 5],
        'classifier__subsample': [0.8, 1.0]
    }
    
    search = RandomizedSearchCV(full_pipeline, param_distributions=param_dist, n_iter=10, 
                                cv=5, scoring='roc_auc', random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    
    best_model = search.best_estimator_
    
    # Calibrate probabilities using Isotonic Regression
    calibrated_model = CalibratedClassifierCV(best_model, method='isotonic', cv=3)
    calibrated_model.fit(X_train, y_train)
    
    y_pred = calibrated_model.predict(X_test)
    y_prob = calibrated_model.predict_proba(X_test)[:, 1]
    
    auc_score = roc_auc_score(y_test, y_prob)
    print("=== CUSTOMER CHURN MODEL EVALUATION ===")
    print(f"ROC-AUC Score: {auc_score:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    joblib.dump(calibrated_model, 'projects/01_customer_churn/churn_model.joblib')
    print("Model pipeline successfully saved to projects/01_customer_churn/churn_model.joblib")
    return calibrated_model, X_test, y_test, preprocessor

if __name__ == '__main__':
    data = generate_synthetic_data()
    build_and_train_pipeline(data)
