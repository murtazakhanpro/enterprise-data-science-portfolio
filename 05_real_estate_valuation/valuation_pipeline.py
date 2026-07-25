"""
Project 5: Automated Real Estate Valuation Engine
Author: Murtaza Ali Khan
Description: Regression ensemble architecture (Ridge, RandomForest, GradientBoosting) wrapped in a
             TransformedTargetRegressor (log1p transform) with spatial & structural feature engineering.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

def generate_real_estate_data(n_samples=3500):
    np.random.seed(42)
    sqft = np.random.uniform(800, 4500, size=n_samples)
    bedrooms = np.random.randint(1, 6, size=n_samples)
    bathrooms = np.random.choice([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], size=n_samples)
    year_built = np.random.randint(1975, 2024, size=n_samples)
    age = 2026 - year_built
    
    dist_city_center_km = np.random.exponential(scale=10, size=n_samples)
    school_rating = np.random.uniform(3.0, 10.0, size=n_samples)
    neighborhood = np.random.choice(['Downtown', 'Suburbs North', 'Suburbs South', 'Tech Hub East', 'Waterfront'], size=n_samples)
    
    # Valuation price formula with noise
    base_price = (sqft * 220 + (10 - age) * 1200 + bedrooms * 15000 + bathrooms * 20000
                  - dist_city_center_km * 4500 + school_rating * 12000)
    
    neighborhood_multiplier = {'Downtown': 1.35, 'Suburbs North': 1.05, 'Suburbs South': 0.95, 'Tech Hub East': 1.25, 'Waterfront': 1.70}
    mult = np.array([neighborhood_multiplier[n] for n in neighborhood])
    
    price = base_price * mult + np.random.normal(0, 25000, size=n_samples)
    price = np.maximum(price, 80000) # Floor
    
    df = pd.DataFrame({
        'Total_SqFt': sqft,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Property_Age': age,
        'Dist_City_Center_KM': dist_city_center_km,
        'School_Rating': school_rating,
        'Neighborhood': neighborhood,
        'Price': price
    })
    return df

def build_valuation_pipeline(df):
    X = df.drop(columns=['Price'])
    y = df['Price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    num_cols = ['Total_SqFt', 'Bedrooms', 'Bathrooms', 'Property_Age', 'Dist_City_Center_KM', 'School_Rating']
    cat_cols = ['Neighborhood']
    
    preprocessor = ColumnTransformer(transformers=[
        ('num', RobustScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])
    
    ridge = Ridge(alpha=10.0)
    rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42)
    
    ensemble = VotingRegressor(estimators=[
        ('ridge', ridge),
        ('rf', rf),
        ('gb', gb)
    ])
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('ensemble', ensemble)
    ])
    
    # TransformedTargetRegressor applies log1p to target during training and expm1 during predict
    tt_regressor = TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)
    tt_regressor.fit(X_train, y_train)
    
    y_pred = tt_regressor.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    print("=== AUTOMATED REAL ESTATE VALUATION EVALUATION ===")
    print(f"R-Squared (R²): {r2:.4f}")
    print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
    print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    
    joblib.dump(tt_regressor, 'projects/05_real_estate_valuation/valuation_model.joblib')
    print("Valuation Model saved to projects/05_real_estate_valuation/valuation_model.joblib")
    return tt_regressor

if __name__ == '__main__':
    df = generate_real_estate_data()
    build_valuation_pipeline(df)
