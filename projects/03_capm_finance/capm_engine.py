"""
Project 3: Institutional CAPM Financial Analytics & Risk Suite
Author: Murtaza Ali Khan
Description: Quantitative Finance engine for OLS Beta estimation, rolling window Beta tracking,
             Monte Carlo Efficient Frontier simulation, and SciPy constrained portfolio optimization.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from scipy.optimize import minimize
import joblib

def generate_financial_data(n_days=500, tickers=['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA']):
    np.random.seed(42)
    dates = pd.date_range(end=pd.Timestamp.now(), periods=n_days, freq='B')
    
    # Market benchmark returns (S&P 500 equivalent)
    market_returns = np.random.normal(0.0005, 0.012, size=n_days)
    
    # Individual stock returns with defined betas and idiosyncratic noise
    true_betas = {'AAPL': 1.15, 'MSFT': 1.05, 'GOOGL': 1.20, 'AMZN': 1.30, 'NVDA': 1.65}
    returns_dict = {'MARKET': market_returns}
    
    for ticker in tickers:
        beta = true_betas[ticker]
        stock_ret = beta * market_returns + np.random.normal(0.0002, 0.015, size=n_days)
        returns_dict[ticker] = stock_ret
        
    returns_df = pd.DataFrame(returns_dict, index=dates)
    return returns_df

def compute_capm_metrics(returns_df, risk_free_rate=0.04):
    tickers = [col for col in returns_df.columns if col != 'MARKET']
    daily_rf = risk_free_rate / 252.0
    
    market_excess = returns_df['MARKET'] - daily_rf
    results = {}
    
    for ticker in tickers:
        stock_excess = returns_df[ticker] - daily_rf
        
        reg = LinearRegression()
        X = market_excess.values.reshape(-1, 1)
        y = stock_excess.values
        reg.fit(X, y)
        
        beta = reg.coef_[0]
        alpha = reg.intercept_ * 252.0 # Annualized Alpha
        r2 = reg.score(X, y)
        ann_return = returns_df[ticker].mean() * 252.0
        ann_volatility = returns_df[ticker].std() * np.sqrt(252)
        sharpe_ratio = (ann_return - risk_free_rate) / ann_volatility
        
        results[ticker] = {
            'Beta': beta,
            'Alpha': alpha,
            'R2': r2,
            'Annual_Return': ann_return,
            'Annual_Volatility': ann_volatility,
            'Sharpe_Ratio': sharpe_ratio
        }
        
    return pd.DataFrame(results).T

def run_monte_carlo_efficient_frontier(returns_df, n_portfolios=10000, risk_free_rate=0.04):
    tickers = [col for col in returns_df.columns if col != 'MARKET']
    asset_returns = returns_df[tickers]
    
    mean_returns = asset_returns.mean() * 252
    cov_matrix = asset_returns.cov() * 252
    
    num_assets = len(tickers)
    weights_record = []
    returns_record = []
    volatility_record = []
    sharpe_record = []
    
    np.random.seed(42)
    for _ in range(n_portfolios):
        weights = np.random.random(num_assets)
        weights /= np.sum(weights)
        
        p_return = np.sum(weights * mean_returns)
        p_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        p_sharpe = (p_return - risk_free_rate) / p_volatility
        
        weights_record.append(weights)
        returns_record.append(p_return)
        volatility_record.append(p_volatility)
        sharpe_record.append(p_sharpe)
        
    mc_results = {
        'returns': np.array(returns_record),
        'volatility': np.array(volatility_record),
        'sharpe': np.array(sharpe_record),
        'weights': np.array(weights_record),
        'tickers': tickers
    }
    return mc_results

def run_scipy_optimization(returns_df, risk_free_rate=0.04):
    tickers = [col for col in returns_df.columns if col != 'MARKET']
    asset_returns = returns_df[tickers]
    mean_returns = asset_returns.mean() * 252
    cov_matrix = asset_returns.cov() * 252
    num_assets = len(tickers)
    
    def neg_sharpe_ratio(weights):
        p_return = np.sum(weights * mean_returns)
        p_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        return -(p_return - risk_free_rate) / p_volatility

    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0.0, 1.0) for _ in range(num_assets))
    init_weights = num_assets * [1.0 / num_assets]
    
    opt_results = minimize(neg_sharpe_ratio, init_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    max_sharpe_weights = opt_results.x
    
    opt_data = {
        'tickers': tickers,
        'max_sharpe_weights': max_sharpe_weights,
        'opt_sharpe': -opt_results.fun
    }
    return opt_data

if __name__ == '__main__':
    data = generate_financial_data()
    capm_df = compute_capm_metrics(data)
    print("=== CAPM ASSET RISK METRICS ===")
    print(capm_df)
    
    mc_results = run_monte_carlo_efficient_frontier(data)
    opt_data = run_scipy_optimization(data)
    
    artifacts = {
        'returns_df': data,
        'capm_metrics': capm_df,
        'mc_results': mc_results,
        'opt_data': opt_data
    }
    joblib.dump(artifacts, 'projects/03_capm_finance/capm_results.joblib')
    print("Quantitative finance artifacts saved to projects/03_capm_finance/capm_results.joblib")
