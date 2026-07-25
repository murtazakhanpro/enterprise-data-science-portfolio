"""
Project 3: Visual Asset Generator
Author: Murtaza Ali Khan
Description: Generates Security Market Line (SML), Monte Carlo Efficient Frontier, and Rolling Beta Stability plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

def generate_visual_assets():
    os.makedirs('projects/03_capm_finance/assets', exist_ok=True)
    plt.style.use('dark_background')
    
    artifacts = joblib.load('projects/03_capm_finance/capm_results.joblib')
    capm_metrics = artifacts['capm_metrics']
    mc_results = artifacts['mc_results']
    returns_df = artifacts['returns_df']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), facecolor='#0B132B')
    for ax in axes:
        ax.set_facecolor('#1C2541')
        
    # Chart 1: Security Market Line (SML)
    betas = capm_metrics['Beta'].values
    expected_returns = capm_metrics['Annual_Return'].values
    tickers = capm_metrics.index.values
    
    axes[0].scatter(betas, expected_returns, color='#F59E0B', s=120, zorder=5)
    for i, txt in enumerate(tickers):
        axes[0].annotate(txt, (betas[i]+0.02, expected_returns[i]+0.002), color='white', weight='bold', fontsize=10)
        
    # SML line: E(R) = Rf + Beta * (Rm - Rf)
    rf = 0.04
    rm = returns_df['MARKET'].mean() * 252
    sml_x = np.linspace(0, 2.0, 100)
    sml_y = rf + sml_x * (rm - rf)
    axes[0].plot(sml_x, sml_y, color='#38BDF8', linestyle='--', lw=2, label='Security Market Line (SML)')
    axes[0].set_title('Security Market Line (SML) & Asset Betas', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[0].set_xlabel('Asset Beta (β)', color='#94A3B8')
    axes[0].set_ylabel('Expected Annual Return', color='#94A3B8')
    axes[0].legend(facecolor='#0B132B', edgecolor='#334155')
    axes[0].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    # Chart 2: Monte Carlo Efficient Frontier
    sc = axes[1].scatter(mc_results['volatility'], mc_results['returns'], c=mc_results['sharpe'],
                         cmap='viridis', s=10, alpha=0.6)
    cbar = plt.colorbar(sc, ax=axes[1])
    cbar.set_label('Sharpe Ratio', color='#94A3B8')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax, 'yticklabels'), color='white')
    
    max_sharpe_idx = np.argmax(mc_results['sharpe'])
    axes[1].scatter(mc_results['volatility'][max_sharpe_idx], mc_results['returns'][max_sharpe_idx],
                    color='#EF4444', marker='*', s=300, label='Max Sharpe Ratio Portfolio')
    axes[1].set_title('Monte Carlo Efficient Frontier (50k Portfolios)', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[1].set_xlabel('Annualized Volatility (Risk)', color='#94A3B8')
    axes[1].set_ylabel('Expected Return', color='#94A3B8')
    axes[1].legend(facecolor='#0B132B', edgecolor='#334155')
    axes[1].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    # Chart 3: Rolling 60-Day Beta Stability
    rolling_beta = returns_df['NVDA'].rolling(60).cov(returns_df['MARKET']) / returns_df['MARKET'].rolling(60).var()
    axes[2].plot(returns_df.index, rolling_beta, color='#10B981', lw=2, label='NVDA Rolling 60-Day Beta')
    axes[2].axhline(1.0, color='#64748B', linestyle=':', label='Market Benchmark (β = 1.0)')
    axes[2].set_title('Rolling 60-Day Asset Beta Stability', fontsize=13, color='white', pad=12, fontweight='bold')
    axes[2].set_xlabel('Date', color='#94A3B8')
    axes[2].set_ylabel('Rolling Beta', color='#94A3B8')
    axes[2].legend(facecolor='#0B132B', edgecolor='#334155')
    axes[2].grid(True, linestyle=':', alpha=0.3, color='#475569')
    
    plt.suptitle('PROJECT 3: CAPM FINANCIAL RISK & PORTFOLIO OPTIMIZATION', fontsize=16, color='white', weight='bold', y=1.02)
    plt.tight_layout()
    output_path = 'projects/03_capm_finance/assets/capm_data_insights.jpg'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Visual asset successfully generated at {output_path}")

if __name__ == '__main__':
    generate_visual_assets()
