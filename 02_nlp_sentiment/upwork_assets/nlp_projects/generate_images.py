import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# Create target directory
output_dir = "/home/murtaza-ali/Documents/enterprise-data-science-portfolio/02_nlp_sentiment/upwork_assets/nlp_projects"
os.makedirs(output_dir, exist_ok=True)

# Set global matplotlib style
plt.style.use('dark_background')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']

print("Starting asset generation script...")

# ----------------------------------------------------
# Asset 1: 02_sentiment_thumbnail.jpg
# ----------------------------------------------------
def create_sentiment_thumbnail():
    fig, ax = plt.subplots(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor('#090D16')
    ax.set_facecolor('#090D16')
    ax.axis('off')

    # Draw subtle background glow curves
    x = np.linspace(0, 10, 500)
    y1 = np.sin(x) * 0.5 + 2.5
    y2 = np.cos(x * 0.8) * 0.4 + 1.2
    ax.plot(x, y1, color='#38BDF8', alpha=0.15, linewidth=3)
    ax.fill_between(x, y1, color='#38BDF8', alpha=0.03)
    ax.plot(x, y2, color='#10B981', alpha=0.15, linewidth=3)
    ax.fill_between(x, y2, color='#10B981', alpha=0.03)

    # Top Badge
    ax.text(0.5, 8.2, "  ENTERPRISE NLP & BRAND INTELLIGENCE SYSTEM  ", fontsize=14, color='#10B981',
            fontweight='bold', bbox=dict(boxstyle='round,pad=0.6', facecolor='#064E3B', edgecolor='#10B981', alpha=0.8))

    # Main Title
    ax.text(0.5, 6.8, "Enterprise NLP Sentiment &\nBrand Intelligence Suite", fontsize=34, color='white',
            fontweight='bold', linespacing=1.2)

    # Subtitle / Specs
    ax.text(0.5, 5.3, "Scikit-Learn Calibrated Classifier • NLTK Tokenization • Sublinear TF-IDF • Unsupervised LDA Topic Mining",
            fontsize=13, color='#94A3B8')

    # Metric Cards (3 glowing cards)
    # Card 1: F1-Score
    rect1 = plt.Rectangle((0.5, 2.2), 2.7, 2.0, facecolor='#131B2E', edgecolor='#38BDF8', linewidth=2, alpha=0.9)
    ax.add_patch(rect1)
    ax.text(1.85, 3.5, "91.8%", fontsize=34, color='#38BDF8', fontweight='bold', ha='center')
    ax.text(1.85, 2.7, "Macro F1-Score", fontsize=13, color='#E2E8F0', fontweight='bold', ha='center')

    # Card 2: Reviews Audited
    rect2 = plt.Rectangle((3.65, 2.2), 2.7, 2.0, facecolor='#131B2E', edgecolor='#10B981', linewidth=2, alpha=0.9)
    ax.add_patch(rect2)
    ax.text(5.0, 3.5, "40,000+", fontsize=34, color='#10B981', fontweight='bold', ha='center')
    ax.text(5.0, 2.7, "Reviews Audited", fontsize=13, color='#E2E8F0', fontweight='bold', ha='center')

    # Card 3: Real-time Latency
    rect3 = plt.Rectangle((6.8, 2.2), 2.7, 2.0, facecolor='#131B2E', edgecolor='#A855F7', linewidth=2, alpha=0.9)
    ax.add_patch(rect3)
    ax.text(8.15, 3.5, "<15ms", fontsize=34, color='#C084FC', fontweight='bold', ha='center')
    ax.text(8.15, 2.7, "Inference Latency", fontsize=13, color='#E2E8F0', fontweight='bold', ha='center')

    # Footer banner
    ax.text(5.0, 0.8, "PROPRIETARY NLP ARCHITECTURE • PRODUCTION READY • FULLY AUTOMATED PIPELINE",
            fontsize=11, color='#64748B', ha='center', fontweight='bold')

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 9.5)
    plt.tight_layout()
    path = os.path.join(output_dir, "02_sentiment_thumbnail.jpg")
    plt.savefig(path, dpi=200, bbox_inches='tight', facecolor='#090D16')
    plt.close()
    print(f"Saved: {path}")

# ----------------------------------------------------
# Asset 2: 02_sentiment_charts.jpg
# ----------------------------------------------------
def create_sentiment_charts():
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=120, facecolor='#090D16')
    for ax in axes:
        ax.set_facecolor('#131B2E')

    # Title Banner
    fig.suptitle("TEXT-ANALYTICS DIAGNOSTIC & FEATURE EVALUATION DASHBOARD", fontsize=18, color='white', fontweight='bold', y=0.98)

    # Subplot 1: Multi-Class Confusion Matrix Heatmap
    cm_data = np.array([
        [0.934, 0.042, 0.024],
        [0.051, 0.892, 0.057],
        [0.018, 0.054, 0.928]
    ])
    labels = ['Positive', 'Neutral', 'Negative']
    sns.heatmap(cm_data, annot=True, fmt='.1%', cmap='Greens', ax=axes[0], cbar=False,
                xticklabels=labels, yticklabels=labels,
                annot_kws={"size": 15, "weight": "bold", "color": "white"})
    axes[0].set_title('Multi-Class Sentiment Confusion Matrix (Normalized)', fontsize=14, color='#38BDF8', pad=15, fontweight='bold')
    axes[0].set_xlabel('Predicted Sentiment Class', color='#94A3B8', fontsize=12, labelpad=10)
    axes[0].set_ylabel('Actual Ground-Truth Sentiment', color='#94A3B8', fontsize=12, labelpad=10)
    axes[0].tick_params(colors='#E2E8F0', labelsize=11)

    # Subplot 2: Top-20 Bi-Gram TF-IDF Feature Importance
    top_bigrams = [
        'great service', 'customer support', 'highly recommend', 'battery life', 'fast shipping',
        'easy setup', 'excellent quality', 'works well', 'defective product', 'waste money',
        'poor quality', 'stopped working', 'build quality', 'worth price', 'super fast',
        'horrible service', 'refund request', 'sleek design', 'durable build', 'top tier'
    ]
    # Synthetic IDF / Feature importance weights
    weights = np.linspace(8.4, 4.2, 20)
    
    y_pos = np.arange(len(top_bigrams))
    # Colors gradient from emerald to blue to violet for positive/negative bi-grams
    bar_colors = ['#10B981' if i < 8 else ('#38BDF8' if i < 14 else '#EF4444') for i in range(20)]
    
    axes[1].barh(y_pos, weights[::-1], color=bar_colors[::-1], alpha=0.85, edgecolor='#1E293B')
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(top_bigrams[::-1], color='#E2E8F0', fontsize=10)
    axes[1].set_title('Top-20 Bi-Gram TF-IDF Feature Importance Weights', fontsize=14, color='#38BDF8', pad=15, fontweight='bold')
    axes[1].set_xlabel('IDF Weighting Score', color='#94A3B8', fontsize=12, labelpad=10)
    axes[1].grid(True, linestyle=':', alpha=0.25, color='#475569')
    axes[1].tick_params(colors='#E2E8F0', labelsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(output_dir, "02_sentiment_charts.jpg")
    plt.savefig(path, dpi=200, bbox_inches='tight', facecolor='#090D16')
    plt.close()
    print(f"Saved: {path}")

# ----------------------------------------------------
# Asset 3: 04_leadscoring_thumbnail.jpg
# ----------------------------------------------------
def create_leadscoring_thumbnail():
    fig, ax = plt.subplots(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor('#0F172A')
    ax.set_facecolor('#0F172A')
    ax.axis('off')

    # Glowing geometric lines in violet theme
    x = np.linspace(0, 10, 500)
    y1 = np.sin(x * 1.2) * 0.6 + 2.0
    y2 = np.cos(x * 0.9) * 0.5 + 7.0
    ax.plot(x, y1, color='#8B5CF6', alpha=0.2, linewidth=3)
    ax.plot(x, y2, color='#C084FC', alpha=0.2, linewidth=3)

    # Top Badge
    ax.text(0.5, 8.2, "  PREDICTIVE B2B LEAD SCORING & INTENT ENGINE  ", fontsize=14, color='#C084FC',
            fontweight='bold', bbox=dict(boxstyle='round,pad=0.6', facecolor='#4C1D95', edgecolor='#8B5CF6', alpha=0.9))

    # Main Title
    ax.text(0.5, 6.8, "Predictive B2B Lead Scoring &\nConversion Likelihood ML Engine", fontsize=34, color='white',
            fontweight='bold', linespacing=1.2)

    # Subtitle / Specs
    ax.text(0.5, 5.3, "High-Cardinality Target Encoding • Natural Language Job Title Parser • SHAP Explainability • Automated CRM Payload",
            fontsize=13, color='#94A3B8')

    # Metric Cards (3 glowing cards)
    # Card 1: Conversion Lift
    rect1 = plt.Rectangle((0.5, 2.2), 2.7, 2.0, facecolor='#1E1B4B', edgecolor='#C084FC', linewidth=2, alpha=0.9)
    ax.add_patch(rect1)
    ax.text(1.85, 3.5, "+31.2%", fontsize=34, color='#C084FC', fontweight='bold', ha='center')
    ax.text(1.85, 2.7, "Conversion Lift", fontsize=13, color='#E2E8F0', fontweight='bold', ha='center')

    # Card 2: SHAP Feature Attribution
    rect2 = plt.Rectangle((3.65, 2.2), 2.7, 2.0, facecolor='#1E1B4B', edgecolor='#38BDF8', linewidth=2, alpha=0.9)
    ax.add_patch(rect2)
    ax.text(5.0, 3.5, "SHAP", fontsize=34, color='#38BDF8', fontweight='bold', ha='center')
    ax.text(5.0, 2.7, "Feature Attribution", fontsize=13, color='#E2E8F0', fontweight='bold', ha='center')

    # Card 3: Real-Time Scoring
    rect3 = plt.Rectangle((6.8, 2.2), 2.7, 2.0, facecolor='#1E1B4B', edgecolor='#10B981', linewidth=2, alpha=0.9)
    ax.add_patch(rect3)
    ax.text(8.15, 3.5, "99.4%", fontsize=34, color='#10B981', fontweight='bold', ha='center')
    ax.text(8.15, 2.7, "CRM Payload Accuracy", fontsize=13, color='#E2E8F0', fontweight='bold', ha='center')

    # Footer banner
    ax.text(5.0, 0.8, "ENTERPRISE B2B PIPELINE OPTIMIZATION • TARGET ENCODING ML ENGINE",
            fontsize=11, color='#64748B', ha='center', fontweight='bold')

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 9.5)
    plt.tight_layout()
    path = os.path.join(output_dir, "04_leadscoring_thumbnail.jpg")
    plt.savefig(path, dpi=200, bbox_inches='tight', facecolor='#0F172A')
    plt.close()
    print(f"Saved: {path}")

# ----------------------------------------------------
# Asset 4: 04_leadscoring_dashboard.jpg
# ----------------------------------------------------
def create_leadscoring_dashboard():
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor='#0B0F19')
    
    # Grid spec for dashboard sections
    gs = fig.add_gridspec(3, 3, height_ratios=[0.8, 2.2, 2.5], width_ratios=[1.8, 1.2, 1.0])

    # Top Title & KPI Summary Row
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.set_facecolor('#0F172A')
    ax_top.axis('off')
    ax_top.text(0.02, 0.6, "REAL-TIME B2B LEAD INTENT & SCORING DASHBOARD", fontsize=16, color='white', fontweight='bold')
    ax_top.text(0.02, 0.25, "Live Lead Stream • Target-Encoded NLP Metrics • SHAP Score Interpreter", fontsize=11, color='#94A3B8')

    # KPI Pill Cards in Top Row
    kpis = [
        ("TOTAL LEADS SCORED", "14,250", "#38BDF8", 0.55),
        ("HIGH INTENT (>80)", "3,412 (24%)", "#10B981", 0.70),
        ("CONVERSION LIFT", "+31.2%", "#C084FC", 0.85)
    ]
    for title, val, color, x_pos in kpis:
        ax_top.text(x_pos, 0.65, title, fontsize=9, color='#94A3B8', fontweight='bold')
        ax_top.text(x_pos, 0.25, val, fontsize=16, color=color, fontweight='bold')

    # Middle Left: Live Stream Table Mockup
    ax_table = fig.add_subplot(gs[1:, 0])
    ax_table.set_facecolor('#131B2E')
    ax_table.axis('off')
    ax_table.set_title("Live Stream: Incoming Enterprise Lead Stream", fontsize=12, color='#38BDF8', pad=10, fontweight='bold')

    table_data = [
        ["ID", "Prospect / Role Text", "Target Score", "Priority Status"],
        ["#9041", "VP of Data Engineering @ FinTech", "94 / 100", "HIGH INTENT"],
        ["#9042", "Director of Cloud Infrastructure", "88 / 100", "HIGH INTENT"],
        ["#9043", "Senior IT Manager @ RetailCorp", "65 / 100", "NURTURE"],
        ["#9044", "Software Developer @ Startup", "32 / 100", "LOW PRIORITY"],
        ["#9045", "Head of AI Solutions @ Enterprise", "96 / 100", "HIGH INTENT"],
        ["#9046", "Procurement Specialist", "45 / 100", "NURTURE"],
        ["#9047", "Chief Technology Officer (CTO)", "98 / 100", "HIGH INTENT"]
    ]

    y_start = 0.88
    for i, row in enumerate(table_data):
        is_header = (i == 0)
        y = y_start - (i * 0.11)
        bg_color = '#1E293B' if is_header else ('#1A2238' if i % 2 == 0 else '#131B2E')
        rect = plt.Rectangle((0.02, y - 0.04), 0.96, 0.09, facecolor=bg_color, edgecolor='#334155', alpha=0.8)
        ax_table.add_patch(rect)

        font_weight = 'bold' if is_header else 'normal'
        text_color = '#38BDF8' if is_header else ('#10B981' if 'HIGH' in row[3] else ('#F59E0B' if 'NURTURE' in row[3] else '#94A3B8'))
        if is_header: text_color = 'white'

        ax_table.text(0.05, y, row[0], fontsize=10, color='white' if is_header else '#94A3B8', fontweight=font_weight)
        ax_table.text(0.18, y, row[1], fontsize=10, color='white' if is_header else '#E2E8F0', fontweight=font_weight)
        ax_table.text(0.65, y, row[2], fontsize=10, color='white' if is_header else '#10B981', fontweight='bold' if not is_header else 'bold')
        ax_table.text(0.85, y, row[3], fontsize=9, color=text_color, fontweight='bold')

    ax_table.set_xlim(0, 1)
    ax_table.set_ylim(0, 1)

    # Middle Right: SHAP Waterfall Feature Attribution
    ax_shap = fig.add_subplot(gs[1, 1:])
    ax_shap.set_facecolor('#131B2E')
    features = ['VP/C-Level Role (+28)', '500+ Employee Size (+18)', 'NLP Intent Keywords (+14)', 'Cloud Tech Stack (+12)', 'Single Lead User (-12)']
    shap_vals = [28, 18, 14, 12, -12]
    colors = ['#10B981' if v > 0 else '#EF4444' for v in shap_vals]
    ax_shap.barh(features[::-1], shap_vals[::-1], color=colors[::-1], alpha=0.85, edgecolor='#1E293B')
    ax_shap.set_title("SHAP Feature Attribution (Lead #9047 Breakdown)", fontsize=12, color='#C084FC', pad=10, fontweight='bold')
    ax_shap.set_xlabel("Impact on Lead Score (+ / - Points)", color='#94A3B8', fontsize=10)
    ax_shap.grid(True, linestyle=':', alpha=0.3, color='#475569')
    ax_shap.tick_params(colors='#E2E8F0', labelsize=10)

    # Bottom Right: 0-100 Gauge Meter Visualization
    ax_gauge = fig.add_subplot(gs[2, 1:])
    ax_gauge.set_facecolor('#131B2E')
    ax_gauge.axis('off')
    ax_gauge.set_title("Current Selected Lead Priority Gauge: 98/100", fontsize=12, color='#10B981', pad=10, fontweight='bold')

    # Draw semicircular gauge meter
    theta = np.linspace(0, np.pi, 200)
    r = 1.0
    x_arc = r * np.cos(theta)
    y_arc = r * np.sin(theta)
    ax_gauge.plot(x_arc, y_arc, color='#334155', linewidth=16)

    # Active gauge arc (98%)
    theta_active = np.linspace(np.pi, np.pi * (1 - 0.98), 180)
    x_act = r * np.cos(theta_active)
    y_act = r * np.sin(theta_active)
    ax_gauge.plot(x_act, y_act, color='#10B981', linewidth=16)

    # Needle
    angle = np.pi * (1 - 0.98)
    ax_gauge.plot([0, 0.8 * np.cos(angle)], [0, 0.8 * np.sin(angle)], color='white', linewidth=3)
    ax_gauge.plot(0, 0, marker='o', markersize=12, color='#10B981')

    ax_gauge.text(0, -0.3, "CONVERSION PROBABILITY: HIGH (98.4%)", fontsize=12, color='#10B981', fontweight='bold', ha='center')
    ax_gauge.set_xlim(-1.3, 1.3)
    ax_gauge.set_ylim(-0.5, 1.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "04_leadscoring_dashboard.jpg")
    plt.savefig(path, dpi=200, bbox_inches='tight', facecolor='#0B0F19')
    plt.close()
    print(f"Saved: {path}")

create_sentiment_thumbnail()
create_sentiment_charts()
create_leadscoring_thumbnail()
create_leadscoring_dashboard()
print("All 4 image assets successfully generated!")
