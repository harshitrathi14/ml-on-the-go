#!/usr/bin/env python3
"""
Training Visualization Script for ML on the Go
Generates ROC curves, metrics comparison, and feature importance charts
"""

import json
import requests
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Create output directory
output_dir = Path("visualizations")
output_dir.mkdir(exist_ok=True)

print("=" * 60)
print("ML on the Go - Training Visualization")
print("=" * 60)

# Run training
print("\n[1/5] Running model training...")
response = requests.post(
    "http://localhost:8000/train",
    json={"n_rows": 5000, "n_features": 50, "n_categorical": 8, "seed": 42}
)
data = response.json()

# Extract data
leaderboard = data["leaderboard"]
results = data["results"]
dataset = data["dataset"]

print(f"      Dataset: {dataset['n_rows']} rows, {dataset['n_features']} features")
print(f"      Models trained: {len(results)}")

# Color palette
colors = {
    "LogisticRegression": "#3dd6c6",  # aqua
    "RandomForest": "#ff6f59",         # coral
    "GradientBoosting": "#ffcb3c",     # gold
    "XGBoost": "#0a3d62",              # deep blue
    "LightGBM": "#8e44ad",             # purple
}

# ============================================================================
# 1. ROC Curves (All Models, Test Split)
# ============================================================================
print("\n[2/5] Generating ROC curves...")

fig, ax = plt.subplots(figsize=(10, 8))

for result in results:
    name = result["name"]
    roc = result["roc_curve"]["test"]
    auc = result["metrics"]["test"]["roc_auc"]

    ax.plot(
        roc["fpr"], roc["tpr"],
        label=f'{name} (AUC = {auc:.3f})',
        color=colors.get(name, "#333333"),
        linewidth=2
    )

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - All Models (Test Set)', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])

plt.tight_layout()
plt.savefig(output_dir / "roc_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print("      Saved: visualizations/roc_curves.png")

# ============================================================================
# 2. Model Comparison Bar Chart
# ============================================================================
print("\n[3/5] Generating model comparison chart...")

fig, ax = plt.subplots(figsize=(12, 6))

models = [r["name"] for r in results]
metrics_names = ["roc_auc", "f1", "precision", "recall"]
x = np.arange(len(models))
width = 0.2

for i, metric in enumerate(metrics_names):
    values = [r["metrics"]["test"][metric] for r in results]
    bars = ax.bar(x + i * width, values, width, label=metric.upper().replace("_", "-"))

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.2f}', ha='center', va='bottom', fontsize=8)

ax.set_xlabel('Model', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Performance Comparison (Test Set)', fontsize=14, fontweight='bold')
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(models, rotation=15, ha='right')
ax.legend(loc='upper right')
ax.set_ylim([0, 1.15])
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(output_dir / "model_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("      Saved: visualizations/model_comparison.png")

# ============================================================================
# 3. Leaderboard Horizontal Bar Chart
# ============================================================================
print("\n[4/5] Generating leaderboard chart...")

fig, ax = plt.subplots(figsize=(10, 6))

models = [m["model"] for m in leaderboard]
aucs = [m["roc_auc"] for m in leaderboard]
bar_colors = [colors.get(m, "#333333") for m in models]

bars = ax.barh(models, aucs, color=bar_colors, edgecolor='white', linewidth=2)

# Add value labels
for bar, auc in zip(bars, aucs):
    ax.text(auc + 0.005, bar.get_y() + bar.get_height()/2,
            f'{auc:.4f}', va='center', fontsize=11, fontweight='bold')

ax.set_xlabel('ROC-AUC Score', fontsize=12)
ax.set_title('Model Leaderboard (Test Set)', fontsize=14, fontweight='bold')
ax.set_xlim([0.8, 1.0])
ax.invert_yaxis()
ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(output_dir / "leaderboard.png", dpi=150, bbox_inches='tight')
plt.close()
print("      Saved: visualizations/leaderboard.png")

# ============================================================================
# 4. Feature Importance (Top Model)
# ============================================================================
print("\n[5/5] Generating feature importance chart...")

# Get best model's feature importance
best_model = leaderboard[0]["model"]
best_result = next(r for r in results if r["name"] == best_model)
importance = best_result["feature_importance"][:15]

fig, ax = plt.subplots(figsize=(10, 8))

features = [f["feature"] for f in importance]
values = [abs(f["importance"]) for f in importance]

bars = ax.barh(features, values, color=colors.get(best_model, "#3dd6c6"), edgecolor='white')

ax.set_xlabel('Importance Score', fontsize=12)
ax.set_title(f'Top 15 Feature Importance ({best_model})', fontsize=14, fontweight='bold')
ax.invert_yaxis()
ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(output_dir / "feature_importance.png", dpi=150, bbox_inches='tight')
plt.close()
print("      Saved: visualizations/feature_importance.png")

# ============================================================================
# 5. Split Stability Heatmap
# ============================================================================
print("\n[BONUS] Generating stability heatmap...")

fig, ax = plt.subplots(figsize=(10, 6))

splits = ["train", "test", "oot", "etrc"]
models = [r["name"] for r in results]
auc_matrix = np.array([[r["metrics"][s]["roc_auc"] for s in splits] for r in results])

im = ax.imshow(auc_matrix, cmap='RdYlGn', aspect='auto', vmin=0.8, vmax=1.0)

# Add colorbar
cbar = ax.figure.colorbar(im, ax=ax)
cbar.ax.set_ylabel('ROC-AUC', rotation=-90, va="bottom", fontsize=11)

# Add text annotations
for i in range(len(models)):
    for j in range(len(splits)):
        text = ax.text(j, i, f'{auc_matrix[i, j]:.3f}',
                       ha="center", va="center", color="black", fontsize=10)

ax.set_xticks(np.arange(len(splits)))
ax.set_yticks(np.arange(len(models)))
ax.set_xticklabels([s.upper() for s in splits])
ax.set_yticklabels(models)
ax.set_title('Model Stability Across Data Splits', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / "stability_heatmap.png", dpi=150, bbox_inches='tight')
plt.close()
print("      Saved: visualizations/stability_heatmap.png")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "=" * 60)
print("VISUALIZATION COMPLETE")
print("=" * 60)
print(f"\nAll charts saved to: {output_dir.absolute()}")
print("\nFiles generated:")
for f in sorted(output_dir.glob("*.png")):
    print(f"  - {f.name}")

print("\n" + "=" * 60)
print("LEADERBOARD SUMMARY")
print("=" * 60)
for i, m in enumerate(leaderboard, 1):
    print(f"  {i}. {m['model']:20} ROC-AUC: {m['roc_auc']:.4f}")
