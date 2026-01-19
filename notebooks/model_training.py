#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Promoter Classification Model Training
======================================

This script trains an SVM classifier to distinguish promoter sequences
from non-promoter sequences using k-mer frequencies as features.

Can be run as a script or converted to Jupyter notebook using:
    jupytext --to notebook notebooks/model_training.py
"""

# %% [markdown]
# # Promoter Classification with Machine Learning
# 
# In this notebook, we train a Support Vector Machine (SVM) to classify
# DNA sequences as **promoters** or **non-promoters** based on k-mer frequencies.

# %% [markdown]
# ## 1. Setup and Imports

# %%
import sys
from pathlib import Path

# Add src to path for importing our modules
project_root = Path(__file__).parent.parent if '__file__' in dir() else Path.cwd().parent
sys.path.insert(0, str(project_root / 'src'))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)
import joblib

# Import our feature extraction module
from features import load_fasta, sequences_to_dataframe

print("✅ Libraries loaded successfully")

# %% [markdown]
# ## 2. Load Data

# %%
# Define paths
data_dir = project_root / 'data'
promoter_file = data_dir / 'promoters.fasta'
non_promoter_file = data_dir / 'non_promoters.fasta'

# Load sequences
print("Loading sequences...")
promoters = load_fasta(promoter_file)
non_promoters = load_fasta(non_promoter_file)

print(f"  Loaded {len(promoters)} promoter sequences")
print(f"  Loaded {len(non_promoters)} non-promoter sequences")

# %% [markdown]
# ## 3. Feature Extraction

# %%
# Combine sequences and create labels
all_sequences = promoters + non_promoters
labels = [1] * len(promoters) + [0] * len(non_promoters)

# Extract features using k-mer frequencies (k=6)
print("\nExtracting k-mer features (k=6)...")
df = sequences_to_dataframe(all_sequences, labels, k=6, include_gc=True)

# Separate features (X) and labels (y)
X = df.drop('label', axis=1)
y = df['label']

print(f"\nFeature matrix shape: {X.shape}")
print(f"  - Samples: {X.shape[0]}")
print(f"  - Features: {X.shape[1]}")
print(f"\nClass distribution:")
print(f"  Promoters (1): {y.sum()}")
print(f"  Non-promoters (0): {len(y) - y.sum()}")

# %% [markdown]
# ## 4. Train/Test Split

# %%
# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # Maintain class balance
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# %% [markdown]
# ## 5. Hyperparameter Tuning with GridSearchCV

# %%
# Create base pipeline
base_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(random_state=42, probability=True))  # probability=True for ROC curve
])

# Define parameter grid
param_grid = {
    'svm__C': [0.1, 1.0, 10.0, 100.0],
    'svm__kernel': ['linear', 'rbf']
}

print("Performing GridSearchCV hyperparameter tuning...")
print(f"Parameter grid: {param_grid}")

# Perform grid search with 5-fold cross-validation
grid_search = GridSearchCV(
    base_pipeline,
    param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print("\n" + "=" * 50)
print("GRID SEARCH RESULTS")
print("=" * 50)
print(f"\nBest parameters: {grid_search.best_params_}")
print(f"Best cross-validation F1 score: {grid_search.best_score_:.4f}")

# Get the best model
best_pipeline = grid_search.best_estimator_

# %% [markdown]
# ## 6. GridSearchCV Results Summary

# %%
# Show all results
results_df = pd.DataFrame(grid_search.cv_results_)
results_summary = results_df[['param_svm__C', 'param_svm__kernel', 'mean_test_score', 'std_test_score', 'rank_test_score']]
results_summary = results_summary.sort_values('rank_test_score')
print("\nAll parameter combinations (sorted by rank):")
print(results_summary.to_string(index=False))

# %% [markdown]
# ## 7. Evaluate Best Model on Test Set

# %%
# Make predictions with best model
y_pred = best_pipeline.predict(X_test)
y_prob = best_pipeline.predict_proba(X_test)[:, 1]  # Probability of positive class

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n" + "=" * 50)
print("BEST MODEL EVALUATION RESULTS")
print("=" * 50)
print(f"\n📊 Accuracy:  {accuracy:.4f} ({accuracy*100:.1f}%)")
print(f"📊 Precision: {precision:.4f}")
print(f"📊 Recall:    {recall:.4f}")
print(f"📊 F1-Score:  {f1:.4f}")

# %% [markdown]
# ## 8. ROC Curve and AUC Score

# %%
# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

print(f"\n📊 AUC Score: {roc_auc:.4f}")

# Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('Receiver Operating Characteristic (ROC) Curve\nPromoter vs Non-Promoter Classification', fontsize=14)
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)

# Save the plot
roc_plot_path = project_root / 'models' / 'roc_curve.png'
plt.savefig(roc_plot_path, dpi=150, bbox_inches='tight')
plt.close()  # Close the figure to free memory
print(f"\n✅ ROC curve saved to: {roc_plot_path}")

# %% [markdown]
# ## 9. Classification Report

# %%
print("\n" + "=" * 50)
print("CLASSIFICATION REPORT")
print("=" * 50)
print(classification_report(
    y_test, y_pred,
    target_names=['Non-Promoter', 'Promoter']
))

# %% [markdown]
# ## 10. Confusion Matrix

# %%
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print("-" * 30)
print(f"                 Predicted")
print(f"               Neg    Pos")
print(f"Actual Neg     {cm[0,0]:3d}    {cm[0,1]:3d}")
print(f"Actual Pos     {cm[1,0]:3d}    {cm[1,1]:3d}")

# %% [markdown]
# ## 11. Save the Best Model

# %%
# Save as .pkl file as requested
model_path = project_root / 'models' / 'promoter_predictor.pkl'
model_path.parent.mkdir(exist_ok=True)
joblib.dump(best_pipeline, model_path)
print(f"\n✅ Best model saved to: {model_path}")

# Also save model metadata
metadata = {
    'best_params': grid_search.best_params_,
    'best_cv_score': grid_search.best_score_,
    'test_accuracy': accuracy,
    'test_precision': precision,
    'test_recall': recall,
    'test_f1': f1,
    'test_auc': roc_auc
}

metadata_path = project_root / 'models' / 'model_metadata.txt'
with open(metadata_path, 'w') as f:
    f.write("Promoter Predictor Model Metadata\n")
    f.write("=" * 40 + "\n\n")
    for key, value in metadata.items():
        f.write(f"{key}: {value}\n")
print(f"✅ Model metadata saved to: {metadata_path}")

# %% [markdown]
# ## Summary
# 
# We successfully trained and tuned an SVM classifier for promoter classification:
# 
# **Hyperparameter Tuning:**
# - Tested C values: [0.1, 1.0, 10.0, 100.0]
# - Tested kernels: ['linear', 'rbf']
# - Used 5-fold cross-validation
# 
# **Best Model Performance:**
# - See metrics above for accuracy, precision, recall, F1, and AUC
# 
# **Outputs:**
# - Trained model: `models/promoter_predictor.pkl`
# - ROC curve: `models/roc_curve.png`
# - Model metadata: `models/model_metadata.txt`

# %%
print("\n" + "=" * 50)
print("TRAINING COMPLETE!")
print("=" * 50)
