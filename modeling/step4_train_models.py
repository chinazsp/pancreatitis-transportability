"""
STEP 4: Comprehensive model training and evaluation
- Multiple ML models (LR, RF, XGBoost, LightGBM)
- Cross-validation
- SHAP explainability
- Feature importance analysis
- Compare with traditional scores (BISAP, SIRS)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, 
                              f1_score, recall_score, precision_score, confusion_matrix,
                              roc_curve, precision_recall_curve, brier_score_loss,
                              classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb
import lightgbm as lgb

out_dir = Path("/Users/zsp/pancreatitis_study/results")
figs_dir = out_dir / "figures"
figs_dir.mkdir(exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300

# ============================================================
# Load data
# ============================================================
print("Loading data...")
df = pd.read_csv(out_dir / "patient_features_full.csv")
print(f"Shape: {df.shape}")

TARGET = 'OUTCOME_COMPOSITE'  # Primary target (29.9% positive)

# ============================================================
# Feature selection
# ============================================================
print("\nPreparing features...")

# Drop ID columns and outcomes
exclude = ['PATIENT_ID'] + [c for c in df.columns if c.startswith('OUTCOME_') 
                            or c.startswith('TREAT_RESULT')
                            or c in ['sev_text', 'sev_outcome']]
feature_cols = [c for c in df.columns if c not in exclude]

# Drop features with >80% missing
missing_pct = df[feature_cols].isnull().mean()
drop_cols = missing_pct[missing_pct > 0.80].index.tolist()
feature_cols = [c for c in feature_cols if c not in drop_cols]
print(f"Dropped {len(drop_cols)} high-missing features")
print(f"Final features: {len(feature_cols)}")

X = df[feature_cols].copy()
y = df[TARGET].values

print(f"X shape: {X.shape}")
print(f"y distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

# ============================================================
# Preprocessing
# ============================================================
print("\nPreprocessing...")

# Impute missing values with median
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ============================================================
# Model definitions
# ============================================================
models = {
    'Logistic Regression': LogisticRegression(
        penalty='l2', C=1.0, solver='lbfgs', max_iter=5000,
        class_weight='balanced', random_state=42
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=10,
        class_weight='balanced', random_state=42, n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=42
    ),
    'XGBoost': xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=(y_train==0).sum()/(y_train==1).sum(),
        random_state=42, eval_metric='logloss', verbosity=0
    ),
    'LightGBM': lgb.LGBMClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        class_weight='balanced', random_state=42, verbose=-1
    ),
}

# ============================================================
# Cross-validation + Test evaluation
# ============================================================
print("\n" + "="*70)
print("  MODEL TRAINING & EVALUATION")
print("="*70)

results = []
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"\n  [{name}]")
    
    # Cross-validation
    cv_scores = cross_validate(
        model, X_train, y_train, cv=cv, 
        scoring=['roc_auc', 'average_precision', 'accuracy', 'f1', 'recall', 'precision'],
        return_train_score=False, n_jobs=-1
    )
    
    # Train on full training set
    model.fit(X_train, y_train)
    
    # Predict on test set
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Test metrics
    metrics = {
        'Model': name,
        'CV_AUC_mean': round(cv_scores['test_roc_auc'].mean(), 4),
        'CV_AUC_std': round(cv_scores['test_roc_auc'].std(), 4),
        'CV_AUPRC_mean': round(cv_scores['test_average_precision'].mean(), 4),
        'Test_AUC': round(roc_auc_score(y_test, y_proba), 4),
        'Test_AUPRC': round(average_precision_score(y_test, y_proba), 4),
        'Test_Accuracy': round(accuracy_score(y_test, y_pred), 4),
        'Test_F1': round(f1_score(y_test, y_pred), 4),
        'Test_Recall': round(recall_score(y_test, y_pred), 4),
        'Test_Precision': round(precision_score(y_test, y_pred), 4),
        'Test_Brier': round(brier_score_loss(y_test, y_proba), 4),
    }
    results.append(metrics)
    
    print(f"    CV AUC: {metrics['CV_AUC_mean']:.4f} ± {metrics['CV_AUC_std']:.4f}")
    print(f"    Test AUC: {metrics['Test_AUC']:.4f}, AUPRC: {metrics['Test_AUPRC']:.4f}")
    print(f"    Test F1: {metrics['Test_F1']:.4f}, Recall: {metrics['Test_Recall']:.4f}")

# ============================================================
# Results table
# ============================================================
df_results = pd.DataFrame(results).set_index('Model')
df_results = df_results.sort_values('Test_AUC', ascending=False)
print(f"\n{'='*70}")
print("  RESULTS")
print(f"{'='*70}")
print(df_results.to_string())
df_results.to_csv(out_dir / "model_results_composite.csv")

# ============================================================
# ROC curves
# ============================================================
print("\nPlotting ROC curves...")
fig, ax = plt.subplots(figsize=(8, 6))

colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
for (name, model), color in zip(models.items(), colors):
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', color=color, lw=2)

ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
ax.set_xlabel('1 - Specificity', fontsize=12)
ax.set_ylabel('Sensitivity', fontsize=12)
ax.set_title('ROC Curves - Composite Severity Prediction', fontsize=14)
ax.legend(loc='lower right', fontsize=9)
ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.02])
plt.tight_layout()
plt.savefig(figs_dir / "roc_curves_composite.png", dpi=300, bbox_inches='tight')
plt.close()

# ============================================================
# SHAP Analysis (best model)
# ============================================================
print("\nSHAP analysis...")
try:
    import shap
    
    best_model_name = df_results.index[0]
    best_model = models[best_model_name]
    print(f"  Best model: {best_model_name}")
    
    # Use TreeExplainer for tree-based models
    if hasattr(best_model, 'feature_importances_'):
        explainer = shap.TreeExplainer(best_model)
        
        # Sample for speed
        n_sample = min(500, X_test.shape[0])
        X_sample = X_test[:n_sample]
        
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        # Summary plot
        fig = plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_values, X_sample, feature_names=feature_cols,
            show=False, max_display=20
        )
        plt.tight_layout()
        plt.savefig(figs_dir / "shap_summary_composite.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("  SHAP summary saved")
        
        # Feature importance bar
        fig = plt.figure(figsize=(8, 6))
        shap.summary_plot(
            shap_values, X_sample, feature_names=feature_cols,
            plot_type="bar", show=False, max_display=20
        )
        plt.tight_layout()
        plt.savefig(figs_dir / "shap_importance_composite.png", dpi=300, bbox_inches='tight')
        plt.close()
        print("  SHAP importance saved")
        
        # Top features by mean |SHAP|
        mean_shap = np.abs(shap_values).mean(axis=0)
        shap_importance = pd.DataFrame({
            'Feature': feature_cols[:len(mean_shap)],
            'Mean_SHAP': mean_shap
        }).sort_values('Mean_SHAP', ascending=False)
        shap_importance.to_csv(out_dir / "shap_importance_composite.csv", index=False)
        print(f"\n  Top 10 SHAP features:")
        print(shap_importance.head(10).to_string())
        
except Exception as e:
    print(f"  SHAP failed: {e}")

# ============================================================
# Compare with traditional scores
# ============================================================
print(f"\n{'='*70}")
print("  TRADITIONAL SCORE COMPARISON")
print(f"{'='*70}")

# BISAP
if 'BISAP_SCORE' in df.columns:
    bisap_auc = roc_auc_score(df[TARGET], df['BISAP_SCORE'].fillna(0))
    print(f"  BISAP AUC: {bisap_auc:.4f}")

# SIRS
if 'SIRS_SCORE' in df.columns:
    sirs_auc = roc_auc_score(df[TARGET], df['SIRS_SCORE'].fillna(0))
    print(f"  SIRS AUC: {sirs_auc:.4f}")

# Age alone
age_auc = roc_auc_score(df[TARGET], df['AGE'].fillna(df['AGE'].median()))
print(f"  Age alone AUC: {age_auc:.4f}")

# MED_N_UNIQUE_DRUGS alone
if 'MED_N_UNIQUE_DRUGS' in df.columns:
    drug_auc = roc_auc_score(df[TARGET], df['MED_N_UNIQUE_DRUGS'].fillna(0))
    print(f"  N unique drugs AUC: {drug_auc:.4f}")

print(f"\n{'='*70}")
print("  TRAINING COMPLETE")
print(f"{'='*70}")
