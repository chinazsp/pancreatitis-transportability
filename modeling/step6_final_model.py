"""
Final Model: Simplified comprehensive evaluation
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json
import warnings
warnings.filterwarnings('ignore')

import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                              recall_score, precision_score, brier_score_loss,
                              roc_curve, precision_recall_curve)
from sklearn.calibration import calibration_curve

out_dir = __import__('pathlib').Path("/Users/zsp/pancreatitis_study/results")
figs_dir = out_dir / "figures"
figs_dir.mkdir(exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams.update({'figure.dpi': 150, 'savefig.dpi': 300, 'font.size': 11})

# ============================================================
# Load data
# ============================================================
print("Loading data...")
df = pd.read_csv(out_dir / "patient_features_clean.csv")
print(f"Shape: {df.shape}")
TARGET = 'OUTCOME_COMPOSITE'

exclude = ['PATIENT_ID'] + [c for c in df.columns if c.startswith('OUTCOME_') or c == 'TREAT_RESULT']
feature_cols = [c for c in df.columns if c not in exclude]
missing_pct = df[feature_cols].isnull().mean()
feature_cols = [c for c in feature_cols if missing_pct[c] <= 0.80]

X = df[feature_cols].values
y = df[TARGET].values

# Impute + scale + remove zero-variance
from sklearn.feature_selection import VarianceThreshold
X = SimpleImputer(strategy='median').fit_transform(X)
X = VarianceThreshold(threshold=1e-6).fit_transform(X)
X = StandardScaler().fit_transform(X)

print(f"X: {X.shape}, y pos rate: {y.mean():.3f}")

# ============================================================
# Final model with 5-fold CV
# ============================================================
print("\n" + "="*60)
print("  FINAL MODEL - LightGBM 5-fold CV")
print("="*60)

model = lgb.LGBMClassifier(
    n_estimators=400, max_depth=7, learning_rate=0.03,
    num_leaves=127, min_child_samples=20,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=0.1,
    class_weight='balanced',
    random_state=42, verbose=-1, n_jobs=-1
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_proba = cross_val_predict(model, X, y, cv=cv, method='predict_proba')[:, 1]
y_pred = (y_proba > 0.5).astype(int)

# Metrics
auc_val = roc_auc_score(y, y_proba)
auprc_val = average_precision_score(y, y_proba)
brier_val = brier_score_loss(y, y_proba)
f1_val = f1_score(y, y_pred)
sens_val = recall_score(y, y_pred)
spec_val = ((y_pred == 0) & (y == 0)).sum() / (y == 0).sum()

# Bootstrap CI (proper paired resampling)
rng = np.random.RandomState(42)
n = len(y)
boot_aucs = []
for _ in range(500):
    idx = rng.choice(n, n, replace=True)
    # Check if both classes are present
    if len(np.unique(y[idx])) < 2:
        continue
    boot_aucs.append(roc_auc_score(y[idx], y_proba[idx]))
ci_low, ci_high = np.percentile(boot_aucs, [2.5, 97.5])

# Comparison scores
bisap_auc = roc_auc_score(y, df['BISAP_SCORE'].fillna(0))
sirs_auc = roc_auc_score(y, df['SIRS_SCORE'].fillna(0))

print(f"  AUC: {auc_val:.4f} (95% CI: {ci_low:.4f}-{ci_high:.4f})")
print(f"  AUPRC: {auprc_val:.4f}")
print(f"  Brier: {brier_val:.4f}")
print(f"  F1: {f1_val:.4f}, Sens: {sens_val:.4f}, Spec: {spec_val:.4f}")
print(f"  BISAP AUC: {bisap_auc:.4f}")
print(f"  SIRS AUC: {sirs_auc:.4f}")
print(f"  ΔAUC vs BISAP: +{auc_val - bisap_auc:.4f}")

# ============================================================
# Figures
# ============================================================
print(f"\n{'='*60}")
print("  GENERATING FIGURES")
print("="*60)

# Fig 1: ROC
print("  Fig 1: ROC...")
fig, ax = plt.subplots(figsize=(7, 7))
fpr, tpr, _ = roc_curve(y, y_proba)
ax.plot(fpr, tpr, 'navy', lw=2.5, label=f'LightGBM (AUC={auc_val:.3f})')
ax.fill_between(fpr, tpr, alpha=0.1, color='navy')

for name, score, color in [('BISAP', df['BISAP_SCORE'].fillna(0), 'darkorange'),
                              ('SIRS', df['SIRS_SCORE'].fillna(0), 'darkred')]:
    try:
        auc_s = roc_auc_score(y, score)
        fpr_s, tpr_s, _ = roc_curve(y, score)
        ax.plot(fpr_s, tpr_s, '--', color=color, lw=1.5, label=f'{name} (AUC={auc_s:.3f})')
    except:
        pass

ax.plot([0, 1], [0, 1], 'k--', alpha=0.2)
ax.set_xlabel('1 - Specificity', fontsize=12)
ax.set_ylabel('Sensitivity', fontsize=12)
ax.set_title(f'ROC Curves for Adverse Outcome Prediction', fontsize=13)
ax.legend(loc='lower right', fontsize=10, frameon=True)
plt.tight_layout()
plt.savefig(figs_dir / "fig1_roc.png", dpi=300, bbox_inches='tight')
plt.close()

# Fig 2: Calibration
print("  Fig 2: Calibration...")
fig, ax = plt.subplots(figsize=(7, 7))
prob_true, prob_pred = calibration_curve(y, y_proba, n_bins=10)
ax.plot(prob_pred, prob_true, 'navy', lw=2.5, marker='o', markersize=6)
ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
ax.set_xlabel('Predicted Probability', fontsize=12)
ax.set_ylabel('Observed Proportion', fontsize=12)
ax.set_title(f'Calibration Curve (Brier={brier_val:.4f})', fontsize=13)
plt.tight_layout()
plt.savefig(figs_dir / "fig2_calibration.png", dpi=300, bbox_inches='tight')
plt.close()

# Fig 3: Decision Curve
print("  Fig 3: Decision curve...")
fig, ax = plt.subplots(figsize=(8, 6))
thresholds = np.linspace(0.01, 0.80, 100)
nb_model, nb_all = [], []
for t in thresholds:
    y_t = (y_proba >= t).astype(int)
    n = len(y)
    tp, fp = ((y_t==1)&(y==1)).sum(), ((y_t==1)&(y==0)).sum()
    nb_model.append(tp/n - (fp/n)*(t/(1-t)))
    nb_all.append(y.mean() - (1-y.mean())*(t/(1-t)))

ax.plot(thresholds, nb_model, 'navy', lw=2.5, label='LightGBM Model')
ax.plot(thresholds, nb_all, 'gray', ls='--', lw=1.5, label='Treat All')
ax.axhline(0, color='k', lw=1, label='Treat None')
ax.set_xlabel('Threshold Probability', fontsize=12)
ax.set_ylabel('Net Benefit', fontsize=12)
ax.set_title('Decision Curve Analysis', fontsize=13)
ax.legend(loc='upper right', fontsize=10)
plt.tight_layout()
plt.savefig(figs_dir / "fig3_decision_curve.png", dpi=300, bbox_inches='tight')
plt.close()

# Fig 4: SHAP (train on all data for SHAP)
print("  Fig 4: SHAP...")
try:
    import shap
    model.fit(X, y)
    explainer = shap.TreeExplainer(model)
    n_s = min(500, X.shape[0])
    shap_vals = explainer.shap_values(X[:n_s])
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    
    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_vals, X[:n_s], feature_names=feature_cols,
                     show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(figs_dir / "fig4_shap_summary.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Importance
    mean_shap = np.abs(shap_vals).mean(axis=0)
    top_n = 15
    top_idx = np.argsort(mean_shap)[-top_n:]
    
    # Clean names
    clean = []
    for f in [feature_cols[i] for i in top_idx]:
        f = f.replace('_FIRST','').replace('_MAX','').replace('_MIN','')
        f = f.replace('LAB_','').replace('MED_','').replace('IMG_','')
        f = f.replace('COMORB_','').replace('ETIOLOGY_','').replace('TEXT_','')
        clean.append(f.replace('_',' ').title())
    
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.Blues(0.3 + 0.7 * mean_shap[top_idx] / mean_shap[top_idx].max())
    ax.barh(range(top_n), mean_shap[top_idx], color=colors, edgecolor='navy', lw=0.5)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(clean)
    ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
    ax.set_title(f'Top {top_n} Predictive Features', fontsize=13)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(figs_dir / "fig5_shap_importance.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save SHAP data
    pd.DataFrame({'Feature': feature_cols[:len(mean_shap)], 'SHAP': mean_shap}
                ).sort_values('SHAP', ascending=False).to_csv(
                    out_dir / "shap_importance.csv", index=False)
    print("    SHAP done")
except Exception as e:
    print(f"    SHAP error: {e}")

# ============================================================
# Save results
# ============================================================
results = {
    'n_patients': len(y),
    'n_features': len(feature_cols),
    'n_positive': int(y.sum()),
    'positive_rate': round(float(y.mean()), 3),
    'auc': round(float(auc_val), 4),
    'auc_ci_low': round(float(ci_low), 4),
    'auc_ci_high': round(float(ci_high), 4),
    'auprc': round(float(auprc_val), 4),
    'brier': round(float(brier_val), 4),
    'f1': round(float(f1_val), 4),
    'sensitivity': round(float(sens_val), 4),
    'specificity': round(float(spec_val), 4),
    'bisap_auc': round(float(bisap_auc), 4),
    'sirs_auc': round(float(sirs_auc), 4),
    'delta_auc_bisap': round(float(auc_val - bisap_auc), 4),
}
with open(out_dir / "final_results.json", 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*60}")
print(f"  FINAL RESULTS")
print(f"{'='*60}")
for k, v in results.items():
    print(f"  {k}: {v}")
print(f"\nAll done! Outputs in {out_dir}")
