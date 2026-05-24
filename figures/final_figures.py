"""
FINAL FIGURES - Publication quality
"""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.calibration import calibration_curve

out_dir = Path("/Users/zsp/pancreatitis_study/results")
figs_dir = out_dir / "figures_final"
figs_dir.mkdir(exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 300, 'font.size': 12,
    'axes.titlesize': 14, 'axes.labelsize': 13, 'font.family': 'sans-serif',
})

# Load predictions
df = pd.read_csv(out_dir / "cv_predictions.csv")
y = df['y_true'].values
y_lgb = df['y_proba_lgb'].values
y_ens = df['y_proba_ens'].values

# Load baseline scores
df_pat = pd.read_csv(out_dir / "patient_features_v3.csv")
bisap = df_pat['BISAP_SCORE'].fillna(0).values
sirs = df_pat['SIRS_SCORE'].fillna(0).values

# ============================================================
# FIG 1: ROC Curves
# ============================================================
print("Fig 1: ROC...")
fig, ax = plt.subplots(figsize=(8, 8))

for label, yp, color, ls in [
    ('Ensemble Model', y_ens, '#1a3a5c', '-'),
    ('LightGBM', y_lgb, '#2d6da4', '--'),
    ('BISAP Score', bisap, '#e67e22', ':'),
    ('SIRS Score', sirs, '#c0392b', ':'),
]:
    fpr, tpr, _ = roc_curve(y, yp)
    auc = roc_auc_score(y, yp)
    ax.plot(fpr, tpr, color=color, ls=ls, lw=2.5, label=f'{label} (AUC={auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', alpha=0.15, lw=1)
ax.fill_between([0, 1], [0, 0], [0, 1], alpha=0.03, color='#1a3a5c')
ax.set_xlabel('1 - Specificity', fontsize=14)
ax.set_ylabel('Sensitivity', fontsize=14)
ax.set_title('ROC Curves for Adverse Outcome Prediction', fontsize=16, fontweight='bold')
ax.legend(loc='lower right', fontsize=11, frameon=True, framealpha=0.9)
ax.set_xlim([-0.02, 1.02]); ax.set_ylim([-0.02, 1.02])
plt.tight_layout()
plt.savefig(figs_dir / "Figure1_ROC.png", dpi=300, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 2: Calibration + PR Curve (2-panel)
# ============================================================
print("Fig 2: Calibration + PR...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Calibration
prob_true, prob_pred = calibration_curve(y, y_ens, n_bins=10)
ax1.plot(prob_pred, prob_true, 'o-', color='#1a3a5c', lw=2.5, markersize=8, label='Ensemble')
ax1.plot([0, 1], [0, 1], 'k--', alpha=0.3, lw=1.5, label='Perfect')
ax1.set_xlabel('Predicted Probability', fontsize=13)
ax1.set_ylabel('Observed Proportion', fontsize=13)
ax1.set_title('Calibration Curve', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)

# PR
p, r, _ = precision_recall_curve(y, y_ens)
ax2.plot(r, p, color='#1a3a5c', lw=2.5, label=f'Ensemble (AUPRC={average_precision_score(y, y_ens):.3f})')
ax2.axhline(y=y.mean(), color='gray', ls='--', alpha=0.5, lw=1.5, label=f'Baseline ({y.mean():.3f})')
ax2.set_xlabel('Recall (Sensitivity)', fontsize=13)
ax2.set_ylabel('Precision', fontsize=13)
ax2.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
ax2.legend(fontsize=11)

plt.tight_layout()
plt.savefig(figs_dir / "Figure2_Calibration_PR.png", dpi=300, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 3: Decision Curve
# ============================================================
print("Fig 3: Decision Curve...")
fig, ax = plt.subplots(figsize=(8, 6))

thresholds = np.linspace(0.01, 0.80, 100)
nb_model = []; nb_all = []
for t in thresholds:
    y_t = (y_ens >= t).astype(int)
    n = len(y)
    tp, fp = ((y_t==1)&(y==1)).sum(), ((y_t==1)&(y==0)).sum()
    nb_model.append(tp/n - (fp/n)*(t/(1-t)))
    nb_all.append(y.mean() - (1-y.mean())*(t/(1-t)))

ax.plot(thresholds, nb_model, color='#1a3a5c', lw=2.5, label='Ensemble Model')
ax.plot(thresholds, nb_all, color='gray', ls='--', lw=1.5, label='Treat All')
ax.axhline(0, color='black', lw=1, ls='-', label='Treat None')
ax.set_xlabel('Threshold Probability', fontsize=14)
ax.set_ylabel('Net Benefit', fontsize=14)
ax.set_title('Decision Curve Analysis', fontsize=16, fontweight='bold')
ax.legend(loc='upper right', fontsize=11)
ax.set_xlim([0, 0.75])
plt.tight_layout()
plt.savefig(figs_dir / "Figure3_DCA.png", dpi=300, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 4: SHAP (from v3 features)
# ============================================================
print("Fig 4: SHAP...")
try:
    import shap
    import lightgbm as lgb
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.feature_selection import VarianceThreshold
    
    # Load features
    df_feat = pd.read_csv(out_dir / "patient_features_v3.csv")
    exclude = ['PATIENT_ID'] + [c for c in df_feat.columns if c.startswith('OUTCOME_')]
    feat_cols = [c for c in df_feat.columns if c not in exclude]
    feat_cols = [c for c in feat_cols if df_feat[c].isnull().mean() <= 0.80]
    
    X_full = df_feat[feat_cols].values
    X_full = SimpleImputer(strategy='median').fit_transform(X_full)
    X_full = VarianceThreshold(1e-6).fit_transform(X_full)
    X_full = StandardScaler().fit_transform(X_full)
    
    # Train best model on all data
    with open(out_dir / "best_params.json") as f:
        bp = json.load(f)['lightgbm']
    bp.update({'class_weight': 'balanced', 'random_state': 42, 'verbose': -1, 'n_jobs': -1})
    model = lgb.LGBMClassifier(**bp)
    model.fit(X_full, y)
    
    explainer = shap.TreeExplainer(model)
    n_s = min(500, X_full.shape[0])
    shap_vals = explainer.shap_values(X_full[:n_s])
    if isinstance(shap_vals, list): shap_vals = shap_vals[1]
    
    # Summary
    fig = plt.figure(figsize=(11, 9))
    shap.summary_plot(shap_vals, X_full[:n_s], feature_names=feat_cols, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(figs_dir / "Figure4_SHAP.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print("  SHAP complete")
except Exception as e:
    print(f"  SHAP error: {e}")

print(f"\nAll figures saved to {figs_dir}")
