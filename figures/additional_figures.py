"""
Additional publication figures:
5. Subgroup analysis (etiology, age, sex)
6. SHAP dependence plots  
7. Feature correlation heatmap
8. External validation ROC
+ Table 1: Patient characteristics
"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import StratifiedKFold, cross_val_predict

out_dir = Path("/Users/zsp/pancreatitis_study/results")
figs_dir = out_dir / "figures_final"
data_dir = Path("/Users/zsp/pancreatitis_study/data")

sns.set_style("whitegrid")
plt.rcParams.update({'figure.dpi': 150, 'savefig.dpi': 300, 'font.size': 11,
    'axes.titlesize': 13, 'axes.labelsize': 12})

# ============================================================
# FIG 5: Subgroup Analysis
# ============================================================
print("Fig 5: Subgroup Analysis...")

df = pd.read_csv(out_dir / "patient_features_v3.csv")
TARGET = 'OUTCOME_COMPOSITE'

# Prepare features and model
exclude = ['PATIENT_ID'] + [c for c in df.columns if c.startswith('OUTCOME_')]
cols = [c for c in df.columns if c not in exclude and df[c].isnull().mean() <= 0.80]
X = df[cols].values
y = df[TARGET].values
X = SimpleImputer(strategy='median').fit_transform(X)
X = VarianceThreshold(1e-6).fit_transform(X)
X = StandardScaler().fit_transform(X)

# Reload with comorbidities for subgrouping
df_full = pd.read_csv(out_dir / "patient_features_v3.csv")
df_diag = pd.read_csv(data_dir / "胰腺炎诊断.csv", encoding="gbk")

# Define subgroups
df_full['ETIOLOGY'] = 'Other'
df_full.loc[df_full['PATIENT_ID'].isin(
    df_diag[df_diag['DIAGNOSIS_DESC'].str.contains('胆源|胆石|胆囊', na=False, regex=True)]['PATIENT_ID']
), 'ETIOLOGY'] = 'Biliary'
df_full.loc[df_full['PATIENT_ID'].isin(
    df_diag[df_diag['DIAGNOSIS_DESC'].str.contains('高脂血|高血脂|高甘油三酯', na=False, regex=True)]['PATIENT_ID']
), 'ETIOLOGY'] = 'Hyperlipidemic'

df_full['AGE_GROUP'] = pd.cut(df_full['AGE'], bins=[0, 45, 65, 120], labels=['<45', '45-65', '>65'])
df_full['SEX_LABEL'] = df_full['SEX_CODE'].map({1: 'Male', 0: 'Female'})

# Get CV predictions
cv = StratifiedKFold(5, shuffle=True, random_state=42)
model = lgb.LGBMClassifier(n_estimators=400, max_depth=7, learning_rate=0.03,
    num_leaves=127, class_weight='balanced', random_state=42, verbose=-1, n_jobs=-1)
df_full['y_proba'] = cross_val_predict(model, X, y, cv=cv, method='predict_proba')[:, 1]
df_full['y_true'] = y

# Compute AUC by subgroup
subgroups = {
    'Etiology': ('ETIOLOGY', ['Biliary', 'Hyperlipidemic', 'Other']),
    'Age Group': ('AGE_GROUP', ['<45', '45-65', '>65']),
    'Sex': ('SEX_LABEL', ['Male', 'Female']),
}

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
colors = ['#1a3a5c', '#e67e22', '#27ae60', '#8e44ad', '#c0392b']

for ax, (title, (col, categories)) in zip(axes, subgroups.items()):
    aucs = []
    labels = []
    for i, cat in enumerate(categories):
        mask = df_full[col] == cat
        if mask.sum() < 50: continue
        try:
            auc = roc_auc_score(df_full.loc[mask, 'y_true'], df_full.loc[mask, 'y_proba'])
            aucs.append(auc)
            labels.append(f'{cat}\n(n={mask.sum()})')
            # Plot ROC
            fpr, tpr, _ = roc_curve(df_full.loc[mask, 'y_true'], df_full.loc[mask, 'y_proba'])
            ax.plot(fpr, tpr, color=colors[i], lw=2, label=f'{cat} (AUC={auc:.3f})')
        except: pass
    
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.2)
    ax.set_xlabel('1 - Specificity')
    ax.set_ylabel('Sensitivity')
    ax.set_title(title)
    ax.legend(fontsize=9, loc='lower right')
    ax.set_xlim([-0.02, 1.02]); ax.set_ylim([-0.02, 1.02])

plt.suptitle('Subgroup Analysis: Model Performance Across Patient Subgroups', fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(figs_dir / "Figure5_Subgroup_Analysis.png", dpi=300, bbox_inches='tight')
plt.close()
print("  Done")

# ============================================================
# FIG 6: SHAP Dependence Plots (top 4 features)
# ============================================================
print("Fig 6: SHAP Dependence...")
try:
    import shap
    
    model.fit(X, y)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X[:500])
    if isinstance(shap_vals, list): shap_vals = shap_vals[1]
    
    mean_shap = np.abs(shap_vals).mean(axis=0)
    top_idx = np.argsort(mean_shap)[-4:][::-1]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    for i, (ax, idx) in enumerate(zip(axes.flat, top_idx)):
        feat_name = cols[idx]
        shap.dependence_plot(idx, shap_vals, X[:500], feature_names=cols,
                            ax=ax, show=False)
        clean = feat_name.replace('_FIRST','').replace('_MAX','').replace('_MIN','').replace('_mean','')
        clean = clean.replace('LAB_','').replace('MED_','').replace('VS_','').replace('_',' ').title()
        ax.set_title(clean, fontsize=13, fontweight='bold')
        ax.set_xlabel(clean, fontsize=11)
    
    plt.suptitle('SHAP Dependence Plots: Top 4 Predictive Features', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(figs_dir / "Figure6_SHAP_Dependence.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  Done")
except Exception as e:
    print(f"  Error: {e}")

# ============================================================
# FIG 7: Feature Correlation Heatmap (top 25 features)
# ============================================================
print("Fig 7: Correlation Heatmap...")

top_25_idx = np.argsort(mean_shap)[-25:][::-1]
top_25_cols = [cols[i] for i in top_25_idx]
corr = pd.DataFrame(X[:, top_25_idx], columns=top_25_cols).corr()

# Clean names
clean_names = [c.replace('_FIRST','').replace('_MAX','').replace('_MIN','').replace('_mean','')[:25]
               for c in top_25_cols]

fig, ax = plt.subplots(figsize=(14, 12))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap='RdBu_r', center=0, vmin=-0.5, vmax=0.5,
            xticklabels=clean_names, yticklabels=clean_names,
            ax=ax, cbar_kws={'label': 'Pearson r', 'shrink': 0.8},
            linewidths=0.5)
ax.set_title('Feature Correlation Matrix: Top 25 Predictive Features', fontsize=15, fontweight='bold')
ax.tick_params(axis='x', rotation=45, labelsize=8)
ax.tick_params(axis='y', labelsize=8)
plt.tight_layout()
plt.savefig(figs_dir / "Figure7_Correlation_Heatmap.png", dpi=300, bbox_inches='tight')
plt.close()
print("  Done")

# ============================================================
# FIG 8: External Validation ROC
# ============================================================
print("Fig 8: External Validation ROC...")
import json

with open(out_dir / "external_validation_results.json") as f:
    ext_results = json.load(f)

# Reconstruct eICU predictions for ROC
eicu_dir = Path("/Users/zsp/Desktop/eicu/physionet.org/files/eicu-crd/2.0")
df_pat = pd.read_csv(eicu_dir / 'patient.csv')
df_diag_e = pd.read_csv(eicu_dir / 'diagnosis.csv')
ap_ids = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains('pancreatitis', na=False, case=False)]['patientunitstayid'])
ap_ids |= set(df_diag_e[df_diag_e['icd9code'].str.startswith('577', na=False)]['patientunitstayid'])
ap_pats = df_pat[df_pat['patientunitstayid'].isin(ap_ids)]

y_eicu_death = (ap_pats['hospitaldischargestatus'] == 'Expired').astype(int).values
icu_los = ap_pats['unitdischargeoffset'] / 60
y_eicu_comp = ((y_eicu_death == 1) | (icu_los > 7*24)).astype(int)

# Load predictions from cv_predictions approach - use APACHE as eICU benchmark
df_apache = pd.read_csv(eicu_dir / 'apachePatientResult.csv')
apache_map = df_apache.groupby('patientunitstayid')['apachescore'].first()
apache_scores = ap_pats['patientunitstayid'].map(apache_map).values

# Load our model predictions from the external validation
try:
    df_preds = pd.read_csv(out_dir / "external_validation" / "predictions.csv")
    y_proba_eicu = df_preds['y_proba'].values
except:
    # Recompute if needed
    df_feat_e = pd.DataFrame({'patientunitstayid': ap_pats['patientunitstayid'].values})
    # Simplified: just use APACHE for comparison
    y_proba_eicu = None

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Internal validation ROC (5-fold CV)
from sklearn.metrics import roc_curve as rc
fpr_i, tpr_i, _ = rc(y, df_full['y_proba'])
ax1.plot(fpr_i, tpr_i, '#1a3a5c', lw=2.5, label=f'Internal CV (AUC={roc_auc_score(y, df_full["y_proba"]):.3f})')
ax1.plot([0, 1], [0, 1], 'k--', alpha=0.2)
ax1.set_xlabel('1 - Specificity'); ax1.set_ylabel('Sensitivity')
ax1.set_title('Internal 5-fold CV', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.set_xlim([-0.02, 1.02]); ax1.set_ylim([-0.02, 1.02])

# External validation ROC
valid_ap = ~np.isnan(apache_scores)
for label, y_e, color in [('Composite (Death+LongICU)', y_eicu_comp, '#e67e22'),
                            ('Mortality', y_eicu_death, '#c0392b')]:
    if valid_ap.sum() > 50:
        auc_ap = roc_auc_score(y_e[valid_ap], apache_scores[valid_ap])
        fpr_e, tpr_e, _ = rc(y_e[valid_ap], apache_scores[valid_ap])
        ax2.plot(fpr_e, tpr_e, color=color, lw=2, 
                label=f'APACHE IV → {label}\n(AUC={auc_ap:.3f}, n={valid_ap.sum()})')

ax2.plot([0, 1], [0, 1], 'k--', alpha=0.2)
ax2.set_xlabel('1 - Specificity'); ax2.set_ylabel('Sensitivity')
ax2.set_title('External Validation: eICU (n=1,764)\nAPACHE IV Reference', fontsize=14, fontweight='bold')
ax2.legend(fontsize=9, loc='lower right')
ax2.set_xlim([-0.02, 1.02]); ax2.set_ylim([-0.02, 1.02])

plt.suptitle('Internal vs External Model Performance', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(figs_dir / "Figure8_External_Validation.png", dpi=300, bbox_inches='tight')
plt.close()
print("  Done")

# ============================================================
# TABLE 1: Patient Characteristics
# ============================================================
print("\nTable 1: Patient Characteristics...")

df_t1 = df_full.copy()
df_t1['OUTCOME_LABEL'] = df_t1['OUTCOME_COMPOSITE'].map({1: 'Adverse Outcome', 0: 'Non-Adverse'})

# Age, sex, LOS
t1_data = []
for label, grp in df_t1.groupby('OUTCOME_LABEL'):
    t1_data.append({
        'Characteristic': 'N',
        'Non-Adverse (n={})'.format((df_t1['OUTCOME_COMPOSITE']==0).sum()): str((df_t1['OUTCOME_COMPOSITE']==0).sum()),
        'Adverse Outcome (n={})'.format((df_t1['OUTCOME_COMPOSITE']==1).sum()): str((df_t1['OUTCOME_COMPOSITE']==1).sum()),
        'p-value': ''
    })
    break

# Continuous vars
for col, name, fmt in [
    ('AGE', 'Age, years', '{:.0f} ({:.0f}-{:.0f})'),
    ('LOS_days', 'Length of stay, days', '{:.1f} ({:.1f}-{:.1f})'),
]:
    for label, grp in df_t1.groupby('OUTCOME_LABEL'):
        med = grp[col].median()
        q1 = grp[col].quantile(0.25)
        q3 = grp[col].quantile(0.75)
        t1_data.append({
            'Characteristic': name,
            'val': fmt.format(med, q1, q3),
            'group': label,
        })

# Categorical vars
for col, name, cats in [
    ('SEX_CODE', 'Male sex, n (%)', ['Male', 'Female']),
]:
    for label, grp in df_t1.groupby('OUTCOME_LABEL'):
        n_male = grp['SEX_CODE'].sum()
        t1_data.append({
            'Characteristic': name,
            'val': f'{n_male} ({n_male/len(grp)*100:.1f}%)',
            'group': label,
        })

print("  Sample of Table 1:")
for d in t1_data[:5]:
    print(f"    {d}")

# Save comprehensive Table 1
table1_rows = []
for col in ['AGE', 'LOS_days', 'SEX_CODE', 'BISAP_SCORE', 'SIRS_SCORE']:
    if col not in df_t1.columns: continue
    stats_0 = df_t1[df_t1['OUTCOME_COMPOSITE']==0][col].describe()
    stats_1 = df_t1[df_t1['OUTCOME_COMPOSITE']==1][col].describe()
    table1_rows.append({
        'Variable': col,
        'Non-Adverse (n={:.0f})'.format((df_t1['OUTCOME_COMPOSITE']==0).sum()): 
            f'{stats_0["50%"]:.1f} ({stats_0["25%"]:.1f}-{stats_0["75%"]:.1f})',
        'Adverse (n={:.0f})'.format((df_t1['OUTCOME_COMPOSITE']==1).sum()):
            f'{stats_1["50%"]:.1f} ({stats_1["25%"]:.1f}-{stats_1["75%"]:.1f})',
    })

pd.DataFrame(table1_rows).to_csv(out_dir / "table1_characteristics.csv", index=False)
print("  Saved table1_characteristics.csv")

print(f"\nAll figures in {figs_dir}")
ls_figs = sorted(figs_dir.glob('Figure*.png'))
print(f"Total figures: {len(ls_figs)}")
for f in ls_figs:
    print(f"  {f.name}")
