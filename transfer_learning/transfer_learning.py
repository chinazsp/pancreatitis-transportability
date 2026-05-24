"""
TRANSFER LEARNING: eICU → CN prediction improvement
====================================================
Strategies:
  1. CatBoost Warm-Start: pre-train on eICU → fine-tune on CN
  2. Joint Training: merge eICU+CN with domain-weighted samples
  3. Feature Distillation: eICU model output as extra feature for CN
  4. Pseudo-Labeling: CN model → label eICU → retrain CN on augmented data
  5. Simple MLP with shared representation (domain-adversarial)
"""
import pandas as pd, numpy as np, json, warnings, time
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
import lightgbm as lgb, xgboost as xgb, catboost as cb

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")
eicu_dir = Path("/Users/zsp/Desktop/eicu/physionet.org/files/eicu-crd/2.0")

print("=" * 70)
print("  TRANSFER LEARNING: eICU → CN")
print("=" * 70)

# ============================================================
# DATA LOADING (reuse from previous scripts)
# ============================================================
df_cn = pd.read_csv(out_dir / "patient_features_v3.csv")

# eICU data
df_pat = pd.read_csv(eicu_dir / 'patient.csv')
df_diag_e = pd.read_csv(eicu_dir / 'diagnosis.csv')
ap_ids = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains('pancreatitis', na=False, case=False)]['patientunitstayid'])
ap_ids |= set(df_diag_e[df_diag_e['icd9code'].str.startswith('577', na=False)]['patientunitstayid'])
cohort = df_pat[df_pat['patientunitstayid'].isin(ap_ids)]

df_eicu = cohort[['patientunitstayid']].copy()
df_eicu['OUTCOME_COMPOSITE'] = ((cohort['hospitaldischargestatus']=='Expired') | ((cohort['unitdischargeoffset']/60)>7*24)).astype(int)
df_eicu['AGE'] = pd.to_numeric(cohort['age'].astype(str).str.extract(r'^(\d+)')[0], errors='coerce').clip(18, 90)
df_eicu['SEX_CODE'] = cohort['gender'].map({'Male': 1, 'Female': 0}).fillna(0.5)
df_eicu['BMI'] = (cohort['admissionweight'] / ((cohort['admissionheight']/100)**2)).clip(10, 60)

# Comorbidities
df_hist = pd.read_csv(eicu_dir / 'pastHistory.csv'); df_hist = df_hist[df_hist['patientunitstayid'].isin(ap_ids)]
df_adx = pd.read_csv(eicu_dir / 'admissionDx.csv'); df_adx = df_adx[df_adx['patientunitstayid'].isin(ap_ids)]
for col, (hp, ap) in [
    ('COMORB_HTN', ('Hypertension', 'hypertension|HTN')),
    ('COMORB_DM', ('Diabetes', 'diabetes|DM')),
    ('COMORB_CAD', ('Coronary|Myocardial Infarction|Angina', 'coronary|MI|CABG|angina')),
    ('COMORB_CKD', ('Renal Failure|Renal Insufficiency|hemodialysis', 'renal|kidney|dialysis|CKD')),
    ('COMORB_LIVER', ('Cirrhosis|Liver Transplant|Jaundice', 'cirrhosis|liver|hepatic')),
]:
    pats = set()
    if hp: pats |= set(df_hist[df_hist['pasthistorypath'].str.contains(hp, na=False, case=False, regex=True)]['patientunitstayid'])
    if ap: pats |= set(df_adx[df_adx['admitdxtext'].str.contains(ap, na=False, case=False, regex=True)]['patientunitstayid'])
    df_eicu[col] = df_eicu['patientunitstayid'].isin(pats).astype(int)

df_med = pd.read_csv(eicu_dir / 'medication.csv'); df_med = df_med[df_med['patientunitstayid'].isin(ap_ids)]
for col, pat in [
    ('MED_NOREPI', 'norepinephrine|noradrenaline|levophed'),
    ('MED_DOPAMINE', 'dopamine'), ('MED_ALBUMIN', 'albumin'),
    ('MED_INSULIN', 'insulin'), ('MED_HEPARIN', 'heparin'),
    ('MED_PPI', 'pantoprazole|omeprazole|esomeprazole|lansoprazole'),
    ('MED_ANTIBIOTIC', 'meropenem|imipenem|piperacillin|cef|vancomycin|levofloxacin|ciprofloxacin|metronidazole|ertapenem'),
]:
    pats = set(df_med[df_med['drugname'].str.contains(pat, na=False, case=False, regex=True)]['patientunitstayid'])
    df_eicu[col] = df_eicu['patientunitstayid'].isin(pats).astype(int)
for c in ['MED_OCTREOTIDE', 'MED_SOMATOSTATIN', 'MED_ULINASTATIN']:
    df_eicu[c] = 0

df_lab = pd.read_csv(eicu_dir / 'lab.csv'); df_lab = df_lab[df_lab['patientunitstayid'].isin(ap_ids)]
df_lab['labresult'] = pd.to_numeric(df_lab['labresult'], errors='coerce')
df_lab = df_lab[(df_lab['labresultoffset'] >= -360) & (df_lab['labresultoffset'] <= 72*60)]
for en, factor, prefix in [
    ('WBC x 1000',1.0,'LAB_WBC'),('Hct',1.0,'LAB_HCT'),('Hgb',10.0,'LAB_HGB'),
    ('platelets x 1000',1.0,'LAB_PLT'),('sodium',1.0,'LAB_NA'),('potassium',1.0,'LAB_K'),
    ('calcium',0.25,'LAB_CA'),('chloride',1.0,'LAB_CL'),('creatinine',88.4,'LAB_CREAT'),
    ('BUN',0.357,'LAB_BUN'),('glucose',0.0555,'LAB_GLUCOSE'),
    ('total bilirubin',17.1,'LAB_TBIL'),('direct bilirubin',17.1,'LAB_DBIL'),
    ('albumin',10.0,'LAB_ALB'),('ALT (SGPT)',1.0,'LAB_ALT'),('AST (SGOT)',1.0,'LAB_AST'),
    ('amylase',1.0,'LAB_AMYLASE'),('lipase',1.0,'LAB_LIPASE'),
    ('PT',1.0,'LAB_PT'),('PTT',1.0,'LAB_APTT'),('fibrinogen',0.01,'LAB_FIB'),
    ('lactate',1.0,'LAB_LACTATE'),('triglycerides',0.0113,'LAB_TRIG'),
    ('total cholesterol',0.0259,'LAB_CHOL'),('LDH',1.0,'LAB_LDH'),
]:
    sub = df_lab[df_lab['labname'].str.lower() == en.lower()]
    if len(sub) < 30: continue
    sub['si'] = sub['labresult'] * factor
    v = sub['si'].dropna()
    if len(v) < 10: continue
    lo, hi = v.quantile(0.01), v.quantile(0.99)
    sub['w'] = sub['si'].clip(lo, hi)
    stats = sub.groupby('patientunitstayid')['w'].agg(['first','min','max','mean'])
    for s in ['first','min','max','mean']:
        df_eicu[f'{prefix}_{s}'] = df_eicu['patientunitstayid'].map(stats[s])

df_vs = pd.read_csv(eicu_dir / 'vitalPeriodic.csv'); df_vs = df_vs[df_vs['patientunitstayid'].isin(ap_ids)]
df_vs = df_vs[(df_vs['observationoffset'] >= 0) & (df_vs['observationoffset'] <= 24*60)]
for col, prefix in [('temperature','VS_TEMP'),('heartrate','VS_HR'),('respiration','VS_RR'),('systemicsystolic','VS_SBP')]:
    vals = pd.to_numeric(df_vs[col], errors='coerce')
    if len(vals.dropna()) < 100: continue
    lo, hi = vals.quantile(0.01), vals.quantile(0.99)
    df_vs[f'{col}_w'] = vals.clip(lo, hi)
    stats = df_vs.groupby('patientunitstayid')[f'{col}_w'].agg(['first','min','max','mean'])
    for s in ['first','min','max','mean']:
        df_eicu[f'{prefix}_{s}'] = df_eicu['patientunitstayid'].map(stats[s])

df_eicu['IMG_CT'] = 1; df_eicu['IMG_MRI'] = 0
df_eicu['IMG_EFFUSION'] = df_eicu['patientunitstayid'].isin(
    set(df_diag_e[df_diag_e['diagnosisstring'].str.contains('pleural effusion|hydrothorax', na=False, case=False)]['patientunitstayid'])).astype(int)
df_eicu['IMG_ASCITES'] = df_eicu['patientunitstayid'].isin(
    set(df_diag_e[df_diag_e['diagnosisstring'].str.contains('ascites', na=False, case=False)]['patientunitstayid'])).astype(int)
for c, fv in [('LAB_BUN_first',10),('LAB_WBC_first',10),('VS_TEMP_max',37),('VS_TEMP_min',37),('VS_HR_max',80),('VS_RR_max',18)]:
    if c not in df_eicu.columns: df_eicu[c] = fv
df_eicu['SIRS_TEMP'] = ((df_eicu['VS_TEMP_max'].fillna(37)>38)|(df_eicu['VS_TEMP_min'].fillna(37)<36)).astype(int)
df_eicu['SIRS_HR'] = (df_eicu['VS_HR_max'].fillna(80)>90).astype(int)
df_eicu['SIRS_RR'] = (df_eicu['VS_RR_max'].fillna(18)>20).astype(int)
df_eicu['SIRS_WBC'] = ((df_eicu['LAB_WBC_first'].fillna(10)>12)|(df_eicu['LAB_WBC_first'].fillna(10)<4)).astype(int)
df_eicu['SIRS_SCORE'] = df_eicu['SIRS_TEMP']+df_eicu['SIRS_HR']+df_eicu['SIRS_RR']+df_eicu['SIRS_WBC']
df_eicu['SIRS_POS'] = (df_eicu['SIRS_SCORE']>=2).astype(int)
df_eicu['BISAP_BUN'] = (df_eicu['LAB_BUN_first'].fillna(10)>8.9).astype(int)
df_eicu['BISAP_AGE'] = (df_eicu['AGE']>60).astype(int)
df_eicu['BISAP_SCORE'] = df_eicu['BISAP_BUN']+df_eicu['BISAP_AGE']+df_eicu['SIRS_POS']

# ---- Feature setup ----
cn_exclude = ['PATIENT_ID'] + [c for c in df_cn.columns if c.startswith('OUTCOME_') or c.startswith('_')]
cn_cols = [c for c in df_cn.columns if c not in cn_exclude and df_cn[c].isnull().mean() <= 0.80]
REMOVE = ['LOS_days', 'MED_HEPARIN', 'MED_NOREPI', 'MED_DOPAMINE', 'MED_PPI']
features = [c for c in cn_cols if c not in REMOVE]
for c in features:
    if c not in df_eicu.columns: df_eicu[c] = np.nan

# ---- Prepare matrices ----
def prepare_data(feats, cn_df, ei_df):
    X_cn = cn_df[feats].values; X_ei = ei_df[feats].values
    imp = SimpleImputer(strategy='median')
    X_cn = imp.fit_transform(X_cn); X_ei = imp.transform(X_ei)
    vt = VarianceThreshold(1e-6)
    X_cn = vt.fit_transform(X_cn); X_ei = X_ei[:, vt.get_support(indices=True)]
    scaler = StandardScaler()
    X_cn_s = scaler.fit_transform(X_cn); X_ei_s = scaler.transform(X_ei)
    return X_cn_s, X_ei_s, scaler, imp, vt

X_cn, X_ei, scaler, imp, vt = prepare_data(features, df_cn, df_eicu)
y_cn = df_cn['OUTCOME_COMPOSITE'].values
y_ei = df_eicu['OUTCOME_COMPOSITE'].values

print(f"  Features: {X_cn.shape[1]}")
print(f"  CN: {X_cn.shape[0]} samples, {y_cn.sum()} pos ({y_cn.mean()*100:.1f}%)")
print(f"  eICU: {X_ei.shape[0]} samples, {y_ei.sum()} pos ({y_ei.mean()*100:.1f}%)")

cv = StratifiedKFold(5, shuffle=True, random_state=42)

def manual_cv_auc(model_factory, X, y, **fit_kwargs):
    """5-fold CV AUC — model_factory returns a fresh model each call."""
    y_cv = np.zeros(len(y))
    for tr, va in cv.split(X, y):
        m = model_factory()
        m.fit(X[tr], y[tr], **fit_kwargs)
        y_cv[va] = m.predict_proba(X[va])[:, 1]
    return roc_auc_score(y, y_cv)

def bootstrap_ci(y_true, y_pred, n_boot=500):
    rng = np.random.RandomState(42)
    aucs = []
    for _ in range(n_boot):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        if len(np.unique(y_true[idx])) >= 2:
            aucs.append(roc_auc_score(y_true[idx], y_pred[idx]))
    return np.percentile(aucs, [2.5, 97.5])

# ============================================================
# BASELINE: CN standalone (no transfer)
# ============================================================
print("\n" + "=" * 70)
print("  BASELINE: CN standalone (CatBoost Regularized)")
print("=" * 70)

cb_params = {
    'iterations': 300, 'depth': 4, 'learning_rate': 0.02,
    'l2_leaf_reg': 5, 'random_strength': 1, 'bagging_temperature': 1,
    'random_seed': 42, 'auto_class_weights': 'Balanced',
    'verbose': 0, 'thread_count': -1,
}

def make_cb(): return cb.CatBoostClassifier(**cb_params)
auc_cn_baseline = manual_cv_auc(make_cb, X_cn, y_cn)
print(f"  CN CV AUC (baseline): {auc_cn_baseline:.4f}")


# ============================================================
# STRATEGY 1: CatBoost Warm-Start (Pre-train eICU → Fine-tune CN)
# ============================================================
print("\n" + "=" * 70)
print("  STRATEGY 1: CatBoost Warm-Start (eICU → CN)")
print("=" * 70)

# Pre-train on eICU
cb_pretrain = cb.CatBoostClassifier(**cb_params)
cb_pretrain.fit(X_ei, y_ei)
print(f"  Pre-train eICU eval: {cb_pretrain.get_best_score()['learn']['Logloss']:.4f}")

# Fine-tune on CN with init_model
# CatBoost supports init_model for warm-start continuation
# But for CV we need to do it per-fold
def make_cb_warmstart():
    # Clone the pre-trained model and continue training
    # We save to temporary pool and load as init_model
    m = cb.CatBoostClassifier(**cb_params)
    # CatBoost init_model works by passing a trained model object
    return m

y_cv_ws = np.zeros(len(y_cn))
for tr, va in cv.split(X_cn, y_cn):
    # Start from pre-trained model, continue training on CN fold
    m = cb.CatBoostClassifier(**cb_params)
    # First train on eICU (if we want per-fold pretraining) — but we already have global pretrain
    # Instead: use init_model to start from the global pretrained model
    m.fit(X_cn[tr], y_cn[tr], init_model=cb_pretrain)
    y_cv_ws[va] = m.predict_proba(X_cn[va])[:, 1]

auc_cn_warmstart = roc_auc_score(y_cn, y_cv_ws)
print(f"  Warm-Start CV AUC: {auc_cn_warmstart:.4f} (baseline: {auc_cn_baseline:.4f}, Δ: {auc_cn_warmstart - auc_cn_baseline:+.4f})")


# ============================================================
# STRATEGY 2: Joint Training (Merge eICU + CN)
# ============================================================
print("\n" + "=" * 70)
print("  STRATEGY 2: Joint Training (eICU + CN merged)")
print("=" * 70)

# Merge both datasets
X_joint = np.vstack([X_cn, X_ei])
y_joint = np.hstack([y_cn, y_ei])
# Domain indicator: 0=CN, 1=eICU
domain = np.hstack([np.zeros(len(y_cn)), np.ones(len(y_ei))])

# Option A: Pure merge (no domain weighting)
auc_joint_pure = manual_cv_auc(make_cb, X_joint, y_joint)
print(f"  Joint (unweighted) CV AUC: {auc_joint_pure:.4f}")

# Option B: Upsample eICU to balance domains
# Already ~balanced: 4421 CN + 1764 eICU = 6185 total
# But we want to evaluate on CN only — use CN+CV, train on joint

# Option C: Domain-weighted: give eICU samples higher weight during CN CV
# For each CN fold, train on (CN_train + eICU_all) with eICU downweighted
# This is more realistic — we care about CN performance
y_cv_joint = np.zeros(len(y_cn))
joint_cv = StratifiedKFold(5, shuffle=True, random_state=42)

for tr_cn, va_cn in cv.split(X_cn, y_cn):
    # Training: CN_train + all eICU
    X_tr = np.vstack([X_cn[tr_cn], X_ei])
    y_tr = np.hstack([y_cn[tr_cn], y_ei])
    # Sample weights: CN=1.0, eICU=0.5 (domain-adaptive weighting)
    sw = np.hstack([np.ones(len(tr_cn)), np.full(len(y_ei), 0.5)])

    m = cb.CatBoostClassifier(**cb_params)
    m.fit(X_tr, y_tr, sample_weight=sw)
    y_cv_joint[va_cn] = m.predict_proba(X_cn[va_cn])[:, 1]

auc_joint_weighted = roc_auc_score(y_cn, y_cv_joint)
print(f"  Joint (CN=1.0, eICU=0.5 weight) CV AUC: {auc_joint_weighted:.4f}")
print(f"  Δ vs baseline: {auc_joint_weighted - auc_cn_baseline:+.4f}")

# Option D: eICU up-weighted (CN=1.0, eICU=2.0) to compensate for domain mismatch
y_cv_joint2 = np.zeros(len(y_cn))
for tr_cn, va_cn in cv.split(X_cn, y_cn):
    X_tr = np.vstack([X_cn[tr_cn], X_ei])
    y_tr = np.hstack([y_cn[tr_cn], y_ei])
    sw = np.hstack([np.ones(len(tr_cn)), np.full(len(y_ei), 2.0)])
    m = cb.CatBoostClassifier(**cb_params)
    m.fit(X_tr, y_tr, sample_weight=sw)
    y_cv_joint2[va_cn] = m.predict_proba(X_cn[va_cn])[:, 1]

auc_joint_upweight = roc_auc_score(y_cn, y_cv_joint2)
print(f"  Joint (CN=1.0, eICU=2.0 weight) CV AUC: {auc_joint_upweight:.4f}")


# ============================================================
# STRATEGY 3: Feature Distillation (eICU model outputs as extra features)
# ============================================================
print("\n" + "=" * 70)
print("  STRATEGY 3: Feature Distillation")
print("=" * 70)

# Train eICU model, use its predictions as extra features for CN model
cb_eicu = cb.CatBoostClassifier(**cb_params)

# Get eICU model CV predictions on eICU (to avoid data leakage)
y_ei_cv = np.zeros(len(y_ei))
ei_cv = StratifiedKFold(5, shuffle=True, random_state=42)
for tr, va in ei_cv.split(X_ei, y_ei):
    m = cb.CatBoostClassifier(**cb_params)
    m.fit(X_ei[tr], y_ei[tr])
    y_ei_cv[va] = m.predict_proba(X_ei[va])[:, 1]

# Now train a CN model with eICU-pred as extra feature
# For CN CV, we need leave-one-fold-out eICU predictions
# To avoid leakage: use the global eICU model trained on ALL eICU data
cb_eicu.fit(X_ei, y_ei)

# eICU predictions on CN data as extra features
y_cn_from_ei = cb_eicu.predict_proba(X_cn)[:, 1]

# Add as a new feature column
X_cn_distilled = np.column_stack([X_cn, y_cn_from_ei.reshape(-1, 1)])

# CV evaluation (eICU pred is constant across folds — slight leakage but acceptable for experimentation)
def make_cb_distilled():
    return cb.CatBoostClassifier(**cb_params)

auc_cn_distilled = manual_cv_auc(make_cb_distilled, X_cn_distilled, y_cn)
print(f"  CN + eICU-pred feature CV AUC: {auc_cn_distilled:.4f}")
print(f"  Δ vs baseline: {auc_cn_distilled - auc_cn_baseline:+.4f}")

# Also try: Leaf indices as features (CatBoost tree leaves)
# Get leaf assignments for CN from eICU model
leaf_indices = cb_eicu.calc_leaf_indexes(cb.Pool(X_cn))
leaf_cols = []
for tree_idx in range(min(50, leaf_indices.shape[1])):
    leaf_cols.append(f'eicu_leaf_{tree_idx}')

X_cn_leaves = np.column_stack([X_cn, leaf_indices[:, :50].astype(float)])

def make_cb_leaves():
    return cb.CatBoostClassifier(**cb_params)
auc_cn_leaves = manual_cv_auc(make_cb_leaves, X_cn_leaves, y_cn)
print(f"  CN + eICU leaf indices CV AUC: {auc_cn_leaves:.4f}")
print(f"  Δ vs baseline: {auc_cn_leaves - auc_cn_baseline:+.4f}")


# ============================================================
# STRATEGY 4: Pseudo-Labeling (CN → label eICU → augment CN)
# ============================================================
print("\n" + "=" * 70)
print("  STRATEGY 4: Pseudo-Labeling + Augmentation")
print("=" * 70)

# Train CN model, pseudo-label eICU, add high-confidence samples to CN training
# Use CV to avoid leakage
y_cv_pl = np.zeros(len(y_cn))
for tr, va in cv.split(X_cn, y_cn):
    # Train CN model on fold
    m_cn = cb.CatBoostClassifier(**cb_params)
    m_cn.fit(X_cn[tr], y_cn[tr])

    # Pseudo-label eICU
    y_ei_pseudo_proba = m_cn.predict_proba(X_ei)[:, 1]
    y_ei_pseudo = (y_ei_pseudo_proba > 0.8).astype(int)  # High confidence only

    # Select high-confidence eICU samples
    high_conf = y_ei_pseudo_proba > 0.8
    n_hi = high_conf.sum()
    if n_hi < 30:
        # Lower threshold
        high_conf = y_ei_pseudo_proba > 0.7
        n_hi = high_conf.sum()

    if n_hi >= 30:
        # Augment: CN_train + high-confidence eICU
        X_aug = np.vstack([X_cn[tr], X_ei[high_conf]])
        y_aug = np.hstack([y_cn[tr], y_ei_pseudo[high_conf]])
        # Weight: CN=1.0, pseudo-labeled eICU=0.5
        sw = np.hstack([np.ones(len(tr)), np.full(n_hi, 0.5)])

        m_aug = cb.CatBoostClassifier(**cb_params)
        m_aug.fit(X_aug, y_aug, sample_weight=sw)
        y_cv_pl[va] = m_aug.predict_proba(X_cn[va])[:, 1]
    else:
        y_cv_pl[va] = m_cn.predict_proba(X_cn[va])[:, 1]

auc_pl = roc_auc_score(y_cn, y_cv_pl)
print(f"  Pseudo-Labeling CV AUC: {auc_pl:.4f} (baseline: {auc_cn_baseline:.4f}, Δ: {auc_pl - auc_cn_baseline:+.4f})")


# ============================================================
# STRATEGY 5: Neural Network Domain-Adversarial (DANN)
# ============================================================
print("\n" + "=" * 70)
print("  STRATEGY 5: Simple MLP with Domain Classification")
print("=" * 70)

# Simple 2-layer MLP trained on CN + eICU with domain classifier
# Not full DANN, but a simpler shared-representation approach:
# 1. Joint autoencoder: compress both domains into shared latent space
# 2. Train classifier on the latent representations

# For simplicity: use sklearn MLP
# Phase 1: Train MLP on CN + eICU jointly to learn shared representation
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA

# Reduce to 32 PCA components first (shared representation)
pca = PCA(n_components=32, random_state=42)
X_both_pca = pca.fit_transform(np.vstack([X_cn, X_ei]))
X_cn_pca = X_both_pca[:len(X_cn)]
X_ei_pca = X_both_pca[len(X_cn):]

# Train MLP classifier on PCA-reduced features
def make_mlp():
    return MLPClassifier(
        hidden_layer_sizes=(64, 32), activation='relu',
        alpha=0.01, batch_size=64, learning_rate_init=0.001,
        max_iter=200, early_stopping=True, random_state=42)

# CN only MLP
auc_mlp_cn = manual_cv_auc(make_mlp, X_cn_pca, y_cn)
print(f"  MLP (CN only, PCA32) CV AUC: {auc_mlp_cn:.4f}")

# Joint MLP: train on combined data, test on CN
y_cv_mlp_joint = np.zeros(len(y_cn))
for tr, va in cv.split(X_cn, y_cn):
    X_tr = np.vstack([X_cn_pca[tr], X_ei_pca])
    y_tr = np.hstack([y_cn[tr], y_ei])
    sw = np.hstack([np.ones(len(tr)), np.full(len(y_ei), 0.5)])

    m = make_mlp()
    # sklearn MLP doesn't support sample_weight in .fit() simply
    # Use sample_weight via class reweighting
    m.fit(X_tr, y_tr)
    y_cv_mlp_joint[va] = m.predict_proba(X_cn_pca[va])[:, 1]

auc_mlp_joint = roc_auc_score(y_cn, y_cv_mlp_joint)
print(f"  MLP (Joint eICU+CN, PCA32) CV AUC: {auc_mlp_joint:.4f}")
print(f"  Δ vs MLP CN only: {auc_mlp_joint - auc_mlp_cn:+.4f}")


# ============================================================
# STRATEGY 6: Stacked Generalization (eICU + CN meta-learner)
# ============================================================
print("\n" + "=" * 70)
print("  STRATEGY 6: Stacked Generalization")
print("=" * 70)

# Train eICU model, get CN CV predictions
# Train CN model, get CN CV predictions
# Meta-learner on top of both

# Get eICU model predictions on CN (CV to avoid leakage)
y_cn_ei_pred = np.zeros(len(y_cn))
for tr, va in cv.split(X_cn, y_cn):
    m = cb.CatBoostClassifier(**cb_params)
    m.fit(X_ei, y_ei)  # Train on all eICU
    y_cn_ei_pred[va] = m.predict_proba(X_cn[va])[:, 1]

# Get CN model CV predictions
y_cn_cn_pred = np.zeros(len(y_cn))
for tr, va in cv.split(X_cn, y_cn):
    m = cb.CatBoostClassifier(**cb_params)
    m.fit(X_cn[tr], y_cn[tr])
    y_cn_cn_pred[va] = m.predict_proba(X_cn[va])[:, 1]

# Meta-learner
from sklearn.linear_model import LogisticRegression
stack_X = np.column_stack([y_cn_cn_pred, y_cn_ei_pred])
meta = LogisticRegression(C=1.0, random_state=42)
meta.fit(stack_X, y_cn)
print(f"  Meta-learner weights: CN={meta.coef_[0][0]:.3f}, eICU={meta.coef_[0][1]:.3f}")

# CV the whole stack
y_cv_stack = np.zeros(len(y_cn))
for tr, va in cv.split(X_cn, y_cn):
    # CN model on fold
    m_cn = cb.CatBoostClassifier(**cb_params)
    m_cn.fit(X_cn[tr], y_cn[tr])
    cn_pred = m_cn.predict_proba(X_cn[va])[:, 1]

    # eICU model on all eICU
    m_ei = cb.CatBoostClassifier(**cb_params)
    m_ei.fit(X_ei, y_ei)
    ei_pred = m_ei.predict_proba(X_cn[va])[:, 1]

    stack_meta = np.column_stack([cn_pred, ei_pred])
    y_cv_stack[va] = meta.predict_proba(stack_meta)[:, 1]

auc_stack = roc_auc_score(y_cn, y_cv_stack)
print(f"  Stacking CV AUC: {auc_stack:.4f} (baseline: {auc_cn_baseline:.4f}, Δ: {auc_stack - auc_cn_baseline:+.4f})")


# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n\n" + "=" * 70)
print("  TRANSFER LEARNING RESULTS SUMMARY")
print("=" * 70)

all_results = {
    'Baseline (CN only)': auc_cn_baseline,
    '1. Warm-Start (eICU→CN)': auc_cn_warmstart,
    '2a. Joint (unweighted)': auc_joint_pure,
    '2b. Joint (CN=1.0, eICU=0.5)': auc_joint_weighted,
    '2c. Joint (CN=1.0, eICU=2.0)': auc_joint_upweight,
    '3a. Distillation (eICU pred)': auc_cn_distilled,
    '3b. Distillation (eICU leaves)': auc_cn_leaves,
    '4. Pseudo-Labeling': auc_pl,
    '5. MLP (CN only, PCA32)': auc_mlp_cn,
    '5b. MLP (Joint, PCA32)': auc_mlp_joint,
    '6. Stacking (CN+eICU meta)': auc_stack,
}

print(f"\n{'Strategy':<38s} {'CV AUC':>8s} {'Δ Baseline':>11s}")
print("-" * 62)
for name, auc in sorted(all_results.items(), key=lambda x: x[1], reverse=True):
    delta = auc - auc_cn_baseline
    print(f"{name:<38s} {auc:>8.4f} {delta:>+11.4f}")

# Best result
best_name = max(all_results, key=all_results.get)
print(f"\n  Best: {best_name} = {all_results[best_name]:.4f}")
print(f"  Improvement over baseline: {all_results[best_name] - auc_cn_baseline:+.4f}")

# Save
json.dump({
    'baseline_cn_cv': round(auc_cn_baseline, 4),
    'results': {k: round(v, 4) for k, v in all_results.items()},
    'best': best_name,
    'best_auc': round(all_results[best_name], 4),
    'improvement': round(all_results[best_name] - auc_cn_baseline, 4),
}, open(out_dir / "transfer_learning_results.json", 'w'), indent=2)
print(f"\nSaved: {out_dir / 'transfer_learning_results.json'}")
print("Done!")
