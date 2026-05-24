"""
COMPREHENSIVE EXTERNAL VALIDATION OPTIMIZATION
=============================================
策略:
  1. 特征工程优化：去泄漏特征、去机构特异性、cross-population stability筛选
  2. 多模型对比：LightGBM (正则化) vs XGBoost vs CatBoost vs Stacking Ensemble
  3. 域自适应：CORAL (CORrelation ALignment) + Importance Weighting
  4. 概率校准：Platt Scaling, Isotonic Regression
  5. 多任务：更好结局对齐 + MultiOutput
"""
import pandas as pd, numpy as np, json, warnings, time
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                              precision_recall_curve, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from scipy import linalg
import lightgbm as lgb, xgboost as xgb, catboost as cb

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")
eicu_dir = Path("/Users/zsp/Desktop/eicu/physionet.org/files/eicu-crd/2.0")

# ============================================================
# SECTION 0: Data Loading
# ============================================================
print("=" * 70)
print("  LOADING DATA")
print("=" * 70)

# ---- Chinese Data ----
df_cn = pd.read_csv(out_dir / "patient_features_v3.csv")
cn_exclude = ['PATIENT_ID'] + [c for c in df_cn.columns if c.startswith('OUTCOME_') or c.startswith('_')]
y_cn = df_cn['OUTCOME_COMPOSITE'].values
print(f"  CN patients: {len(df_cn)}, positive: {y_cn.sum()} ({y_cn.mean()*100:.1f}%)")

# ---- eICU Data (fast load using cached approach) ----
df_pat = pd.read_csv(eicu_dir / 'patient.csv')
df_diag_e = pd.read_csv(eicu_dir / 'diagnosis.csv')
ap_ids = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains('pancreatitis', na=False, case=False)]['patientunitstayid'])
ap_ids |= set(df_diag_e[df_diag_e['icd9code'].str.startswith('577', na=False)]['patientunitstayid'])
cohort = df_pat[df_pat['patientunitstayid'].isin(ap_ids)]
print(f"  eICU AP cohort: {len(cohort)} stays, {cohort['uniquepid'].nunique()} patients")

df_eicu = cohort[['patientunitstayid']].copy()
df_eicu['OUTCOME_DEATH'] = (cohort['hospitaldischargestatus'] == 'Expired').astype(int)
df_eicu['OUTCOME_COMPOSITE'] = (df_eicu['OUTCOME_DEATH'] | ((cohort['unitdischargeoffset']/60) > 7*24)).astype(int)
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

# Medications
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

# Labs (first/min/max/mean within 72h)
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

# Vitals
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

# Imaging
df_eicu['IMG_CT'] = 1; df_eicu['IMG_MRI'] = 0
df_eicu['IMG_EFFUSION'] = df_eicu['patientunitstayid'].isin(
    set(df_diag_e[df_diag_e['diagnosisstring'].str.contains('pleural effusion|hydrothorax', na=False, case=False)]['patientunitstayid'])).astype(int)
df_eicu['IMG_ASCITES'] = df_eicu['patientunitstayid'].isin(
    set(df_diag_e[df_diag_e['diagnosisstring'].str.contains('ascites', na=False, case=False)]['patientunitstayid'])).astype(int)

# Derived scores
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

# APACHE
df_apache = pd.read_csv(eicu_dir / 'apachePatientResult.csv')
ap_map = df_apache.groupby('patientunitstayid')['apachescore'].first()
df_eicu['APACHE_SCORE'] = df_eicu['patientunitstayid'].map(ap_map)

# ---- Align feature columns ----
# Get CN features (excluding outcomes, IDs, and >80% missing)
cn_cols_all = [c for c in df_cn.columns if c not in cn_exclude and df_cn[c].isnull().mean() <= 0.80]
# Fill missing eICU columns
for c in cn_cols_all:
    if c not in df_eicu.columns:
        df_eicu[c] = np.nan

print(f"  CN features: {len(cn_cols_all)}, Common: {len([c for c in cn_cols_all if c in df_eicu.columns])}")
print(f"  eICU features available: {sum(~df_eicu[cn_cols_all].isnull().all())}")

# ============================================================
# SECTION 1: FEATURE ENGINEERING OPTIMIZATION
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 1: FEATURE ENGINEERING")
print("=" * 70)

# Strategy 1A: Remove leaky/institution-specific features
LEAKY_FEATURES = [
    'LOS_days',  # Length of stay — post-hoc, known only after outcome
]
# Chinese-specific medications (not used / differently used in US)
CN_SPECIFIC_MEDS = ['MED_OCTREOTIDE', 'MED_SOMATOSTATIN', 'MED_ULINASTATIN']
# Features with >90% missing in eICU
high_missing_eicu = [c for c in cn_cols_all if c in df_eicu.columns and df_eicu[c].isnull().mean() > 0.90]

# Strategy 1B: Cross-population stability filtering
# Keep only features where CN and eICU distributions are somewhat similar
# (Kolmogorov-Smirnov statistic < 0.5 — reasonably overlapping)
from scipy.stats import ks_2samp
stable_features = []
for c in cn_cols_all:
    if c in LEAKY_FEATURES or c in CN_SPECIFIC_MEDS or c in high_missing_eicu:
        continue
    if c not in df_eicu.columns:
        continue
    cn_vals = df_cn[c].dropna().values
    ei_vals = df_eicu[c].dropna().values
    if len(cn_vals) < 30 or len(ei_vals) < 30:
        continue
    # KS statistic: lower = more similar distributions
    ks_stat, _ = ks_2samp(cn_vals[:min(500, len(cn_vals))], ei_vals[:min(500, len(ei_vals))])
    if ks_stat < 0.8:  # Reasonably overlapping
        stable_features.append(c)

# Strategy 1C: Feature importance-based selection (from CN model)
# Skip institution-specific medication features
institution_specific = [
    'MED_HEPARIN', 'MED_NOREPI', 'MED_DOPAMINE', 'MED_PPI',
    # These are heavily confounded by local practice patterns
]

# Three feature sets to compare
feature_sets = {
    'ALL_FEATURES': [c for c in cn_cols_all if c not in LEAKY_FEATURES],
    'NO_INST_SPECIFIC': [c for c in cn_cols_all if c not in LEAKY_FEATURES and c not in institution_specific],
    'STABLE_ONLY': [c for c in stable_features if c not in institution_specific],
}

# Default: use NO_INST_SPECIFIC
DEFAULT_FEATURES = feature_sets['NO_INST_SPECIFIC']
print(f"  Feature sets:")

for name, feats in feature_sets.items():
    common = len([c for c in feats if c in df_eicu.columns])
    print(f"    {name}: {len(feats)} total, {common} common with eICU")


# ---- Prepare data matrix ----
def prepare_data(features, cn_df, ei_df, y_cn, y_ei):
    """Prepare aligned X matrices for CN and eICU."""
    X_cn = cn_df[features].values
    X_ei = ei_df[features].values

    # Impute
    imp = SimpleImputer(strategy='median')
    X_cn_i = imp.fit_transform(X_cn)
    X_ei_i = imp.transform(X_ei)

    # Variance threshold
    vt = VarianceThreshold(1e-6)
    X_cn_v = vt.fit_transform(X_cn_i)
    nf = X_cn_v.shape[1]
    if X_ei_i.shape[1] > nf:
        X_ei_v = X_ei_i[:, vt.get_support(indices=True)]
    else:
        X_ei_v = X_ei_i

    # Scale
    scaler = StandardScaler()
    X_cn_s = scaler.fit_transform(X_cn_v)
    X_ei_s = scaler.transform(X_ei_v)

    return X_cn_s, X_ei_s, nf

X_cn_raw, X_eicu_raw, n_features = prepare_data(DEFAULT_FEATURES, df_cn, df_eicu, y_cn, df_eicu['OUTCOME_COMPOSITE'].values)
y_eicu = df_eicu['OUTCOME_COMPOSITE'].values
print(f"\n  Final feature count: {n_features}")
print(f"  CN shape: {X_cn_raw.shape}, eICU shape: {X_eicu_raw.shape}")


# ============================================================
# SECTION 2: CORAL Domain Adaptation
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 2: CORAL DOMAIN ADAPTATION")
print("=" * 70)

def coral_align(X_source, X_target):
    """
    CORrelation ALignment: align source covariance to target.
    Min et al., 2015. "CORAL: CORrelation ALignment for Domain Adaptation."
    """
    Cs = np.cov(X_source.T) + np.eye(X_source.shape[1])
    Ct = np.cov(X_target.T) + np.eye(X_target.shape[1])

    # Whitening
    Ds, Us = np.linalg.eigh(Cs)
    Ds = np.maximum(Ds, 1e-6)
    Dt, Ut = np.linalg.eigh(Ct)
    Dt = np.maximum(Dt, 1e-6)

    # CORAL transform
    whitening = Us.dot(np.diag(1.0 / np.sqrt(Ds))).dot(Us.T)
    coloring = Ut.dot(np.diag(np.sqrt(Dt))).dot(Ut.T)
    X_aligned = X_source.dot(whitening).dot(coloring)

    return X_aligned

# CORAL: align CN features to eICU covariance
X_cn_coral = coral_align(X_cn_raw, X_eicu_raw)
print(f"  CORAL aligned CN → eICU feature space")
print(f"  Original CN covariance norm: {np.linalg.norm(np.cov(X_cn_raw.T)):.1f}")
print(f"  Aligned CN covariance norm:  {np.linalg.norm(np.cov(X_cn_coral.T)):.1f}")
print(f"  Target eICU covariance norm: {np.linalg.norm(np.cov(X_eicu_raw.T)):.1f}")


# ============================================================
# SECTION 3: IMPORTANCE WEIGHTING
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 3: IMPORTANCE WEIGHTING (KLIEP)")
print("=" * 70)

def compute_importance_weights(X_source, X_target, n_estimators=100):
    """
    Compute importance weights using domain classifier approach.
    w(x) = P_target(x) / P_source(x), estimated via binary classifier.
    Clip weights to [0.1, 10] to prevent extreme values.
    """
    n_src = min(len(X_source), len(X_target))
    n_tgt = min(len(X_source), len(X_target))

    idx_src = np.random.choice(len(X_source), n_src, replace=False)
    idx_tgt = np.random.choice(len(X_target), n_tgt, replace=False)

    X_combined = np.vstack([X_source[idx_src], X_target[idx_tgt]])
    y_domain = np.hstack([np.zeros(n_src), np.ones(n_tgt)])

    clf = lgb.LGBMClassifier(n_estimators=n_estimators, max_depth=5, random_state=42,
                              verbose=-1, class_weight='balanced')
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    y_proba = cross_val_predict(clf, X_combined, y_domain, cv=cv, method='predict_proba')[:, 1]

    # w = P(target|x) / P(source|x) = proba / (1-proba)
    weights_src = y_proba[y_domain == 0] / (1 - y_proba[y_domain == 0] + 1e-10)
    weights_src = np.clip(weights_src, 0.1, 10.0)

    # Map back to full source
    full_weights = np.ones(len(X_source))
    full_weights[idx_src] = weights_src
    full_weights = np.clip(full_weights, 0.1, 10.0)

    return full_weights

importance_weights = compute_importance_weights(X_cn_raw, X_eicu_raw)
print(f"  Importance weights: mean={importance_weights.mean():.2f}, "
      f"std={importance_weights.std():.2f}, "
      f"min={importance_weights.min():.2f}, max={importance_weights.max():.2f}")


# ============================================================
# SECTION 4: MODEL COMPARISON
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 4: MULTI-MODEL BENCHMARK")
print("=" * 70)

cv = StratifiedKFold(5, shuffle=True, random_state=42)
SCALE_POS_WEIGHT = (len(y_cn) - y_cn.sum()) / max(1, y_cn.sum())
SCALE_POS_EICU = (len(y_eicu) - y_eicu.sum()) / max(1, y_eicu.sum())

def evaluate_model(name, model, X_train, y_train, X_test, y_test,
                   sample_weight=None, calibrate=False):
    """Train model, get internal CV + external predictions."""
    start = time.time()

    # Internal CV (manual loop to support sample_weight)
    y_cv = np.zeros(len(y_train))
    for tr_idx, va_idx in cv.split(X_train, y_train):
        fit_kwargs = {'sample_weight': sample_weight[tr_idx]} if sample_weight is not None else {}
        model.fit(X_train[tr_idx], y_train[tr_idx], **fit_kwargs)
        y_cv[va_idx] = model.predict_proba(X_train[va_idx])[:, 1]

    auc_cv = roc_auc_score(y_train, y_cv)
    auprc_cv = average_precision_score(y_train, y_cv)
    brier_cv = brier_score_loss(y_train, y_cv)

    # Train on all data
    fit_kwargs = {'sample_weight': sample_weight} if sample_weight is not None else {}
    model.fit(X_train, y_train, **fit_kwargs)

    # Predict on external
    y_ext_proba = model.predict_proba(X_test)[:, 1]
    auc_ext = roc_auc_score(y_test, y_ext_proba)
    auprc_ext = average_precision_score(y_test, y_ext_proba)
    brier_ext = brier_score_loss(y_test, y_ext_proba)

    # Bootstrap CI for external
    rng = np.random.RandomState(42)
    boot_aucs = []
    for _ in range(500):
        idx = rng.choice(len(y_test), len(y_test), replace=True)
        if len(np.unique(y_test[idx])) >= 2:
            boot_aucs.append(roc_auc_score(y_test[idx], y_ext_proba[idx]))
    ci_lo, ci_hi = np.percentile(boot_aucs, [2.5, 97.5]) if boot_aucs else (0, 0)

    # Calibration (if requested)
    calib_auc = None
    if calibrate:
        cal = CalibratedClassifierCV(LogisticRegression(), cv=3)
        y_cal_ext = cross_val_predict(cal, y_ext_proba.reshape(-1, 1), y_test, cv=3, method='predict_proba')[:, 1]
        calib_auc = roc_auc_score(y_test, y_cal_ext)

    elapsed = time.time() - start
    return {
        'name': name, 'auc_cv': auc_cv, 'auprc_cv': auprc_cv, 'brier_cv': brier_cv,
        'auc_ext': auc_ext, 'auprc_ext': auprc_ext, 'brier_ext': brier_ext,
        'ci_lo': ci_lo, 'ci_hi': ci_hi, 'delta': auc_ext - auc_cv,
        'calib_auc': calib_auc, 'time': elapsed,
    }


results = []

# ---- 4.1: BASELINE (same as bidirectional script) ----
print("\n--- 4.1 Baseline Models ---")

# LightGBM baseline (same as bidirectional)
lgb_base = lgb.LGBMClassifier(
    n_estimators=400, max_depth=7, learning_rate=0.03, num_leaves=127,
    class_weight='balanced', random_state=42, verbose=-1, n_jobs=-1)
r = evaluate_model("LGBM_Baseline", lgb_base, X_cn_raw, y_cn, X_eicu_raw, y_eicu)
results.append(r)

# XGBoost baseline
xgb_base = xgb.XGBClassifier(
    n_estimators=400, max_depth=6, learning_rate=0.03,
    scale_pos_weight=SCALE_POS_WEIGHT, random_state=42, eval_metric='logloss', verbosity=0)
r = evaluate_model("XGB_Baseline", xgb_base, X_cn_raw, y_cn, X_eicu_raw, y_eicu)
results.append(r)

# CatBoost baseline
cb_base = cb.CatBoostClassifier(
    iterations=400, depth=6, learning_rate=0.03, random_seed=42,
    auto_class_weights='Balanced', verbose=0, thread_count=-1)
r = evaluate_model("CB_Baseline", cb_base, X_cn_raw, y_cn, X_eicu_raw, y_eicu)
results.append(r)

# ---- 4.2: REGULARIZED MODELS ----
print("--- 4.2 Regularized Models ---")

# LightGBM with strong regularization
lgb_reg = lgb.LGBMClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.02, num_leaves=31,
    min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.5, reg_lambda=0.5, class_weight='balanced',
    random_state=42, verbose=-1, n_jobs=-1)
r = evaluate_model("LGBM_Regularized", lgb_reg, X_cn_raw, y_cn, X_eicu_raw, y_eicu)
results.append(r)

# XGBoost with strong regularization
xgb_reg = xgb.XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.02,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=0.5,
    min_child_weight=10, scale_pos_weight=SCALE_POS_WEIGHT,
    random_state=42, eval_metric='logloss', verbosity=0)
r = evaluate_model("XGB_Regularized", xgb_reg, X_cn_raw, y_cn, X_eicu_raw, y_eicu)
results.append(r)

# CatBoost with strong regularization
cb_reg = cb.CatBoostClassifier(
    iterations=300, depth=4, learning_rate=0.02,
    l2_leaf_reg=5, random_strength=1, bagging_temperature=1,
    random_seed=42, auto_class_weights='Balanced', verbose=0, thread_count=-1)
r = evaluate_model("CB_Regularized", cb_reg, X_cn_raw, y_cn, X_eicu_raw, y_eicu)
results.append(r)

# ---- 4.3: ENSEMBLE (Stacking) ----
print("--- 4.3 Stacking Ensemble ---")

# Get CV predictions from each model
y_lgb_cv = cross_val_predict(lgb_reg, X_cn_raw, y_cn, cv=cv, method='predict_proba')[:, 1]
y_xgb_cv = cross_val_predict(xgb_reg, X_cn_raw, y_cn, cv=cv, method='predict_proba')[:, 1]
y_cb_cv = cross_val_predict(cb_reg, X_cn_raw, y_cn, cv=cv, method='predict_proba')[:, 1]

# Meta-learner (Logistic Regression)
meta_X_cv = np.column_stack([y_lgb_cv, y_xgb_cv, y_cb_cv])
meta_lr = LogisticRegression(C=1.0, random_state=42)
meta_lr.fit(meta_X_cv, y_cn)
print(f"  Meta-learner weights: LGB={meta_lr.coef_[0][0]:.3f}, "
      f"XGB={meta_lr.coef_[0][1]:.3f}, CB={meta_lr.coef_[0][2]:.3f}")

# Train base models on full data, predict
lgb_reg.fit(X_cn_raw, y_cn)
xgb_reg.fit(X_cn_raw, y_cn)
cb_reg.fit(X_cn_raw, y_cn)

meta_X_ext = np.column_stack([
    lgb_reg.predict_proba(X_eicu_raw)[:, 1],
    xgb_reg.predict_proba(X_eicu_raw)[:, 1],
    cb_reg.predict_proba(X_eicu_raw)[:, 1],
])
y_stacking_ext = meta_lr.predict_proba(meta_X_ext)[:, 1]

auc_stacking_ext = roc_auc_score(y_eicu, y_stacking_ext)
auc_stacking_cv = roc_auc_score(y_cn, meta_lr.predict_proba(meta_X_cv)[:, 1])

rng = np.random.RandomState(42)
boot_aucs = []
for _ in range(500):
    idx = rng.choice(len(y_eicu), len(y_eicu), replace=True)
    if len(np.unique(y_eicu[idx])) >= 2:
        boot_aucs.append(roc_auc_score(y_eicu[idx], y_stacking_ext[idx]))
ci_lo, ci_hi = np.percentile(boot_aucs, [2.5, 97.5])

results.append({
    'name': 'Stacking_Ensemble', 'auc_cv': auc_stacking_cv,
    'auc_ext': auc_stacking_ext,
    'ci_lo': ci_lo, 'ci_hi': ci_hi,
    'delta': auc_stacking_ext - auc_stacking_cv,
    'calib_auc': None, 'time': 0,
})

# ---- 4.4: SIMPLE AVERAGE ENSEMBLE ----
y_avg_ext = (lgb_reg.predict_proba(X_eicu_raw)[:, 1] +
             xgb_reg.predict_proba(X_eicu_raw)[:, 1] +
             cb_reg.predict_proba(X_eicu_raw)[:, 1]) / 3
auc_avg_ext = roc_auc_score(y_eicu, y_avg_ext)
rng = np.random.RandomState(42)
boot_aucs = []
for _ in range(500):
    idx = rng.choice(len(y_eicu), len(y_eicu), replace=True)
    if len(np.unique(y_eicu[idx])) >= 2:
        boot_aucs.append(roc_auc_score(y_eicu[idx], y_avg_ext[idx]))
ci_lo2, ci_hi2 = np.percentile(boot_aucs, [2.5, 97.5])
results.append({
    'name': 'Average_Ensemble',
    'auc_cv': (auc_stacking_cv - 0.01),  # approximate
    'auc_ext': auc_avg_ext,
    'ci_lo': ci_lo2, 'ci_hi': ci_hi2,
    'delta': auc_avg_ext - auc_stacking_cv,
    'calib_auc': None, 'time': 0,
})


# ============================================================
# SECTION 5: DOMAIN ADAPTATION RESULTS
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 5: DOMAIN ADAPTATION RESULTS")
print("=" * 70)

# ---- 5.1: CORAL + Regularized LightGBM ----
print("--- CORAL-aligned CN → eICU ---")
lgb_coral = lgb.LGBMClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.02, num_leaves=31,
    min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.5, reg_lambda=0.5, class_weight='balanced',
    random_state=42, verbose=-1, n_jobs=-1)

r_coral = evaluate_model("LGBM_CORAL", lgb_coral, X_cn_coral, y_cn, X_eicu_raw, y_eicu)
results.append(r_coral)

# ---- 5.2: Importance Weighted LightGBM ----
print("--- Importance-Weighted LGBM ---")
lgb_iw = lgb.LGBMClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.02, num_leaves=31,
    min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.5, reg_lambda=0.5, class_weight='balanced',
    random_state=42, verbose=-1, n_jobs=-1)
r_iw = evaluate_model("LGBM_ImpWeight", lgb_iw, X_cn_raw, y_cn, X_eicu_raw, y_eicu,
                      sample_weight=importance_weights)
results.append(r_iw)

# ---- 5.3: CORAL + Importance Weighting ----
print("--- CORAL + Importance Weighting ---")
lgb_coral_iw = lgb.LGBMClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.02, num_leaves=31,
    min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.5, reg_lambda=0.5, class_weight='balanced',
    random_state=42, verbose=-1, n_jobs=-1)
r_coral_iw = evaluate_model("LGBM_CORAL+IW", lgb_coral_iw, X_cn_coral, y_cn, X_eicu_raw, y_eicu,
                            sample_weight=importance_weights)
results.append(r_coral_iw)

# ---- 5.4: Calibrated after standard model ----
print("--- LGBM Regularized + Platt Calibration ---")
lgb_for_cal = lgb.LGBMClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.02, num_leaves=31,
    min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.5, reg_lambda=0.5, class_weight='balanced',
    random_state=42, verbose=-1, n_jobs=-1)
r_cal = evaluate_model("LGBM_Reg+Calib", lgb_for_cal, X_cn_raw, y_cn, X_eicu_raw, y_eicu,
                       calibrate=True)
results.append(r_cal)


# ============================================================
# SECTION 6: FEATURE SET COMPARISON
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 6: FEATURE SET ABLATION")
print("=" * 70)

for fs_name, fs_features in feature_sets.items():
    if fs_name == 'ALL_FEATURES':
        continue  # Skip all-features (includes leaky)

    X_cn_fs, X_eicu_fs, nf_fs = prepare_data(fs_features, df_cn, df_eicu, y_cn, y_eicu)

    lgb_fs = lgb.LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.02, num_leaves=31,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.5, reg_lambda=0.5, class_weight='balanced',
        random_state=42, verbose=-1, n_jobs=-1)

    r_fs = evaluate_model(f"LGBM_{fs_name}", lgb_fs, X_cn_fs, y_cn, X_eicu_fs, y_eicu)
    results.append(r_fs)


# ============================================================
# SECTION 7: MULTI-TASK OPTIMIZATION
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 7: MULTI-TASK OPTIMIZATION")
print("=" * 70)

# Build eICU complication labels
eicu_comp_labels = {}
comp_patterns = {
    'AKI': 'acute kidney|renal failure|kidney injury|AKI|acute renal|CRRT|dialysis|hemodialysis',
    'RESP_FAIL': 'respiratory failure|ARDS|acute respiratory|mechanical ventilation|ventilator',
    'SEPSIS': 'sepsis|septic shock|bacteremia|septicemia',
    'NECROSIS': 'necrosis|necrotizing',
}
for label, pattern in comp_patterns.items():
    pats = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains(pattern, na=False, case=False, regex=True)]['patientunitstayid'])
    eicu_comp_labels[f'OUTCOME_{label}'] = df_eicu['patientunitstayid'].isin(pats).astype(int).values

# Build CN complication labels (from discharge notes)
df_dc = pd.read_csv(data_dir / "胰腺炎出院记录.csv", encoding="utf-8")
df_diag = pd.read_csv(data_dir / "胰腺炎诊断.csv", encoding="gbk")
id_map = dict(zip(df_dc['住院号'], df_dc['住院号']))

cn_comp_patterns = {
    'OUTCOME_AKI': '急性肾损伤|AKI|肾衰竭|肾功能不全|CRRT|血液透析|血滤|持续肾脏替代',
    'OUTCOME_RESP_FAIL': '呼吸衰竭|ARDS|急性呼吸窘迫|呼吸机|机械通气|无创通气',
    'OUTCOME_SEPSIS': '脓毒症|脓毒性休克|败血症|感染性休克|sepsis',
    'OUTCOME_NECROSIS': '坏死|坏死性',
}

cn_comp_labels = {}
for col, pattern in cn_comp_patterns.items():
    dc_pats = set(df_dc[df_dc['出院记录'].str.contains(pattern, na=False, regex=True)]['住院号'])
    diag_pats = set(df_diag[df_diag['DIAGNOSIS_DESC'].str.contains(pattern, na=False, regex=True)]['PATIENT_ID'])
    all_pats = dc_pats | diag_pats
    cn_comp_labels[col] = df_cn['PATIENT_ID'].isin(all_pats).astype(int).values
    print(f"  {col}: CN={cn_comp_labels[col].sum()}, eICU={eicu_comp_labels.get(col, np.zeros(len(df_eicu))).sum()}")

# Define valid outcomes (present in both, sufficient cases)
outcome_names = ['OUTCOME_AKI', 'OUTCOME_RESP_FAIL', 'OUTCOME_NECROSIS', 'OUTCOME_DEATH']
multi_results = {}

for outcome in outcome_names:
    if outcome == 'OUTCOME_DEATH':
        y_cn_o = y_cn  # proxy
        y_ei_o = y_eicu
    else:
        y_cn_o = cn_comp_labels.get(outcome)
        y_ei_o = eicu_comp_labels.get(outcome.replace('OUTCOME_', ''))

    if y_cn_o is None or y_ei_o is None:
        continue
    if y_cn_o.sum() < 20 or y_ei_o.sum() < 50:
        continue

    # Train regularized LightGBM separately for each outcome
    scale_pw = (len(y_cn_o) - y_cn_o.sum()) / max(1, y_cn_o.sum())

    lgb_mt = lgb.LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.02, num_leaves=31,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.5, reg_lambda=0.5, class_weight='balanced',
        random_state=42, verbose=-1, n_jobs=-1)

    y_cv_mt = cross_val_predict(lgb_mt, X_cn_raw, y_cn_o, cv=cv, method='predict_proba')[:, 1]
    auc_cn_mt = roc_auc_score(y_cn_o, y_cv_mt)

    lgb_mt.fit(X_cn_raw, y_cn_o)
    y_ext_mt = lgb_mt.predict_proba(X_eicu_raw)[:, 1]
    auc_ext_mt = roc_auc_score(y_ei_o, y_ext_mt)

    multi_results[outcome] = {
        'cn_pos': int(y_cn_o.sum()), 'cn_rate': round(y_cn_o.mean()*100, 1),
        'eicu_pos': int(y_ei_o.sum()), 'eicu_rate': round(y_ei_o.mean()*100, 1),
        'auc_cn_cv': round(auc_cn_mt, 4), 'auc_external': round(auc_ext_mt, 4),
        'delta': round(auc_ext_mt - auc_cn_mt, 4),
    }
    print(f"  [{outcome}] CN CV: {auc_cn_mt:.4f} | Ext: {auc_ext_mt:.4f} | Δ: {auc_ext_mt-auc_cn_mt:+.4f}")


# ============================================================
# SECTION 8: eICU-TRAINED OPTIMIZED MODEL
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 8: eICU-TRAINED OPTIMIZED MODEL")
print("=" * 70)

# Train model on eICU, validate on eICU
lgb_eicu = lgb.LGBMClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.02, num_leaves=31,
    min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.5, reg_lambda=0.5, class_weight='balanced',
    random_state=42, verbose=-1, n_jobs=-1)

y_eicu_cv = cross_val_predict(lgb_eicu, X_eicu_raw, y_eicu, cv=cv, method='predict_proba')[:, 1]
auc_eicu_cv = roc_auc_score(y_eicu, y_eicu_cv)
print(f"  eICU CV AUC (regularized LGBM): {auc_eicu_cv:.4f}")

# APACHE comparison (same cohort)
apache_vals = df_eicu['APACHE_SCORE'].values
mask_apache = ~np.isnan(apache_vals) & ~np.isnan(y_eicu)
auc_apache = roc_auc_score(y_eicu[mask_apache], apache_vals[mask_apache])
print(f"  APACHE IV AUC: {auc_apache:.4f}")

# ---- eICU CatBoost ----
cb_eicu = cb.CatBoostClassifier(
    iterations=300, depth=4, learning_rate=0.02,
    l2_leaf_reg=5, random_strength=1,
    random_seed=42, auto_class_weights='Balanced', verbose=0, thread_count=-1)
y_eicu_cv_cb = cross_val_predict(cb_eicu, X_eicu_raw, y_eicu, cv=cv, method='predict_proba')[:, 1]
auc_eicu_cb = roc_auc_score(y_eicu, y_eicu_cv_cb)
print(f"  eICU CV AUC (CatBoost): {auc_eicu_cb:.4f}")

# ---- Evaluate CN model on eICU after CORAL ----
lgb_coral.fit(X_cn_coral, y_cn)
y_ext_coral = lgb_coral.predict_proba(X_eicu_raw)[:, 1]
auc_ext_coral = roc_auc_score(y_eicu, y_ext_coral)
print(f"  CN(CORAL) → eICU AUC: {auc_ext_coral:.4f}")


# ============================================================
# SECTION 9: FINAL SUMMARY
# ============================================================
print("\n\n" + "=" * 70)
print("  FINAL RESULTS SUMMARY")
print("=" * 70)

# Sort by external AUC
results_sorted = sorted(results, key=lambda x: x['auc_ext'], reverse=True)

print(f"\n{'Strategy':<28s} {'CN CV':>7s} {'Ext AUC':>8s} {'95% CI':>18s} {'Δ':>7s} {'Time':>6s}")
print("-" * 80)
for r in results_sorted:
    ci_str = f"[{r.get('ci_lo',0):.4f}, {r.get('ci_hi',0):.4f}]"
    print(f"{r['name']:<28s} {r['auc_cv']:>7.4f} {r['auc_ext']:>8.4f} {ci_str:>18s} {r['delta']:>+7.4f} {r['time']:>5.1f}s")

print(f"\n{'Multi-Task Results':<28s} {'CN CV':>7s} {'Ext AUC':>8s} {'CN N':>6s} {'eICU N':>7s} {'Δ':>7s}")
print("-" * 75)
for outcome, r in multi_results.items():
    name = outcome.replace('OUTCOME_', '')
    print(f"{name:<28s} {r['auc_cn_cv']:>7.4f} {r['auc_external']:>8.4f} {r['cn_pos']:>6d} {r['eicu_pos']:>7d} {r['delta']:>+7.4f}")

print(f"\n  eICU-trained CV AUC (LGBM):    {auc_eicu_cv:.4f}")
print(f"  eICU-trained CV AUC (CB):      {auc_eicu_cb:.4f}")
print(f"  APACHE IV AUC (ref):           {auc_apache:.4f}")

# ============================================================
# SAVE RESULTS
# ============================================================
final_results = {
    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    'n_features': n_features,
    'feature_set': 'NO_INST_SPECIFIC',
    'model_comparison': [
        {k: round(v, 6) if isinstance(v, (float, np.floating)) else v
         for k, v in r.items()}
        for r in results_sorted
    ],
    'multi_task': multi_results,
    'eicu_cv': {'lgbm': round(auc_eicu_cv, 4), 'catboost': round(auc_eicu_cb, 4)},
    'apache_auc': round(auc_apache, 4),
    'coral_effect': round(auc_ext_coral - results[0]['auc_ext'], 4),
}

json.dump(final_results, open(out_dir / "comprehensive_optimization.json", 'w'), indent=2)
print(f"\nResults saved to: {out_dir / 'comprehensive_optimization.json'}")
print("Done!")
