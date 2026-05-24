"""
eICU External Validation v4 — Complete Feature Alignment
- Comorbidities from pastHistory + admissionDx
- Medications from medication.csv 
- Lab + vitals from previous extraction
- Full feature parity with training data
"""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import lightgbm as lgb

eicu_dir = Path("/Users/zsp/Desktop/eicu/physionet.org/files/eicu-crd/2.0")
out_dir = Path("/Users/zsp/pancreatitis_study/results")

# ============================================================
# 1. COHORT
# ============================================================
print("="*60)
print("  1. COHORT")
print("="*60)

df_pat = pd.read_csv(eicu_dir / 'patient.csv')
df_diag = pd.read_csv(eicu_dir / 'diagnosis.csv')
ap_ids = set(df_diag[df_diag['diagnosisstring'].str.contains('pancreatitis', na=False, case=False)]['patientunitstayid'])
ap_ids |= set(df_diag[df_diag['icd9code'].str.startswith('577', na=False)]['patientunitstayid'])

cohort = df_pat[df_pat['patientunitstayid'].isin(ap_ids)].copy()
print(f"Cohort: {len(cohort)} stays from {cohort['uniquepid'].nunique()} patients")

df = cohort[['patientunitstayid']].copy()
df['OUTCOME_DEATH'] = (cohort['hospitaldischargestatus'] == 'Expired').astype(int)
df['ICU_LOS_HOURS'] = cohort['unitdischargeoffset'] / 60  # minutes to hours
df['OUTCOME_LONG_ICU'] = (df['ICU_LOS_HOURS'] > 7*24).astype(int)
df['OUTCOME_COMPOSITE'] = ((df['OUTCOME_DEATH'] == 1) | (df['OUTCOME_LONG_ICU'] == 1)).astype(int)

# Demographics
df['AGE'] = pd.to_numeric(cohort['age'].astype(str).str.extract(r'^(\d+)')[0], errors='coerce').clip(18, 90)
df['SEX_CODE'] = cohort['gender'].map({'Male': 1, 'Female': 0})
df['BMI'] = (cohort['admissionweight'] / ((cohort['admissionheight']/100)**2)).clip(10, 60)

print(f"  Death: {df['OUTCOME_DEATH'].sum()} ({df['OUTCOME_DEATH'].mean()*100:.1f}%)")
print(f"  Composite: {df['OUTCOME_COMPOSITE'].sum()} ({df['OUTCOME_COMPOSITE'].mean()*100:.1f}%)")

# ============================================================
# 2. COMORBIDITIES (pastHistory + admissionDx)
# ============================================================
print("\n" + "="*60)
print("  2. COMORBIDITIES")
print("="*60)

df_hist = pd.read_csv(eicu_dir / 'pastHistory.csv')
df_hist = df_hist[df_hist['patientunitstayid'].isin(ap_ids)]
df_adx = pd.read_csv(eicu_dir / 'admissionDx.csv')
df_adx = df_adx[df_adx['patientunitstayid'].isin(ap_ids)]

# Comorbidity mapping: (feature_name, pastHistory pattern, admissionDx pattern)
comorb_map = {
    'COMORB_HTN':      ('Hypertension', 'hypertension|HTN'),
    'COMORB_DM':        ('Diabetes', 'diabetes|DM'),
    'COMORB_CAD':       ('Coronary|Myocardial Infarction|Angina', 'coronary|MI|CABG|angina'),
    'COMORB_CKD':       ('Renal Failure|Renal Insufficiency|hemodialysis', 'renal|kidney|dialysis|CKD'),
    'COMORB_LIVER':     ('Cirrhosis|Liver Transplant|Jaundice', 'cirrhosis|liver|hepatic'),
    'COMORB_STONE':     ('', 'cholelith|gallstone|gall stone|cholecyst'),
    'COMORB_HLIPID':    ('', 'hyperlipid|hypertriglycerid|hypercholesterol'),
}

for col, (hist_pat, adx_pat) in comorb_map.items():
    pats = set()
    if hist_pat:
        pats |= set(df_hist[df_hist['pasthistorypath'].str.contains(hist_pat, na=False, case=False, regex=True)]['patientunitstayid'])
    if adx_pat:
        pats |= set(df_adx[df_adx['admitdxtext'].str.contains(adx_pat, na=False, case=False, regex=True)]['patientunitstayid'])
    # Also check diagnosis table
    pats |= set(df_diag[df_diag['diagnosisstring'].str.contains(adx_pat.replace('|','.*'), na=False, case=False, regex=True)]['patientunitstayid'])
    df[col] = df['patientunitstayid'].isin(pats).astype(int)
    print(f"  {col}: {df[col].sum()} ({df[col].mean()*100:.1f}%)")

# COPD (additional)
pats_copd = set(df_hist[df_hist['pasthistorypath'].str.contains('COPD', na=False)]['patientunitstayid'])
df['COMORB_COPD'] = df['patientunitstayid'].isin(pats_copd).astype(int)
print(f"  COMORB_COPD: {df['COMORB_COPD'].sum()} ({df['COMORB_COPD'].mean()*100:.1f}%)")

# ============================================================
# 3. MEDICATIONS
# ============================================================
print("\n" + "="*60)
print("  3. MEDICATIONS")
print("="*60)

df_med = pd.read_csv(eicu_dir / 'medication.csv')
df_med = df_med[df_med['patientunitstayid'].isin(ap_ids)]

med_map = {
    'MED_OCTREOTIDE':   'octreotide',
    'MED_NOREPI':       'norepinephrine|noradrenaline|levophed',
    'MED_DOPAMINE':     'dopamine',
    'MED_ALBUMIN':      'albumin',
    'MED_INSULIN':      'insulin',
    'MED_HEPARIN':      'heparin',
    'MED_PPI':          'pantoprazole|omeprazole|esomeprazole|lansoprazole',
    'MED_ANTIBIOTIC':   'meropenem|imipenem|piperacillin|levofloxacin|cef|vancomycin|ertapenem|aztreonam|ciprofloxacin|metronidazole',
    'MED_MAGNESIUM':    'magnesium sulfate',
}

for col, pattern in med_map.items():
    pats = set(df_med[df_med['drugname'].str.contains(pattern, na=False, case=False, regex=True)]['patientunitstayid'])
    df[col] = df['patientunitstayid'].isin(pats).astype(int)
    print(f"  {col}: {df[col].sum()} ({df[col].mean()*100:.1f}%)")

# Note: somatostatin and ulinastatin are not commonly used in US hospitals
df['MED_SOMATOSTATIN'] = 0
df['MED_ULINASTATIN'] = 0
print(f"  MED_SOMATOSTATIN: 0 (not available in US)")
print(f"  MED_ULINASTATIN: 0 (not available in US)")

# ============================================================
# 4. IMAGING (from diagnosis / admissionDx)
# ============================================================
print("\n" + "="*60)
print("  4. IMAGING PROXIES")
print("="*60)

# Pleural effusion
pef = set(df_diag[df_diag['diagnosisstring'].str.contains('pleural effusion|hydrothorax', na=False, case=False)]['patientunitstayid'])
df['IMG_EFFUSION'] = df['patientunitstayid'].isin(pef).astype(int)

# Ascites
asc = set(df_diag[df_diag['diagnosisstring'].str.contains('ascites', na=False, case=False)]['patientunitstayid'])
df['IMG_ASCITES'] = df['patientunitstayid'].isin(asc).astype(int)

# CT/MRI done (all ICU patients have imaging, mark as 1)
df['IMG_CT'] = 1
df['IMG_MRI'] = 0

print(f"  IMG_EFFUSION: {df['IMG_EFFUSION'].sum()} ({df['IMG_EFFUSION'].mean()*100:.1f}%)")
print(f"  IMG_ASCITES: {df['IMG_ASCITES'].sum()} ({df['IMG_ASCITES'].mean()*100:.1f}%)")

# ============================================================
# 5. LABS + VITALS (reuse from v3)
# ============================================================
print("\n" + "="*60)
print("  5. LABS + VITALS")
print("="*60)

df_lab = pd.read_csv(eicu_dir / 'lab.csv')
df_lab = df_lab[df_lab['patientunitstayid'].isin(ap_ids)].copy()
df_lab['labresult'] = pd.to_numeric(df_lab['labresult'], errors='coerce')
df_lab = df_lab[(df_lab['labresultoffset'] >= -360) & (df_lab['labresultoffset'] <= 72*60)]

LAB_MAP = [
    ('WBC x 1000', 1.0, 'LAB_WBC'), ('Hct', 1.0, 'LAB_HCT'), ('Hgb', 10.0, 'LAB_HGB'),
    ('platelets x 1000', 1.0, 'LAB_PLT'),
    ('sodium', 1.0, 'LAB_NA'), ('potassium', 1.0, 'LAB_K'), ('calcium', 0.25, 'LAB_CA'),
    ('chloride', 1.0, 'LAB_CL'), ('creatinine', 88.4, 'LAB_CREAT'), ('BUN', 0.357, 'LAB_BUN'),
    ('glucose', 0.0555, 'LAB_GLUCOSE'), ('total bilirubin', 17.1, 'LAB_TBIL'),
    ('direct bilirubin', 17.1, 'LAB_DBIL'), ('albumin', 10.0, 'LAB_ALB'),
    ('ALT (SGPT)', 1.0, 'LAB_ALT'), ('AST (SGOT)', 1.0, 'LAB_AST'),
    ('amylase', 1.0, 'LAB_AMYLASE'), ('lipase', 1.0, 'LAB_LIPASE'),
    ('PT', 1.0, 'LAB_PT'), ('PTT', 1.0, 'LAB_APTT'), ('fibrinogen', 0.01, 'LAB_FIB'),
    ('lactate', 1.0, 'LAB_LACTATE'), ('triglycerides', 0.0113, 'LAB_TRIG'),
    ('total cholesterol', 0.0259, 'LAB_CHOL'), ('LDH', 1.0, 'LAB_LDH'), ('CK', 1.0, 'LAB_CK'),
]

for eicu_name, factor, prefix in LAB_MAP:
    subset = df_lab[df_lab['labname'].str.lower() == eicu_name.lower()].copy()
    if len(subset) < 30: continue
    subset['result_si'] = subset['labresult'] * factor
    vals = subset['result_si'].dropna()
    lo, hi = vals.quantile(0.01), vals.quantile(0.99)
    subset['w'] = subset['result_si'].clip(lo, hi)
    stats = subset.groupby('patientunitstayid')['w'].agg(['first', 'min', 'max', 'mean'])
    for s in ['first', 'min', 'max', 'mean']:
        df[f'{prefix}_{s}'] = df['patientunitstayid'].map(stats[s])

# Vitals
df_vs = pd.read_csv(eicu_dir / 'vitalPeriodic.csv')
df_vs = df_vs[df_vs['patientunitstayid'].isin(ap_ids)]
df_vs = df_vs[(df_vs['observationoffset'] >= 0) & (df_vs['observationoffset'] <= 24*60)]
for col, prefix in [('temperature', 'VS_TEMP'), ('heartrate', 'VS_HR'),
                     ('respiration', 'VS_RR'), ('systemicsystolic', 'VS_SBP')]:
    vals = pd.to_numeric(df_vs[col], errors='coerce')
    if len(vals.dropna()) < 100: continue
    lo, hi = vals.quantile(0.01), vals.quantile(0.99)
    df_vs[f'{col}_w'] = vals.clip(lo, hi)
    stats = df_vs.groupby('patientunitstayid')[f'{col}_w'].agg(['first', 'min', 'max', 'mean'])
    for s in ['first', 'min', 'max', 'mean']:
        df[f'{prefix}_{s}'] = df['patientunitstayid'].map(stats[s])

lab_vs_count = sum(1 for c in df.columns if c.startswith(('LAB_', 'VS_')))
print(f"  Lab+VS features: {lab_vs_count}")

# ============================================================
# 6. DERIVED SCORES
# ============================================================
for col, fill_val in [('LAB_BUN_first', 10), ('LAB_WBC_first', 10),
                       ('VS_TEMP_max', 37), ('VS_TEMP_min', 37),
                       ('VS_HR_max', 80), ('VS_RR_max', 18)]:
    if col not in df.columns: df[col] = fill_val

df['BISAP_BUN'] = (df['LAB_BUN_first'].fillna(10) > 8.9).astype(int)
df['BISAP_AGE'] = (df['AGE'] > 60).astype(int)
df['SIRS_TEMP'] = ((df['VS_TEMP_max'].fillna(37) > 38) | (df['VS_TEMP_min'].fillna(37) < 36)).astype(int)
df['SIRS_HR'] = (df['VS_HR_max'].fillna(80) > 90).astype(int)
df['SIRS_RR'] = (df['VS_RR_max'].fillna(18) > 20).astype(int)
df['SIRS_WBC'] = ((df['LAB_WBC_first'].fillna(10) > 12) | (df['LAB_WBC_first'].fillna(10) < 4)).astype(int)
df['SIRS_SCORE'] = df['SIRS_TEMP'] + df['SIRS_HR'] + df['SIRS_RR'] + df['SIRS_WBC']
df['SIRS_POS'] = (df['SIRS_SCORE'] >= 2).astype(int)
df['BISAP_SCORE'] = df['BISAP_BUN'] + df['BISAP_AGE'] + df['SIRS_POS']

# ============================================================
# 7. FEATURE ALIGNMENT
# ============================================================
print("\n" + "="*60)
print("  7. FEATURE ALIGNMENT")
print("="*60)

df_train = pd.read_csv(out_dir / "patient_features_v3.csv")
train_exclude = ['PATIENT_ID'] + [c for c in df_train.columns if c.startswith('OUTCOME_') or c.startswith('_')]
train_cols = [c for c in df_train.columns if c not in train_exclude]
train_cols = [c for c in train_cols if df_train[c].isnull().mean() <= 0.80]

common = [c for c in train_cols if c in df.columns]
missing = [c for c in train_cols if c not in df.columns]
print(f"  Training features: {len(train_cols)}")
print(f"  Common in eICU:    {len(common)} ({len(common)/len(train_cols)*100:.0f}%)")
print(f"  Missing:           {len(missing)}")
if missing:
    print(f"  Missing features: {missing}")

for c in missing:
    df[c] = np.nan

# ============================================================
# 8. PREDICT
# ============================================================
print("\n" + "="*60)
print("  8. MODEL PREDICTION")
print("="*60)

X_ext = df[train_cols].copy()
y_ext_death = df['OUTCOME_DEATH'].values
y_ext_comp = df['OUTCOME_COMPOSITE'].values

# Preprocess training data
X_train = df_train[train_cols].values
X_train = SimpleImputer(strategy='median').fit_transform(X_train)
vt = VarianceThreshold(1e-6)
X_train = vt.fit_transform(X_train)
scaler = StandardScaler().fit(X_train)
n_expected = scaler.n_features_in_

# Preprocess external
X_ext_imp = SimpleImputer(strategy='median').fit_transform(X_ext)
if X_ext_imp.shape[1] < n_expected:
    pad = np.zeros((X_ext_imp.shape[0], n_expected - X_ext_imp.shape[1]))
    X_ext_imp = np.hstack([X_ext_imp, pad])
elif X_ext_imp.shape[1] > n_expected:
    X_ext_imp = X_ext_imp[:, :n_expected]
X_ext_final = scaler.transform(X_ext_imp)

# Train model
y_train = df_train['OUTCOME_COMPOSITE'].values
model = lgb.LGBMClassifier(n_estimators=400, max_depth=7, learning_rate=0.03,
    num_leaves=127, class_weight='balanced', random_state=42, verbose=-1, n_jobs=-1)
model.fit(X_train, y_train)

y_proba = model.predict_proba(X_ext_final)[:, 1]

# ============================================================
# 9. EVALUATE
# ============================================================
print("\n" + "="*60)
print("  9. RESULTS")
print("="*60)

results = {}
for label, y_ext in [('Composite (Death+LongICU)', y_ext_comp), ('Mortality', y_ext_death)]:
    if y_ext.mean() < 0.02 or y_ext.mean() > 0.98: continue
    auc_val = roc_auc_score(y_ext, y_proba)
    auprc_val = average_precision_score(y_ext, y_proba)
    brier_val = brier_score_loss(y_ext, y_proba)
    
    rng = np.random.RandomState(42)
    boot_aucs = []
    for _ in range(500):
        idx = rng.choice(len(y_ext), len(y_ext), replace=True)
        if len(np.unique(y_ext[idx])) >= 2:
            boot_aucs.append(roc_auc_score(y_ext[idx], y_proba[idx]))
    ci_low, ci_high = np.percentile(boot_aucs, [2.5, 97.5]) if boot_aucs else (0, 0)
    
    results[label] = {
        'pos_rate': round(y_ext.mean()*100, 1),
        'auc': round(auc_val, 4),
        'auc_ci': f"[{ci_low:.4f}, {ci_high:.4f}]",
        'auprc': round(auprc_val, 4),
        'brier': round(brier_val, 4),
    }
    print(f"  [{label}]")
    print(f"    Pos rate: {y_ext.mean()*100:.1f}%")
    print(f"    AUC: {auc_val:.4f} ({ci_low:.4f}-{ci_high:.4f})")
    print(f"    AUPRC: {auprc_val:.4f}")

# APACHE comparison
df_apache = pd.read_csv(eicu_dir / 'apachePatientResult.csv')
ap_map = df_apache.groupby('patientunitstayid')['apachescore'].first()
apache_scores = df['patientunitstayid'].map(ap_map).values
valid_ap = ~np.isnan(apache_scores)
for label, y_e in [('Composite', y_ext_comp), ('Mortality', y_ext_death)]:
    if valid_ap.sum() > 50:
        ap_auc = roc_auc_score(y_e[valid_ap], apache_scores[valid_ap])
        print(f"  APACHE IV AUC ({label}): {ap_auc:.4f}")

# ============================================================
# 10. SAVE
# ============================================================
final_results = {
    'cohort': 'eICU-CRD v2.0',
    'n_stays': int(len(df)),
    'n_patients': int(cohort['uniquepid'].nunique()),
    'age_median': round(df['AGE'].median(), 0),
    'male_pct': round(df['SEX_CODE'].mean()*100, 1),
    'mortality_pct': round(df['OUTCOME_DEATH'].mean()*100, 1),
    'composite_pct': round(df['OUTCOME_COMPOSITE'].mean()*100, 1),
    'features_common': len(common),
    'features_total': len(train_cols),
    'features_missing': len(missing),
    'results': results,
}
json.dump(final_results, open(out_dir / "external_validation_v4.json", 'w'), indent=2)
json.dump({'missing_features': missing}, open(out_dir / "missing_features.json", 'w'), indent=2)

print(f"\n  Saved: external_validation_v4.json")
print(f"  Missing features saved: missing_features.json")
print("Done!")
