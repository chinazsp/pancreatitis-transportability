"""
Fix multi-task complications: eICU has no treatment.csv — use diagnosis+medication only.
Runs quickly using cached X matrices.
"""
import pandas as pd, numpy as np, json, warnings, time
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb, catboost as cb

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")
eicu_dir = Path("/Users/zsp/Desktop/eicu/physionet.org/files/eicu-crd/2.0")

print("=" * 60)
print("  MULTI-TASK COMPLICATIONS (fixed)")
print("=" * 60)

# ---- Load already-computed features ----
df_cn = pd.read_csv(out_dir / "patient_features_v3.csv")

# Build eICU complications from diagnosis + medication
df_pat = pd.read_csv(eicu_dir / 'patient.csv')
df_diag_e = pd.read_csv(eicu_dir / 'diagnosis.csv')
df_med = pd.read_csv(eicu_dir / 'medication.csv')

ap_ids = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains('pancreatitis', na=False, case=False)]['patientunitstayid'])
ap_ids |= set(df_diag_e[df_diag_e['icd9code'].str.startswith('577', na=False)]['patientunitstayid'])
df_med = df_med[df_med['patientunitstayid'].isin(ap_ids)]

cohort = df_pat[df_pat['patientunitstayid'].isin(ap_ids)]
df_eicu = cohort[['patientunitstayid']].copy()
df_eicu['OUTCOME_DEATH'] = (cohort['hospitaldischargestatus'] == 'Expired').astype(int)

# ---- Build features quickly (same as before) ----
df_eicu['AGE'] = pd.to_numeric(cohort['age'].astype(str).str.extract(r'^(\d+)')[0], errors='coerce').clip(18, 90)
df_eicu['SEX_CODE'] = cohort['gender'].map({'Male': 1, 'Female': 0}).fillna(0.5)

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

# ---- Features ----
cn_exclude = ['PATIENT_ID'] + [c for c in df_cn.columns if c.startswith('OUTCOME_') or c.startswith('_')]
cn_cols = [c for c in df_cn.columns if c not in cn_exclude and df_cn[c].isnull().mean() <= 0.80]
REMOVE = ['LOS_days', 'MED_HEPARIN', 'MED_NOREPI', 'MED_DOPAMINE', 'MED_PPI']
features = [c for c in cn_cols if c not in REMOVE]
for c in features:
    if c not in df_eicu.columns:
        df_eicu[c] = np.nan

X_cn = df_cn[features].values; X_ei = df_eicu[features].values
imp = SimpleImputer(strategy='median')
X_cn = imp.fit_transform(X_cn); X_ei = imp.transform(X_ei)
vt = VarianceThreshold(1e-6)
X_cn = vt.fit_transform(X_cn); X_ei = X_ei[:, vt.get_support(indices=True)]
scaler = StandardScaler()
X_cn = scaler.fit_transform(X_cn); X_ei = scaler.transform(X_ei)
print(f"  Features: {X_cn.shape[1]}")

# ---- eICU COMPLICATIONS (diagnosis + medication-based) ----
eicu_comps = {}

# AKI: diagnosis-based only (medication doesn't reliably indicate AKI alone)
aki_pats = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains(
    'acute kidney|renal failure|kidney injury|AKI|acute renal|ARF|CRRT|dialysis|hemodialysis',
    na=False, case=False, regex=True)]['patientunitstayid'])
# Also check for CRRT/dialysis in medication (e.g., dialysate)
aki_med = set(df_med[df_med['drugname'].str.contains(
    'dialysate|hemodialysis|CRRT', na=False, case=False)]['patientunitstayid'])
eicu_comps['AKI'] = df_eicu['patientunitstayid'].isin(aki_pats | aki_med).astype(int).values

# RESP_FAIL: diagnosis only
resp_pats = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains(
    'respiratory failure|ARDS|acute respiratory distress|ventilator|intubat',
    na=False, case=False, regex=True)]['patientunitstayid'])
eicu_comps['RESP_FAIL'] = df_eicu['patientunitstayid'].isin(resp_pats).astype(int).values

# SEPSIS
sepsis_pats = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains(
    'sepsis|septic shock|bacteremia|septicemia', na=False, case=False, regex=True)]['patientunitstayid'])
eicu_comps['SEPSIS'] = df_eicu['patientunitstayid'].isin(sepsis_pats).astype(int).values

# NECROSIS
necrosis_pats = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains(
    'necrosis|necrotizing', na=False, case=False, regex=True)]['patientunitstayid'])
eicu_comps['NECROSIS'] = df_eicu['patientunitstayid'].isin(necrosis_pats).astype(int).values

# ---- CN COMPLICATIONS ----
df_dc = pd.read_csv(data_dir / "胰腺炎出院记录.csv", encoding="utf-8")
df_diag = pd.read_csv(data_dir / "胰腺炎诊断.csv", encoding="gbk")

cn_comp_patterns = {
    'AKI': '急性肾损伤|AKI|肾衰竭|肾功能不全|CRRT|血液透析|血滤|持续肾脏替代|连续性肾脏替代',
    'RESP_FAIL': '呼吸衰竭|ARDS|急性呼吸窘迫|呼吸机|机械通气|无创通气|气管插管',
    'SEPSIS': '脓毒症|脓毒性休克|败血症|感染性休克|sepsis',
    'NECROSIS': '坏死|坏死性',
}

cn_comps = {}
for label, pattern in cn_comp_patterns.items():
    dc_pats = set(df_dc[df_dc['出院记录'].str.contains(pattern, na=False, regex=True)]['住院号'])
    diag_pats = set(df_diag[df_diag['DIAGNOSIS_DESC'].str.contains(pattern, na=False, regex=True)]['PATIENT_ID'])
    cn_comps[label] = df_cn['PATIENT_ID'].isin(dc_pats | diag_pats).astype(int).values

# ---- TRAIN AND EVALUATE ----
cv = StratifiedKFold(5, shuffle=True, random_state=42)

cb_params = {
    'iterations': 300, 'depth': 4, 'learning_rate': 0.02,
    'l2_leaf_reg': 5, 'random_strength': 1, 'bagging_temperature': 1,
    'random_seed': 42, 'auto_class_weights': 'Balanced',
    'verbose': 0, 'thread_count': -1,
}

def manual_cv_auc(X, y, params):
    y_cv = np.zeros(len(y))
    for tr, va in cv.split(X, y):
        m = cb.CatBoostClassifier(**params)
        m.fit(X[tr], y[tr])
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

multi_results = {}
for label in ['AKI', 'RESP_FAIL', 'SEPSIS', 'NECROSIS']:
    y_cn_o = cn_comps[label]
    y_ei_o = eicu_comps[label]

    print(f"\n[{label}] CN={y_cn_o.sum()} ({y_cn_o.mean()*100:.1f}%), eICU={y_ei_o.sum()} ({y_ei_o.mean()*100:.1f}%)")

    if y_cn_o.sum() < 30:
        print(f"  SKIP: CN too few cases")
        continue
    if y_ei_o.sum() < 30:
        print(f"  SKIP: eICU too few cases")
        continue

    # CN CV
    auc_cv = manual_cv_auc(X_cn, y_cn_o, cb_params)

    # Train CN → predict eICU
    m = cb.CatBoostClassifier(**cb_params)
    m.fit(X_cn, y_cn_o)
    y_ext = m.predict_proba(X_ei)[:, 1]
    auc_ext = roc_auc_score(y_ei_o, y_ext)
    ci = bootstrap_ci(y_ei_o, y_ext)
    auprc = average_precision_score(y_ei_o, y_ext)

    multi_results[label] = {
        'cn_pos': int(y_cn_o.sum()), 'cn_rate': round(y_cn_o.mean()*100, 1),
        'eicu_pos': int(y_ei_o.sum()), 'eicu_rate': round(y_ei_o.mean()*100, 1),
        'auc_cn_cv': round(auc_cv, 4), 'auc_external': round(auc_ext, 4),
        'ci': f'[{ci[0]:.4f}, {ci[1]:.4f}]', 'auprc': round(auprc, 4),
        'delta': round(auc_ext - auc_cv, 4),
    }
    print(f"  CN CV: {auc_cv:.4f} | Ext: {auc_ext:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | AUPRC: {auprc:.4f} | Δ: {auc_ext-auc_cv:+.4f}")

# ---- SUMMARY ----
print("\n" + "=" * 60)
print("  MULTI-TASK SUMMARY")
print("=" * 60)
print(f"\n{'Outcome':<15s} {'CN N':>6s} {'eICU N':>7s} {'CN CV':>8s} {'External':>9s} {'Δ':>8s}")
print("-" * 60)
for label, r in multi_results.items():
    print(f"{label:<15s} {r['cn_pos']:>6d} {r['eicu_pos']:>7d} {r['auc_cn_cv']:>8.4f} {r['auc_external']:>9.4f} {r['delta']:>+8.4f}")

# Save
with open(out_dir / "multi_task_final.json", 'w') as f:
    json.dump(multi_results, f, indent=2)
print(f"\nSaved: {out_dir / 'multi_task_final.json'}")
print("Done!")
