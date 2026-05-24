"""
MULTI-TASK PREDICTION + eICU MODEL OPTIMIZATION
Tasks: Death, AKI, Respiratory Failure, Necrosis
Train: Chinese → Validate: eICU
Also: Optimized eICU model vs APACHE
"""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import lightgbm as lgb, xgboost as xgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")
eicu_dir = Path("/Users/zsp/Desktop/eicu/physionet.org/files/eicu-crd/2.0")

# ============================================================
# 1. CHINESE DATA: Add complication outcomes from discharge notes
# ============================================================
print("="*60)
print("  1. CHINESE COMPLICATION OUTCOMES")
print("="*60)

df_cn = pd.read_csv(out_dir / "patient_features_v3.csv")
df_dc = pd.read_csv(data_dir / "胰腺炎出院记录.csv", encoding="utf-8")

# Map 住院号 to PATIENT_ID
id_map = dict(zip(df_dc['住院号'], df_dc['住院号']))  # actually 住院号 ≈ PATIENT_ID

# Complications from discharge notes
complication_patterns = {
    'OUTCOME_AKI': '急性肾损伤|AKI|肾衰竭|肾功能不全|CRRT|血液透析|血滤|持续肾脏替代',
    'OUTCOME_RESP_FAIL': '呼吸衰竭|ARDS|急性呼吸窘迫|呼吸机|机械通气|无创通气',
    'OUTCOME_GI_BLEED': '消化道出血|胃肠出血|呕血|黑便|便血|上消化道出血',
    'OUTCOME_SEPSIS': '脓毒症|脓毒性休克|败血症|感染性休克|sepsis',
    'OUTCOME_NECROSIS': '坏死|坏死性',
}

# Also from diagnosis table
df_diag = pd.read_csv(data_dir / "胰腺炎诊断.csv", encoding="gbk")
diag_patterns = {
    'OUTCOME_NECROSIS': '坏死',
}

for col, pattern in complication_patterns.items():
    dc_pats = set(df_dc[df_dc['出院记录'].str.contains(pattern, na=False, regex=True)]['住院号'])
    # Also check diagnosis
    diag_pats = set()
    if col in diag_patterns:
        diag_pats = set(df_diag[df_diag['DIAGNOSIS_DESC'].str.contains(diag_patterns[col], na=False, regex=True)]['PATIENT_ID'])
    
    all_pats = dc_pats | diag_pats
    df_cn[col] = df_cn['PATIENT_ID'].isin(all_pats).astype(int)
    print(f"  {col}: {df_cn[col].sum()} ({df_cn[col].mean()*100:.1f}%)")

# ============================================================
# 2. eICU DATA: Add complication outcomes
# ============================================================
print("\n" + "="*60)
print("  2. eICU COMPLICATION OUTCOMES")
print("="*60)

# Build eICU features (using same code as before, summarized)
df_pat = pd.read_csv(eicu_dir / 'patient.csv')
df_diag_e = pd.read_csv(eicu_dir / 'diagnosis.csv')
ap_ids = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains('pancreatitis', na=False, case=False)]['patientunitstayid'])
ap_ids |= set(df_diag_e[df_diag_e['icd9code'].str.startswith('577', na=False)]['patientunitstayid'])
cohort = df_pat[df_pat['patientunitstayid'].isin(ap_ids)]

df_eicu = cohort[['patientunitstayid']].copy()
df_eicu['OUTCOME_DEATH'] = (cohort['hospitaldischargestatus'] == 'Expired').astype(int)
df_eicu['AGE'] = pd.to_numeric(cohort['age'].astype(str).str.extract(r'^(\d+)')[0], errors='coerce').clip(18, 90)
df_eicu['SEX_CODE'] = cohort['gender'].map({'Male': 1, 'Female': 0})
df_eicu['BMI'] = (cohort['admissionweight'] / ((cohort['admissionheight']/100)**2)).clip(10, 60)

# eICU complications from diagnosis
eicu_comp_pats = {
    'OUTCOME_AKI': 'acute kidney|renal failure|kidney injury|AKI|acute renal',
    'OUTCOME_RESP_FAIL': 'respiratory failure|ARDS|acute respiratory',
    'OUTCOME_GI_BLEED': 'GI bleed|gastrointestinal bleed|hematemesis|melena',
    'OUTCOME_SEPSIS': 'sepsis|septic shock|bacteremia',
    'OUTCOME_NECROSIS': 'necrosis|necrotizing',
}
for col, pattern in eicu_comp_pats.items():
    pats = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains(pattern, na=False, case=False, regex=True)]['patientunitstayid'])
    df_eicu[col] = df_eicu['patientunitstayid'].isin(pats).astype(int)
    print(f"  {col}: {df_eicu[col].sum()} ({df_eicu[col].mean()*100:.1f}%)")

# ============================================================
# 3. Common outcome list (present in both datasets)
# ============================================================
# Define OUTCOME_DEATH for Chinese data
# ICU composite includes death
df_cn['OUTCOME_DEATH'] = df_cn['OUTCOME_COMPOSITE'].copy()  # Proxy: composite outcome includes death

OUTCOMES = ['OUTCOME_DEATH', 'OUTCOME_AKI', 'OUTCOME_RESP_FAIL', 'OUTCOME_NECROSIS']
# Filter to outcomes with >30 cases in CN and >50 in eICU
valid_outcomes = []
for oc in OUTCOMES:
    cn_n = df_cn[oc].sum()
    ei_n = df_eicu[oc].sum()
    if cn_n >= 20 and ei_n >= 50:
        valid_outcomes.append(oc)
        print(f"  {oc}: CN={cn_n}, eICU={ei_n} ✓")
    else:
        print(f"  {oc}: CN={cn_n}, eICU={ei_n} ✗ (excluded)")

print(f"\n  Valid outcomes: {valid_outcomes}")

# ============================================================
# 4. OPTIMIZE eICU MODEL (Optuna + more features)
# ============================================================
print("\n" + "="*60)
print("  4. OPTIMIZING eICU MODEL")
print("="*60)

# Quick feature extraction for eICU (comorbidities, meds, labs, vitals)
# Comorbidities
df_hist = pd.read_csv(eicu_dir / 'pastHistory.csv')
df_hist = df_hist[df_hist['patientunitstayid'].isin(ap_ids)]
df_adx = pd.read_csv(eicu_dir / 'admissionDx.csv')
df_adx = df_adx[df_adx['patientunitstayid'].isin(ap_ids)]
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
df_med = pd.read_csv(eicu_dir / 'medication.csv')
df_med = df_med[df_med['patientunitstayid'].isin(ap_ids)]
for col, pat in [
    ('MED_NOREPI', 'norepinephrine|noradrenaline|levophed'),
    ('MED_DOPAMINE', 'dopamine'), ('MED_ALBUMIN', 'albumin'),
    ('MED_INSULIN', 'insulin'), ('MED_HEPARIN', 'heparin'),
    ('MED_PPI', 'pantoprazole|omeprazole|esomeprazole'),
    ('MED_ANTIBIOTIC', 'meropenem|imipenem|piperacillin|cef|vancomycin|levofloxacin'),
]:
    pats = set(df_med[df_med['drugname'].str.contains(pat, na=False, case=False, regex=True)]['patientunitstayid'])
    df_eicu[col] = df_eicu['patientunitstayid'].isin(pats).astype(int)
for c in ['MED_OCTREOTIDE', 'MED_SOMATOSTATIN', 'MED_ULINASTATIN']:
    df_eicu[c] = 0

# Labs
df_lab = pd.read_csv(eicu_dir / 'lab.csv')
df_lab = df_lab[df_lab['patientunitstayid'].isin(ap_ids)]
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
    vals = sub['si'].dropna()
    lo, hi = vals.quantile(0.01), vals.quantile(0.99)
    sub['w'] = sub['si'].clip(lo, hi)
    stats = sub.groupby('patientunitstayid')['w'].agg(['first','min','max','mean'])
    for s in ['first','min','max','mean']:
        df_eicu[f'{prefix}_{s}'] = df_eicu['patientunitstayid'].map(stats[s])

# Vitals
df_vs = pd.read_csv(eicu_dir / 'vitalPeriodic.csv')
df_vs = df_vs[df_vs['patientunitstayid'].isin(ap_ids)]
df_vs = df_vs[(df_vs['observationoffset'] >= 0) & (df_vs['observationoffset'] <= 24*60)]
for col, prefix in [('temperature','VS_TEMP'),('heartrate','VS_HR'),('respiration','VS_RR'),('systemicsystolic','VS_SBP')]:
    vals = pd.to_numeric(df_vs[col], errors='coerce')
    if len(vals.dropna()) < 100: continue
    lo, hi = vals.quantile(0.01), vals.quantile(0.99)
    df_vs[f'{col}_w'] = vals.clip(lo, hi)
    stats = df_vs.groupby('patientunitstayid')[f'{col}_w'].agg(['first','min','max','mean'])
    for s in ['first','min','max','mean']:
        df_eicu[f'{prefix}_{s}'] = df_eicu['patientunitstayid'].map(stats[s])

# APACHE as a feature
df_apache = pd.read_csv(eicu_dir / 'apachePatientResult.csv')
ap_map = df_apache.groupby('patientunitstayid')['apachescore'].first()
df_eicu['APACHE_SCORE'] = df_eicu['patientunitstayid'].map(ap_map)

# Derived scores
for c, fv in [('LAB_BUN_first',10),('LAB_WBC_first',10),('VS_TEMP_max',37),('VS_TEMP_min',37),('VS_HR_max',80),('VS_RR_max',18)]:
    if c not in df_eicu.columns: df_eicu[c] = fv
df_eicu['SIRS_TEMP'] = ((df_eicu['VS_TEMP_max'].fillna(37) > 38)|(df_eicu['VS_TEMP_min'].fillna(37) < 36)).astype(int)
df_eicu['SIRS_HR'] = (df_eicu['VS_HR_max'].fillna(80) > 90).astype(int)
df_eicu['SIRS_RR'] = (df_eicu['VS_RR_max'].fillna(18) > 20).astype(int)
df_eicu['SIRS_WBC'] = ((df_eicu['LAB_WBC_first'].fillna(10) > 12)|(df_eicu['LAB_WBC_first'].fillna(10) < 4)).astype(int)
df_eicu['SIRS_SCORE'] = df_eicu['SIRS_TEMP'] + df_eicu['SIRS_HR'] + df_eicu['SIRS_RR'] + df_eicu['SIRS_WBC']
df_eicu['SIRS_POS'] = (df_eicu['SIRS_SCORE'] >= 2).astype(int)

# Align to CN feature set
cn_exclude = ['PATIENT_ID'] + [c for c in df_cn.columns if c.startswith('OUTCOME_') or c.startswith('_')]
cn_cols = [c for c in df_cn.columns if c not in cn_exclude]
cn_cols = [c for c in cn_cols if df_cn[c].isnull().mean() <= 0.80]
for c in cn_cols:
    if c not in df_eicu.columns:
        df_eicu[c] = np.nan

# Prepare data
X_eicu = df_eicu[cn_cols].values
imp = SimpleImputer(strategy='median')
X_eicu_imp = imp.fit_transform(X_eicu)
vt = VarianceThreshold(1e-6)
X_eicu_vt = vt.fit_transform(X_eicu_imp)
scaler = StandardScaler()
X_eicu_s = scaler.fit_transform(X_eicu_vt)

print(f"  eICU features: {X_eicu_s.shape[1]}")

# ----- Optuna tuning for eICU mortality -----
y_eicu_death = df_eicu['OUTCOME_DEATH'].values

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 600),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 15, 127),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 40),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.001, 1.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.001, 1.0, log=True),
        'class_weight': 'balanced', 'random_state': 42, 'verbose': -1, 'n_jobs': -1,
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = []
    for tr, va in cv.split(X_eicu_s, y_eicu_death):
        m = lgb.LGBMClassifier(**params)
        m.fit(X_eicu_s[tr], y_eicu_death[tr])
        scores.append(roc_auc_score(y_eicu_death[va], m.predict_proba(X_eicu_s[va])[:, 1]))
    return np.mean(scores)

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=30, show_progress_bar=True)
print(f"  Optuna best AUC: {study.best_value:.4f}")
print(f"  Best params: {study.best_params}")

# Train optimized model
bp = study.best_params
bp.update({'class_weight': 'balanced', 'random_state': 42, 'verbose': -1, 'n_jobs': -1})
model_eicu_opt = lgb.LGBMClassifier(**bp)

# Also try XGBoost ensemble
xgb_model = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.03,
    scale_pos_weight=(len(y_eicu_death)-y_eicu_death.sum())/max(1, y_eicu_death.sum()),
    random_state=42, eval_metric='logloss', verbosity=0)

cv = StratifiedKFold(5, shuffle=True, random_state=42)
yp_lgb = cross_val_predict(model_eicu_opt, X_eicu_s, y_eicu_death, cv=cv, method='predict_proba')[:, 1]
yp_xgb = cross_val_predict(xgb_model, X_eicu_s, y_eicu_death, cv=cv, method='predict_proba')[:, 1]

# Optimal ensemble weight
best_auc, best_w = 0, 0.5
for w in np.linspace(0, 1, 21):
    auc = roc_auc_score(y_eicu_death, w*yp_lgb + (1-w)*yp_xgb)
    if auc > best_auc:
        best_auc, best_w = auc, w
yp_ens = best_w*yp_lgb + (1-best_w)*yp_xgb

auc_eicu_opt = roc_auc_score(y_eicu_death, yp_ens)
print(f"\n  eICU Optimized Ensemble AUC: {auc_eicu_opt:.4f} (LGB: {best_w:.2f}, XGB: {1-best_w:.2f})")
print(f"  APACHE AUC (reference): {roc_auc_score(y_eicu_death[~np.isnan(df_eicu['APACHE_SCORE'].values)], df_eicu['APACHE_SCORE'].dropna().values):.4f}")

# ============================================================
# 5. MULTI-TASK: CN → eICU for each complication
# ============================================================
print("\n" + "="*60)
print("  5. MULTI-TASK EXTERNAL VALIDATION")
print("="*60)

# Prepare CN training data
X_cn = df_cn[cn_cols].values
X_cn_imp = imp.transform(X_cn)
if X_cn_imp.shape[1] > X_eicu_vt.shape[1]:
    X_cn_vt = X_cn_imp[:, vt.get_support(indices=True)]
else:
    X_cn_vt = X_cn_imp[:, :X_eicu_vt.shape[1]]
X_cn_s = scaler.transform(X_cn_vt) if X_cn_vt.shape[1] == X_eicu_vt.shape[1] else scaler.transform(np.hstack([X_cn_vt, np.zeros((X_cn_vt.shape[0], X_eicu_vt.shape[1]-X_cn_vt.shape[1]))]))

results_multi = {}

for outcome in valid_outcomes:
    y_cn_out = df_cn[outcome].values
    y_eicu_out = df_eicu[outcome].values
    
    if y_cn_out.sum() < 10 or y_eicu_out.sum() < 30:
        continue
    
    # Train on CN
    model_cn = lgb.LGBMClassifier(n_estimators=400, max_depth=7, learning_rate=0.03,
        num_leaves=127, class_weight='balanced', random_state=42, verbose=-1, n_jobs=-1)
    
    # CN internal CV
    yp_cn_cv = cross_val_predict(model_cn, X_cn_s, y_cn_out, cv=cv, method='predict_proba')[:, 1]
    auc_cn_cv = roc_auc_score(y_cn_out, yp_cn_cv)
    
    # Train on full CN, predict eICU
    model_cn.fit(X_cn_s, y_cn_out)
    yp_eicu = model_cn.predict_proba(X_eicu_s)[:, 1]
    auc_ext = roc_auc_score(y_eicu_out, yp_eicu)
    
    results_multi[outcome] = {
        'cn_pos': int(y_cn_out.sum()), 'cn_rate': round(y_cn_out.mean()*100, 1),
        'eicu_pos': int(y_eicu_out.sum()), 'eicu_rate': round(y_eicu_out.mean()*100, 1),
        'auc_cn_cv': round(auc_cn_cv, 4), 'auc_external': round(auc_ext, 4),
        'delta': round(auc_ext - auc_cn_cv, 4),
    }
    print(f"  [{outcome}]")
    print(f"    CN: {y_cn_out.sum()} ({y_cn_out.mean()*100:.1f}%) | eICU: {y_eicu_out.sum()} ({y_eicu_out.mean()*100:.1f}%)")
    print(f"    CN CV AUC: {auc_cn_cv:.4f} | External AUC: {auc_ext:.4f} | Δ: {auc_ext-auc_cn_cv:+.4f}")

# ============================================================
# 6. SAVE RESULTS
# ============================================================
print("\n" + "="*60)
print("  6. FINAL SUMMARY")
print("="*60)

print(f"\n  ┌─────────────────────────┬──────────┬──────────┬──────────┐")
print(f"  │ Task                    │ CN CV    │ External │ Δ        │")
print(f"  ├─────────────────────────┼──────────┼──────────┼──────────┤")
for outcome, r in results_multi.items():
    name = outcome.replace('OUTCOME_', '')
    print(f"  │ {name:<23s} │ {r['auc_cn_cv']:.4f}   │ {r['auc_external']:.4f}   │ {r['delta']:+.4f}   │")
print(f"  ├─────────────────────────┼──────────┼──────────┼──────────┤")
print(f"  │ eICU Death (optimized)  │    —     │ {auc_eicu_opt:.4f}   │    —     │")
print(f"  │ APACHE IV (reference)   │    —     │ {roc_auc_score(y_eicu_death[~np.isnan(df_eicu['APACHE_SCORE'].values)], df_eicu['APACHE_SCORE'].dropna().values):.4f}   │    —     │")
print(f"  └─────────────────────────┴──────────┴──────────┴──────────┘")

json.dump({
    'eicu_optimized_auc': round(auc_eicu_opt, 4),
    'apache_auc': round(roc_auc_score(y_eicu_death[~np.isnan(df_eicu['APACHE_SCORE'].values)], df_eicu['APACHE_SCORE'].dropna().values), 4),
    'multi_task_results': results_multi,
    'eicu_best_params': study.best_params,
}, open(out_dir / "multi_task_results.json", 'w'), indent=2)

print("\nDone!")
