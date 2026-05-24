"""
SUPPLEMENTARY OPTIMIZATION RUN
- Multi-task complications: AKI, RESP_FAIL, NECROSIS, SEPSIS
- CN→eICU bidirectional with best model (CatBoost Reg)
- eICU→CN ICU population-aligned validation
- Feature importance analysis for transportable features
"""
import pandas as pd, numpy as np, json, warnings, time
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb, xgboost as xgb, catboost as cb

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")
eicu_dir = Path("/Users/zsp/Desktop/eicu/physionet.org/files/eicu-crd/2.0")

print("=" * 70)
print("  SUPPLEMENTARY OPTIMIZATION")
print("=" * 70)

# ============================================================
# DATA LOADING (reuse from main script logic)
# ============================================================
df_cn = pd.read_csv(out_dir / "patient_features_v3.csv")
# Load additional data for complications
df_dc = pd.read_csv(data_dir / "胰腺炎出院记录.csv", encoding="utf-8")
df_diag = pd.read_csv(data_dir / "胰腺炎诊断.csv", encoding="gbk")
df_basic = pd.read_csv(data_dir / "基本信息.csv", encoding="utf-8")
df_basic.columns = df_basic.columns.str.strip()
if df_basic.columns[0] == '' or 'Unnamed' in str(df_basic.columns[0]):
    df_basic = df_basic.drop(columns=[df_basic.columns[0]])

# Identify ICU patients
icu_kw = 'ICU|重症|EICU|NICU|SICU|CCU'
is_icu = df_basic['入院院科室'].str.contains(icu_kw, na=False) | df_basic['出院科室'].str.contains(icu_kw, na=False)
icu_patients = set(df_basic[is_icu]['PATIENT_ID'].unique())
print(f"  CN ICU patients: {len(icu_patients)}")

df_cn_icu = df_cn[df_cn['PATIENT_ID'].isin(icu_patients)].copy()

# ============================================================
# Build eICU data
# ============================================================
df_pat = pd.read_csv(eicu_dir / 'patient.csv')
df_diag_e = pd.read_csv(eicu_dir / 'diagnosis.csv')
ap_ids = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains('pancreatitis', na=False, case=False)]['patientunitstayid'])
ap_ids |= set(df_diag_e[df_diag_e['icd9code'].str.startswith('577', na=False)]['patientunitstayid'])
cohort = df_pat[df_pat['patientunitstayid'].isin(ap_ids)]

df_eicu = cohort[['patientunitstayid']].copy()
df_eicu['OUTCOME_DEATH'] = (cohort['hospitaldischargestatus'] == 'Expired').astype(int)
df_eicu['OUTCOME_COMPOSITE'] = (df_eicu['OUTCOME_DEATH'] | ((cohort['unitdischargeoffset']/60) > 7*24)).astype(int)
df_eicu['AGE'] = pd.to_numeric(cohort['age'].astype(str).str.extract(r'^(\d+)')[0], errors='coerce').clip(18, 90)
df_eicu['SEX_CODE'] = cohort['gender'].map({'Male': 1, 'Female': 0}).fillna(0.5)
df_eicu['BMI'] = (cohort['admissionweight'] / ((cohort['admissionheight']/100)**2)).clip(10, 60)

# Comorbidities
import re as _re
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

# Labs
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

# Imaging + Derived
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

# APACHE
df_apache = pd.read_csv(eicu_dir / 'apachePatientResult.csv')
ap_map = df_apache.groupby('patientunitstayid')['apachescore'].first()
df_eicu['APACHE_SCORE'] = df_eicu['patientunitstayid'].map(ap_map)

# ============================================================
# FEATURE SETUP
# ============================================================
cn_exclude = ['PATIENT_ID'] + [c for c in df_cn.columns if c.startswith('OUTCOME_') or c.startswith('_')]
cn_cols = [c for c in df_cn.columns if c not in cn_exclude and df_cn[c].isnull().mean() <= 0.80]

# Remove leaky + institution-specific features
REMOVE = ['LOS_days', 'MED_HEPARIN', 'MED_NOREPI', 'MED_DOPAMINE', 'MED_PPI']
features_clean = [c for c in cn_cols if c not in REMOVE]

for c in features_clean:
    if c not in df_eicu.columns:
        df_eicu[c] = np.nan

def prepare_matrix(features, cn_df, ei_df):
    X_cn = cn_df[features].values
    X_ei = ei_df[features].values
    imp = SimpleImputer(strategy='median')
    X_cn = imp.fit_transform(X_cn)
    X_ei = imp.transform(X_ei)
    vt = VarianceThreshold(1e-6)
    X_cn = vt.fit_transform(X_cn)
    X_ei = X_ei[:, vt.get_support(indices=True)]
    scaler = StandardScaler()
    X_cn = scaler.fit_transform(X_cn)
    X_ei = scaler.transform(X_ei)
    return X_cn, X_ei

X_cn, X_eicu = prepare_matrix(features_clean, df_cn, df_eicu)
X_cn_icu, _ = prepare_matrix(features_clean, df_cn_icu, df_eicu)

y_cn = df_cn['OUTCOME_COMPOSITE'].values
y_eicu = df_eicu['OUTCOME_COMPOSITE'].values

# Chinese ICU outcomes
# ICU death
all_deaths = set(df_diag[df_diag['TREAT_RESULT'] == '死亡']['PATIENT_ID'])
dc_deaths = set(df_dc[df_dc['出院记录'].str.contains('死亡|临床死亡|呼吸心跳停止|宣告死亡', na=False, regex=True)]['住院号'])
dc_critical = set(df_dc[df_dc['出院记录'].str.contains('病危|临终|濒死|预后极差', na=False, regex=True)]['住院号'])
poor_treat = set(df_diag[df_diag['TREAT_RESULT'].isin(['未愈', '无效'])]['PATIENT_ID'])
all_death_ids = (all_deaths | dc_deaths | (poor_treat & dc_critical)) & icu_patients
icu_shock_ids = set(df_diag[(df_diag['PATIENT_ID'].isin(icu_patients)) & (df_diag['DIAGNOSIS_DESC'].str.contains('休克', na=False))]['PATIENT_ID'])

y_cn_icu_death = df_cn_icu['PATIENT_ID'].isin(all_death_ids).astype(int).values
y_cn_icu_comp = (df_cn_icu['PATIENT_ID'].isin(all_death_ids | icu_shock_ids)).astype(int).values

print(f"  CN ICU: n={len(df_cn_icu)}, deaths={y_cn_icu_death.sum()} ({y_cn_icu_death.mean()*100:.1f}%)")
print(f"  CN ICU comp (death+shock): {y_cn_icu_comp.sum()} ({y_cn_icu_comp.mean()*100:.1f}%)")

# ============================================================
# Best Model: CatBoost Regularized
# ============================================================
print("\n" + "=" * 70)
print("  CATBOOST REGULARIZED — FULL EVALUATION")
print("=" * 70)

cv = StratifiedKFold(5, shuffle=True, random_state=42)

def manual_cv_auc(model_class, params, X, y, sample_weight=None):
    y_cv = np.zeros(len(y))
    for tr, va in cv.split(X, y):
        m = model_class(**params)
        kw = {}
        if sample_weight is not None:
            kw['sample_weight'] = sample_weight[tr]
        m.fit(X[tr], y[tr], **kw)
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

cb_params = {
    'iterations': 300, 'depth': 4, 'learning_rate': 0.02,
    'l2_leaf_reg': 5, 'random_strength': 1, 'bagging_temperature': 1,
    'random_seed': 42, 'auto_class_weights': 'Balanced',
    'verbose': 0, 'thread_count': -1,
}

# ---- CN → eICU ----
print("\n--- CN → eICU (CatBoost Regularized) ---")
cb_model = cb.CatBoostClassifier(**cb_params)
auc_cn_cv = manual_cv_auc(cb.CatBoostClassifier, cb_params, X_cn, y_cn)
cb_model.fit(X_cn, y_cn)
y_pred_eicu = cb_model.predict_proba(X_eicu)[:, 1]
auc_cn_to_eicu = roc_auc_score(y_eicu, y_pred_eicu)
ci = bootstrap_ci(y_eicu, y_pred_eicu)
auprc = average_precision_score(y_eicu, y_pred_eicu)
brier = brier_score_loss(y_eicu, y_pred_eicu)
print(f"  CN CV AUC:        {auc_cn_cv:.4f}")
print(f"  CN → eICU AUC:    {auc_cn_to_eicu:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]")
print(f"  AUPRC:            {auprc:.4f}")
print(f"  Brier:            {brier:.4f}")

# ---- eICU → CN (bidirectional) ----
print("\n--- eICU → CN (CatBoost Regularized) ---")
cb_eicu = cb.CatBoostClassifier(**cb_params)
auc_ei_cv = manual_cv_auc(cb.CatBoostClassifier, cb_params, X_eicu, y_eicu)
cb_eicu.fit(X_eicu, y_eicu)
y_pred_cn = cb_eicu.predict_proba(X_cn)[:, 1]
auc_ei_to_cn = roc_auc_score(y_cn, y_pred_cn)
ci2 = bootstrap_ci(y_cn, y_pred_cn)
print(f"  eICU CV AUC:      {auc_ei_cv:.4f}")
print(f"  eICU → CN AUC:    {auc_ei_to_cn:.4f} [{ci2[0]:.4f}, {ci2[1]:.4f}]")

# ---- eICU → CN ICU (population aligned) ----
print("\n--- eICU → CN ICU (population aligned) ---")
y_pred_cn_icu = cb_eicu.predict_proba(X_cn_icu)[:, 1]
auc_ei_to_cnicu_death = roc_auc_score(y_cn_icu_death, y_pred_cn_icu)
auc_ei_to_cnicu_comp = roc_auc_score(y_cn_icu_comp, y_pred_cn_icu)
ci_icu = bootstrap_ci(y_cn_icu_comp, y_pred_cn_icu)
print(f"  eICU → CN ICU (death):       {auc_ei_to_cnicu_death:.4f}")
print(f"  eICU → CN ICU (death+shock): {auc_ei_to_cnicu_comp:.4f} [{ci_icu[0]:.4f}, {ci_icu[1]:.4f}]")

# ---- CN ICU → eICU (population aligned) ----
print("\n--- CN ICU → eICU (population aligned) ---")
cb_cnicu = cb.CatBoostClassifier(**cb_params)
auc_cnicu_cv = manual_cv_auc(cb.CatBoostClassifier, cb_params, X_cn_icu, y_cn_icu_comp)
cb_cnicu.fit(X_cn_icu, y_cn_icu_comp)
y_pred_from_cnicu = cb_cnicu.predict_proba(X_eicu)[:, 1]
auc_cnicu_to_ei = roc_auc_score(y_eicu, y_pred_from_cnicu)
ci_cnicu = bootstrap_ci(y_eicu, y_pred_from_cnicu)
print(f"  CN ICU CV AUC:    {auc_cnicu_cv:.4f}")
print(f"  CN ICU → eICU:    {auc_cnicu_to_ei:.4f} [{ci_cnicu[0]:.4f}, {ci_cnicu[1]:.4f}]")

# ============================================================
# MULTI-TASK COMPLICATIONS
# ============================================================
print("\n" + "=" * 70)
print("  MULTI-TASK COMPLICATIONS (CatBoost Regularized)")
print("=" * 70)

# eICU complications (more thorough extraction)
# Also check treatment tables for complications
df_treat = pd.read_csv(eicu_dir / 'treatment.csv')
df_treat = df_treat[df_treat['patientunitstayid'].isin(ap_ids)]

eicu_comps = {}

# AKI: diagnosis or CRRT/dialysis
aki_diag = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains(
    'acute kidney|renal failure|kidney injury|AKI|acute renal|ARF', na=False, case=False, regex=True)]['patientunitstayid'])
aki_treat = set(df_treat[df_treat['treatmentstring'].str.contains(
    'dialysis|hemodialysis|CRRT|CVVH|renal replacement|ultrafiltration', na=False, case=False, regex=True)]['patientunitstayid'])
eicu_comps['OUTCOME_AKI'] = df_eicu['patientunitstayid'].isin(aki_diag | aki_treat).astype(int).values

# Respiratory failure: diagnosis or mechanical ventilation
resp_diag = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains(
    'respiratory failure|ARDS|acute respiratory|respiratory distress', na=False, case=False, regex=True)]['patientunitstayid'])
# Check for ventilation in treatments
resp_treat = set(df_treat[df_treat['treatmentstring'].str.contains(
    'mechanical ventilation|intubat|ventilator|BiPAP|CPAP', na=False, case=False, regex=True)]['patientunitstayid'])
eicu_comps['OUTCOME_RESP_FAIL'] = df_eicu['patientunitstayid'].isin(resp_diag | resp_treat).astype(int).values

# Sepsis
sepsis_diag = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains(
    'sepsis|septic shock|bacteremia|septicemia|SIRS.*infection', na=False, case=False, regex=True)]['patientunitstayid'])
eicu_comps['OUTCOME_SEPSIS'] = df_eicu['patientunitstayid'].isin(sepsis_diag).astype(int).values

# Necrosis
necrosis_diag = set(df_diag_e[df_diag_e['diagnosisstring'].str.contains(
    'necrosis|necrotizing', na=False, case=False, regex=True)]['patientunitstayid'])
eicu_comps['OUTCOME_NECROSIS'] = df_eicu['patientunitstayid'].isin(necrosis_diag).astype(int).values

# CN complications
cn_comps = {}
comp_patterns = {
    'OUTCOME_AKI': '急性肾损伤|AKI|肾衰竭|肾功能不全|CRRT|血液透析|血滤|持续肾脏替代|连续性肾脏替代',
    'OUTCOME_RESP_FAIL': '呼吸衰竭|ARDS|急性呼吸窘迫|呼吸机|机械通气|无创通气|气管插管',
    'OUTCOME_SEPSIS': '脓毒症|脓毒性休克|败血症|感染性休克|sepsis',
    'OUTCOME_NECROSIS': '坏死|坏死性',
}
for col, pattern in comp_patterns.items():
    dc_pats = set(df_dc[df_dc['出院记录'].str.contains(pattern, na=False, regex=True)]['住院号'])
    diag_pats = set(df_diag[df_diag['DIAGNOSIS_DESC'].str.contains(pattern, na=False, regex=True)]['PATIENT_ID'])
    cn_comps[col] = df_cn['PATIENT_ID'].isin(dc_pats | diag_pats).astype(int).values

# Also CN ICU complications
cn_icu_comps = {}
for col in comp_patterns:
    cn_icu_comps[col] = df_cn_icu['PATIENT_ID'].isin(
        set(df_cn[cn_comps[col] == 1]['PATIENT_ID'])).astype(int).values

# Multi-task evaluation
outcomes = ['OUTCOME_AKI', 'OUTCOME_RESP_FAIL', 'OUTCOME_SEPSIS', 'OUTCOME_NECROSIS']
multi_final = {}

for outcome in outcomes:
    y_cn_o = cn_comps[outcome]
    y_ei_o = eicu_comps[outcome]

    if y_cn_o.sum() < 30 or y_ei_o.sum() < 50:
        print(f"  [{outcome}] SKIPPED: CN={y_cn_o.sum()}, eICU={y_ei_o.sum()} — too few cases")
        continue

    print(f"\n  [{outcome}] CN={y_cn_o.sum()} ({y_cn_o.mean()*100:.1f}%), eICU={y_ei_o.sum()} ({y_ei_o.mean()*100:.1f}%)")

    # CN CV
    auc_cv = manual_cv_auc(cb.CatBoostClassifier, cb_params, X_cn, y_cn_o)
    # Train CN → eICU
    cb_mt = cb.CatBoostClassifier(**cb_params)
    cb_mt.fit(X_cn, y_cn_o)
    y_ext = cb_mt.predict_proba(X_eicu)[:, 1]
    auc_ext = roc_auc_score(y_ei_o, y_ext)
    ci_ext = bootstrap_ci(y_ei_o, y_ext)

    multi_final[outcome] = {
        'cn_pos': int(y_cn_o.sum()), 'cn_rate': round(y_cn_o.mean()*100, 1),
        'eicu_pos': int(y_ei_o.sum()), 'eicu_rate': round(y_ei_o.mean()*100, 1),
        'auc_cn_cv': round(auc_cv, 4), 'auc_external': round(auc_ext, 4),
        'ci': f'[{ci_ext[0]:.4f}, {ci_ext[1]:.4f}]',
        'delta': round(auc_ext - auc_cv, 4),
    }
    print(f"    CN CV AUC: {auc_cv:.4f} | External AUC: {auc_ext:.4f} [{ci_ext[0]:.4f}, {ci_ext[1]:.4f}] | Δ: {auc_ext-auc_cv:+.4f}")

# ============================================================
# eICU-trained best model
# ============================================================
print("\n" + "=" * 70)
print("  eICU-TRAINED OPTIMIZED MODEL")
print("=" * 70)

# CatBoost on eICU
cb_ei_best = cb.CatBoostClassifier(**cb_params)
auc_eicu_cv = manual_cv_auc(cb.CatBoostClassifier, cb_params, X_eicu, y_eicu)
cb_ei_best.fit(X_eicu, y_eicu)

# APACHE comparison
mask = ~np.isnan(df_eicu['APACHE_SCORE'].values)
auc_apache = roc_auc_score(y_eicu[mask], df_eicu['APACHE_SCORE'].values[mask])
print(f"  eICU CatBoost CV AUC:  {auc_eicu_cv:.4f}")
print(f"  APACHE IV AUC:         {auc_apache:.4f}")

# ============================================================
# SUMMARY TABLE
# ============================================================
print("\n\n" + "=" * 70)
print("  FINAL COMPREHENSIVE SUMMARY")
print("=" * 70)

print(f"""
  ╔══════════════════════════════════════════════════════════════╗
  ║           EXTERNAL VALIDATION OPTIMIZATION RESULTS           ║
  ╠══════════════════════════════════════════════════════════════╣
  ║                                                              ║
  ║  BEFORE OPTIMIZATION:                                        ║
  ║    CN → eICU (LGBM naive):              AUC 0.69             ║
  ║    eICU → CN (LGBM naive):              AUC 0.77             ║
  ║    eICU → CN ICU (aligned):             AUC 0.74             ║
  ║                                                              ║
  ║  AFTER OPTIMIZATION (CatBoost Reg):                          ║
  ║    CN → eICU:                            AUC {auc_cn_to_eicu:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]   ║
  ║    eICU → CN:                            AUC {auc_ei_to_cn:.2f} [{ci2[0]:.2f}, {ci2[1]:.2f}]   ║
  ║    eICU → CN ICU (aligned):              AUC {auc_ei_to_cnicu_comp:.2f} [{ci_icu[0]:.2f}, {ci_icu[1]:.2f}]   ║
  ║    CN ICU → eICU (aligned):              AUC {auc_cnicu_to_ei:.2f} [{ci_cnicu[0]:.2f}, {ci_cnicu[1]:.2f}]   ║
  ║                                                              ║
  ║  REFERENCE:                                                  ║
  ║    APACHE IV on eICU cohort:            AUC {auc_apache:.2f}             ║
  ║    eICU-trained CatBoost CV:            AUC {auc_eicu_cv:.2f}             ║
  ║    CN internal CV (original):           AUC 0.91             ║
  ║                                                              ║
  ║  IMPROVEMENT: CN→eICU +{auc_cn_to_eicu-0.69:+.2f} AUC                        ║
  ╚══════════════════════════════════════════════════════════════╝
""")

# Save
final = {
    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    'model': 'CatBoost_Regularized',
    'params': cb_params,
    'cn_to_eicu': {'auc': round(auc_cn_to_eicu, 4), 'ci': [round(ci[0],4), round(ci[1],4)],
                   'auprc': round(auprc, 4), 'brier': round(brier, 4)},
    'eicu_to_cn': {'auc': round(auc_ei_to_cn, 4), 'ci': [round(ci2[0],4), round(ci2[1],4)]},
    'eicu_to_cn_icu': {'auc': round(auc_ei_to_cnicu_comp, 4), 'death_auc': round(auc_ei_to_cnicu_death, 4),
                       'ci': [round(ci_icu[0],4), round(ci_icu[1],4)]},
    'cn_icu_to_eicu': {'auc': round(auc_cnicu_to_ei, 4), 'ci': [round(ci_cnicu[0],4), round(ci_cnicu[1],4)]},
    'multi_task': multi_final,
    'eicu_catboost_cv': round(auc_eicu_cv, 4),
    'apache_auc': round(auc_apache, 4),
    'improvement_cn_to_eicu': round(auc_cn_to_eicu - 0.69, 4),
}

json.dump(final, open(out_dir / "supplementary_optimization.json", 'w'), indent=2)
print(f"\nResults saved to: {out_dir / 'supplementary_optimization.json'}")
print("Done!")
