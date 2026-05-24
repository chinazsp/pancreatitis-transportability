"""
STEP 2: Refined outcome definition + baseline feature extraction
"""
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")

# ============================================================
# Load and merge
# ============================================================
df_basic = pd.read_csv(data_dir / "基本信息.csv", encoding="utf-8")
df_basic.columns = df_basic.columns.str.strip()
if df_basic.columns[0] == '' or df_basic.columns[0].startswith('Unnamed'):
    df_basic = df_basic.drop(columns=[df_basic.columns[0]])

df_basic['ADMISSION_DATE'] = pd.to_datetime(df_basic['ADMISSION_DATE_TIME'], format='mixed')
df_basic['DISCHARGE_DATE'] = pd.to_datetime(df_basic['DISCHARGE_DATE_TIME'], format='mixed')
df_basic['LOS_days'] = (df_basic['DISCHARGE_DATE'] - df_basic['ADMISSION_DATE']).dt.total_seconds() / 86400
df_basic['AGE'] = df_basic['ADMISSION_DATE'].dt.year - pd.to_datetime(df_basic['DATE_OF_BIRTH'], format='mixed').dt.year
df_basic['SEX_CODE'] = df_basic['SEX'].map({'男': 1, '女': 0})

# ============================================================
# REFINED OUTCOMES
# ============================================================
df_out = df_basic[['PATIENT_ID', 'VISIT_ID', 'AGE', 'SEX_CODE', 'LOS_days', 
                    '入院院科室', '出院科室', 'ADMISSION_DATE', 'DISCHARGE_DATE']].copy()

# --- Outcome 1: ICU admission ---
icu_keywords = ['ICU', '重症', 'EICU', 'NICU', 'SICU', 'CCU', 'MICU']
df_out['OUTCOME_ICU'] = df_out['入院院科室'].str.contains('|'.join(icu_keywords), na=False).astype(int)
# Also check if transferred to ICU
df_out['OUTCOME_ICU'] = df_out['OUTCOME_ICU'] | df_out['出院科室'].str.contains('|'.join(icu_keywords), na=False).astype(int)
df_out['OUTCOME_ICU'] = df_out['OUTCOME_ICU'].astype(int)
print(f"  ICU: {df_out['OUTCOME_ICU'].sum()} ({df_out['OUTCOME_ICU'].mean()*100:.1f}%)")

# --- Outcome 2: Severe pancreatitis (from multiple sources) ---
df_diag = pd.read_csv(data_dir / "胰腺炎诊断.csv", encoding="gbk")

# 2a: From diagnosis text
severe_kw = ['重症', '重型', '急性重症', '坏死性', 'SAP', '暴发性']
df_diag['sev_text'] = df_diag['DIAGNOSIS_DESC'].apply(
    lambda x: 1 if pd.notna(x) and any(kw in str(x) for kw in severe_kw) else 0
)

# 2b: From TREAT_RESULT
df_diag['sev_outcome'] = df_diag['TREAT_RESULT'].isin(['死亡', '未愈', '无效']).astype(int)

# Aggregate to patient level
diag_patient = df_diag.groupby('PATIENT_ID').agg(
    sev_text=('sev_text', 'max'),
    sev_outcome=('sev_outcome', 'max'),
    has_necrosis=('DIAGNOSIS_DESC', lambda x: x.str.contains('坏死', na=False).any().astype(int)),
    has_infection=('DIAGNOSIS_DESC', lambda x: x.str.contains('感染', na=False).any().astype(int)),
    has_shock=('DIAGNOSIS_DESC', lambda x: x.str.contains('休克', na=False).any().astype(int)),
).reset_index()

df_out = df_out.merge(diag_patient, on='PATIENT_ID', how='left')
for c in ['sev_text', 'sev_outcome', 'has_necrosis', 'has_infection', 'has_shock']:
    df_out[c] = df_out[c].fillna(0).astype(int)

print(f"  Severe (text): {df_out['sev_text'].sum()} ({df_out['sev_text'].mean()*100:.1f}%)")
print(f"  Necrosis: {df_out['has_necrosis'].sum()} ({df_out['has_necrosis'].mean()*100:.1f}%)")
print(f"  Shock: {df_out['has_shock'].sum()} ({df_out['has_shock'].mean()*100:.1f}%)")

# --- Outcome 3: Composite severity ---
df_out['OUTCOME_COMPOSITE'] = (
    (df_out['sev_text'] == 1) | 
    (df_out['OUTCOME_ICU'] == 1) | 
    (df_out['sev_outcome'] == 1) |
    (df_out['has_shock'] == 1)
).astype(int)
print(f"  Composite severity: {df_out['OUTCOME_COMPOSITE'].sum()} ({df_out['OUTCOME_COMPOSITE'].mean()*100:.1f}%)")

# --- Outcome 4: Prolonged LOS (>75th percentile) ---
los_75 = df_basic['LOS_days'].quantile(0.75)
df_out['OUTCOME_LOS_LONG'] = (df_out['LOS_days'] > los_75).astype(int)
print(f"  LOS > {los_75:.0f}d: {df_out['OUTCOME_LOS_LONG'].sum()} ({df_out['OUTCOME_LOS_LONG'].mean()*100:.1f}%)")

# ============================================================
# BASELINE FEATURES
# ============================================================
print("\nExtracting baseline features...")

# -- Age groups --
df_out['AGE_GROUP'] = pd.cut(df_out['AGE'], bins=[0, 40, 60, 80, 120], labels=['<40', '40-60', '60-80', '>80'])

# -- BMI from vital signs (if available) --
df_vs = pd.read_csv(data_dir / "体征.csv", encoding="gbk")
weight_records = df_vs[df_vs['RECORD_NAME'] == '体重']
height_records = df_vs[df_vs['RECORD_NAME'] == '身高']

# Get first weight/height per patient
weight_first = weight_records.groupby('PATIENT_ID')['RECORD_DATA'].first().reset_index()
weight_first.columns = ['PATIENT_ID', 'WEIGHT']
height_first = height_records.groupby('PATIENT_ID')['RECORD_DATA'].first().reset_index()
height_first.columns = ['PATIENT_ID', 'HEIGHT']

df_out = df_out.merge(weight_first, on='PATIENT_ID', how='left')
df_out = df_out.merge(height_first, on='PATIENT_ID', how='left')
df_out['WEIGHT'] = pd.to_numeric(df_out['WEIGHT'], errors='coerce')
df_out['HEIGHT'] = pd.to_numeric(df_out['HEIGHT'], errors='coerce')
df_out['BMI'] = df_out['WEIGHT'] / ((df_out['HEIGHT'] / 100) ** 2)
df_out['BMI'] = df_out['BMI'].clip(10, 60)  # Clip extreme values

print(f"  BMI available: {df_out['BMI'].notna().sum()} ({df_out['BMI'].notna().mean()*100:.1f}%)")

# -- Comorbidities from diagnosis --
comorbidity_map = {
    'COMORB_HYPERTENSION': '高血压',
    'COMORB_DIABETES': '糖尿病',
    'COMORB_CHOLELITHIASIS': '胆结石|胆囊结石',
    'COMORB_HYPERLIPIDEMIA': '高脂血|高血脂',
    'COMORB_CAD': '冠心病|冠状动脉',
    'COMORB_CKD': '肾病|肾功能不全|肾衰竭|肾衰',
    'COMORB_COPD': 'COPD|慢阻肺|慢性阻塞',
    'COMORB_LIVER': '肝硬化|肝炎|肝功能',
    'COMORB_ALCOHOL': '酒精|饮酒|酗酒',
}

for col, pattern in comorbidity_map.items():
    df_out[col] = df_diag[df_diag['DIAGNOSIS_DESC'].str.contains(pattern, na=False)]\
        .groupby('PATIENT_ID').size().gt(0).astype(int)
    df_out[col] = df_out[col].fillna(0).astype(int)
    if df_out[col].sum() > 0:
        print(f"  {col}: {df_out[col].sum()} ({df_out[col].mean()*100:.1f}%)")

# ============================================================
# SAVE
# ============================================================
# Keep one row per admission
print(f"\nFinal dataset: {df_out.shape[0]} rows × {df_out.shape[1]} cols")

outcome_cols = [c for c in df_out.columns if c.startswith('OUTCOME_')]
print(f"Outcome columns: {outcome_cols}")
for oc in outcome_cols:
    print(f"  {oc}: {df_out[oc].value_counts().to_dict()}")

df_out.to_csv(out_dir / "patient_features_baseline.csv", index=False)
print(f"\nSaved to patient_features_baseline.csv")
