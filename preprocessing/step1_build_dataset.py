"""
STEP 1: Build patient-level analysis dataset
- Link all data sources by patient ID
- Define outcome variables
- Extract baseline features
"""
import pandas as pd
import numpy as np
import re
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")
out_dir.mkdir(exist_ok=True)

# ============================================================
# 1. Load basic info
# ============================================================
print("Loading basic info...")
df_basic = pd.read_csv(data_dir / "基本信息.csv", encoding="utf-8")
df_basic.columns = df_basic.columns.str.strip()
# Drop the unnamed first column
if df_basic.columns[0] == '' or df_basic.columns[0].startswith('Unnamed'):
    df_basic = df_basic.drop(columns=[df_basic.columns[0]])

# Parse dates
df_basic['ADMISSION_DATE'] = pd.to_datetime(df_basic['ADMISSION_DATE_TIME'], format='mixed')
df_basic['DISCHARGE_DATE'] = pd.to_datetime(df_basic['DISCHARGE_DATE_TIME'], format='mixed')
df_basic['LOS_days'] = (df_basic['DISCHARGE_DATE'] - df_basic['ADMISSION_DATE']).dt.total_seconds() / 86400
df_basic['AGE'] = (df_basic['ADMISSION_DATE'].dt.year - pd.to_datetime(df_basic['DATE_OF_BIRTH'], format='mixed').dt.year)
df_basic['SEX_CODE'] = df_basic['SEX'].map({'男': 1, '女': 0})

print(f"  {len(df_basic)} records, {df_basic['PATIENT_ID'].nunique()} patients")

# ============================================================
# 2. Build outcome variables from diagnosis
# ============================================================
print("Building outcome variables...")

# Load diagnosis
df_diag = pd.read_csv(data_dir / "胰腺炎诊断.csv", encoding="gbk")

# Outcome 1: Death
death_patients = df_diag[df_diag['TREAT_RESULT'] == '死亡']['PATIENT_ID'].unique()
print(f"  Death: {len(death_patients)} patients")

# Outcome 2: Severe pancreatitis (from diagnosis text)
def is_severe(desc):
    if pd.isna(desc):
        return 0
    desc = str(desc)
    severe_kw = ['重症', '重型', '急性重症', '坏死性', 'SAP', '暴发性']
    return 1 if any(kw in desc for kw in severe_kw) else 0

df_diag['is_severe'] = df_diag['DIAGNOSIS_DESC'].apply(is_severe)
severe_patients = df_diag[df_diag['is_severe'] == 1]['PATIENT_ID'].unique()
print(f"  Severe (from diagnosis text): {len(severe_patients)} patients")

# Also check: TREAT_RESULT poor outcome
poor_outcome = df_diag[df_diag['TREAT_RESULT'].isin(['死亡', '未愈', '无效'])]['PATIENT_ID'].unique()
print(f"  Poor outcome (死亡+未愈+无效): {len(poor_outcome)} patients")

# Diagnosis-based severity markers
df_patient_outcomes = df_basic[['PATIENT_ID', 'VISIT_ID']].copy()
df_patient_outcomes['OUTCOME_DEATH'] = df_patient_outcomes['PATIENT_ID'].isin(death_patients).astype(int)
df_patient_outcomes['OUTCOME_SEVERE'] = df_patient_outcomes['PATIENT_ID'].isin(severe_patients).astype(int)
df_patient_outcomes['OUTCOME_POOR'] = df_patient_outcomes['PATIENT_ID'].isin(poor_outcome).astype(int)

# Add TREAT_RESULT details
treat_map = df_diag.groupby('PATIENT_ID')['TREAT_RESULT'].first().to_dict()
df_patient_outcomes['TREAT_RESULT'] = df_patient_outcomes['PATIENT_ID'].map(treat_map)

print(f"\n  Outcome distribution:")
print(f"  OUTCOME_DEATH: {df_patient_outcomes['OUTCOME_DEATH'].value_counts().to_dict()}")
print(f"  OUTCOME_SEVERE: {df_patient_outcomes['OUTCOME_SEVERE'].value_counts().to_dict()}")
print(f"  OUTCOME_POOR: {df_patient_outcomes['OUTCOME_POOR'].value_counts().to_dict()}")

# ============================================================
# 3. Check PATIENT_ID linkage across datasets
# ============================================================
print("\nChecking ID linkage...")

# Discharge notes have 住院号 not PATIENT_ID
df_dc = pd.read_csv(data_dir / "胰腺炎出院记录.csv", encoding="utf-8")
print(f"  出院记录 住院号: {df_dc['住院号'].nunique()} unique")
print(f"  基本信息 PATIENT_ID: {df_basic['PATIENT_ID'].nunique()} unique")

# Check overlap
dc_ids = set(df_dc['住院号'].unique())
basic_ids = set(df_basic['PATIENT_ID'].unique())
overlap = dc_ids & basic_ids
print(f"  Overlap: {len(overlap)} patients ({len(overlap)/len(dc_ids)*100:.1f}% of discharge notes)")
not_in_basic = dc_ids - basic_ids
print(f"  住院号 NOT in PATIENT_ID: {len(not_in_basic)}")

# 诊断.csv uses 住院号
df_diag2 = pd.read_csv(data_dir / "诊断.csv", encoding="gbk")
diag2_ids = set(df_diag2['住院号'].unique())
overlap2 = diag2_ids & basic_ids
print(f"  诊断.csv overlap with PATIENT_ID: {len(overlap2)}")

# ============================================================
# 4. Save intermediate results
# ============================================================
df_patient_outcomes.to_csv(out_dir / "patient_outcomes.csv", index=False)
print(f"\nSaved patient_outcomes.csv with {len(df_patient_outcomes)} rows")

# Summary statistics
summary = {
    'n_patients': int(df_basic['PATIENT_ID'].nunique()),
    'n_admissions': len(df_basic),
    'n_deaths': int(df_patient_outcomes['OUTCOME_DEATH'].sum()),
    'n_severe': int(df_patient_outcomes['OUTCOME_SEVERE'].sum()),
    'n_poor_outcome': int(df_patient_outcomes['OUTCOME_POOR'].sum()),
    'death_rate': round(df_patient_outcomes['OUTCOME_DEATH'].mean() * 100, 1),
    'severe_rate': round(df_patient_outcomes['OUTCOME_SEVERE'].mean() * 100, 1),
    'los_mean': round(df_basic['LOS_days'].mean(), 1),
    'los_median': round(df_basic['LOS_days'].median(), 1),
    'male_pct': round(df_basic['SEX_CODE'].mean() * 100, 1),
    'age_mean': round(df_basic['AGE'].mean(), 1),
    'year_range': f"{int(df_basic['ADMISSION_DATE'].dt.year.min())}-{int(df_basic['ADMISSION_DATE'].dt.year.max())}",
}
print("\n=== SUMMARY ===")
for k, v in summary.items():
    print(f"  {k}: {v}")

print("\nDone.")
