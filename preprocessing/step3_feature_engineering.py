"""
STEP 3: Full feature extraction pipeline
- Lab test features (admission values + derived scores)
- Vital sign features (admission + early warning)
- Comorbidity features
- Merge all into final analysis dataset
"""
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")

# Load baseline
df = pd.read_csv(out_dir / "patient_features_baseline.csv")
# Parse dates back
df['ADMISSION_DATE'] = pd.to_datetime(df['ADMISSION_DATE'])
print(f"Baseline: {df.shape}")

# ============================================================
# 1. COMORBIDITIES (fixed)
# ============================================================
print("\n[1] Extracting comorbidities...")
df_diag = pd.read_csv(data_dir / "胰腺炎诊断.csv", encoding="gbk")

comorbidity_map = {
    'COMORB_HYPERTENSION': '高血压',
    'COMORB_DIABETES': '糖尿',
    'COMORB_CHOLELITHIASIS': '胆结石|胆囊结石|胆总管结石',
    'COMORB_HYPERLIPIDEMIA': '高脂血|高血脂|高甘油三酯',
    'COMORB_CAD': '冠心病|冠状动脉',
    'COMORB_CKD': '肾病|肾功能不全|肾衰竭|肾衰',
    'COMORB_COPD': 'COPD|慢阻肺|慢性阻塞',
    'COMORB_LIVER': '肝硬化|肝炎|脂肪肝',
}
# Also check 诊断.csv
df_diag2 = pd.read_csv(data_dir / "诊断.csv", encoding="gbk")

for col, pattern in comorbidity_map.items():
    # From pancreatitis diagnosis
    match1 = df_diag[df_diag['DIAGNOSIS_DESC'].str.contains(pattern, na=False, regex=True)]
    pats1 = set(match1['PATIENT_ID'].unique())
    # From general diagnosis
    match2 = df_diag2[df_diag2['诊断名称'].str.contains(pattern, na=False, regex=True)]
    pats2 = set(match2['住院号'].unique())
    all_pats = pats1 | pats2
    df[col] = df['PATIENT_ID'].isin(all_pats).astype(int)
    print(f"  {col}: {df[col].sum()} ({df[col].mean()*100:.1f}%)")

# Etiology
etiology_map = {
    'ETIOLOGY_BILLARY': '胆源|胆石|胆囊|胆总管',
    'ETIOLOGY_HYPERLIPIDEMIC': '高脂血|高脂|高甘油三酯',
    'ETIOLOGY_ALCOHOLIC': '酒精|饮酒|酗酒',
}
for col, pattern in etiology_map.items():
    match1 = df_diag[df_diag['DIAGNOSIS_DESC'].str.contains(pattern, na=False, regex=True)]
    pats1 = set(match1['PATIENT_ID'].unique())
    match2 = df_diag2[df_diag2['诊断名称'].str.contains(pattern, na=False, regex=True)]
    pats2 = set(match2['住院号'].unique())
    df[col] = df['PATIENT_ID'].isin(pats1 | pats2).astype(int)
    print(f"  {col}: {df[col].sum()} ({df[col].mean()*100:.1f}%)")

# ============================================================
# 2. LAB FEATURES - Admission values
# ============================================================
print("\n[2] Extracting lab features...")
df_lab = pd.read_csv(data_dir / "检验.csv", encoding="gbk")
df_lab['RESULT_NUM'] = pd.to_numeric(df_lab['RESULT'], errors='coerce')
df_lab['EXECUTE_DATE'] = pd.to_datetime(df_lab['EXECUTE_DATE'], format='mixed')

# Merge with admission dates
df_lab = df_lab.merge(df[['PATIENT_ID', 'ADMISSION_DATE']], on='PATIENT_ID', how='inner')
df_lab['ADMISSION_DATE'] = pd.to_datetime(df_lab['ADMISSION_DATE'])

# Hours from admission
df_lab['HOURS_FROM_ADM'] = (df_lab['EXECUTE_DATE'] - df_lab['ADMISSION_DATE']).dt.total_seconds() / 3600

# Key test names to extract
key_tests = {
    'LAB_WBC': '白细胞',
    'LAB_HCT': '红细胞压积|血细胞比容|HCT',
    'LAB_PLT': '血小板',
    'LAB_CRP': 'C反应蛋白|CRP',
    'LAB_PCT': '降钙素原|PCT',
    'LAB_AMYLASE': '淀粉酶|血淀粉酶',
    'LAB_LIPASE': '脂肪酶',
    'LAB_GLUCOSE': '葡萄糖',  # careful with compound names
    'LAB_CREATININE': '肌酐',
    'LAB_BUN': '尿素',
    'LAB_AST': '谷草转氨酶|AST',
    'LAB_ALT': '谷丙转氨酶|ALT',
    'LAB_ALBUMIN': '白蛋白',
    'LAB_CALCIUM': '钙',
    'LAB_LDH': '乳酸脱氢酶|LDH',
    'LAB_TBIL': '总胆红素',
    'LAB_PT': '凝血酶原时间|PT',
    'LAB_APTT': '部分凝血活酶|APTT',
    'LAB_DDIMER': 'D-二聚体',
    'LAB_TRIGLYCERIDE': '甘油三酯',
    'LAB_LACTATE': '乳酸',
    'LAB_PH': 'pH',
    'LAB_PAO2': '氧分压',
    'LAB_PACO2': '二氧化碳分压',
    'LAB_SPO2_LAB': '氧饱和度',
    'LAB_FIBRINOGEN': '纤维蛋白原',
    'LAB_SODIUM': '钠',
    'LAB_POTASSIUM': '钾',
    'LAB_CHLORIDE': '氯',
}

for col, pattern in key_tests.items():
    # Restrict to first 48 hours
    mask = df_lab['REPORT_ITEM_NAME'].str.contains(pattern, na=False, regex=True)
    early = df_lab[mask & (df_lab['HOURS_FROM_ADM'] >= -24) & (df_lab['HOURS_FROM_ADM'] <= 48)]
    
    if len(early) == 0:
        continue
    
    # Get FIRST and WORST values per patient in first 48h
    first_vals = early.sort_values('HOURS_FROM_ADM').groupby('PATIENT_ID')['RESULT_NUM'].first()
    max_vals = early.groupby('PATIENT_ID')['RESULT_NUM'].max()
    min_vals = early.groupby('PATIENT_ID')['RESULT_NUM'].min()
    
    df[f'{col}_FIRST'] = df['PATIENT_ID'].map(first_vals)
    df[f'{col}_MAX'] = df['PATIENT_ID'].map(max_vals)
    df[f'{col}_MIN'] = df['PATIENT_ID'].map(min_vals)
    
    available = df[f'{col}_FIRST'].notna().sum()
    if available > 100:
        print(f"  {col}: {available} patients")

# ============================================================
# 3. DERIVED SCORES
# ============================================================
print("\n[3] Computing derived scores...")

# BISAP score components (simplified)
# BUN > 25 mg/dL (~8.9 mmol/L)
# Impaired mental status (GCS < 15) - not directly available
# SIRS: 2+ of: temp>38 or <36, HR>90, RR>20 or PaCO2<32, WBC>12 or <4
# Age > 60
# Pleural effusion - from imaging

df['BISAP_BUN'] = (df.get('LAB_BUN_FIRST', 0) > 8.9).astype(int)
df['BISAP_AGE'] = (df['AGE'] > 60).astype(int)

# SIRS criteria from vital signs
df_vs = pd.read_csv(data_dir / "体征.csv", encoding="gbk")
df_vs['RECORD_DATA_NUM'] = pd.to_numeric(df_vs['RECORD_DATA'], errors='coerce')
df_vs['RECORD_TIME'] = pd.to_datetime(df_vs['RECORD_TIME'], format='mixed', errors='coerce')

# Merge with admission date
df_vs = df_vs.merge(df[['PATIENT_ID', 'ADMISSION_DATE']], on='PATIENT_ID', how='inner')
df_vs['ADMISSION_DATE'] = pd.to_datetime(df_vs['ADMISSION_DATE'])
df_vs['HOURS_FROM_ADM'] = (df_vs['RECORD_TIME'] - df_vs['ADMISSION_DATE']).dt.total_seconds() / 3600
early_vs = df_vs[(df_vs['HOURS_FROM_ADM'] >= -6) & (df_vs['HOURS_FROM_ADM'] <= 24)]

# Temperature
temp_recs = early_vs[early_vs['RECORD_NAME'] == '体温']
temp_max = temp_recs.groupby('PATIENT_ID')['RECORD_DATA_NUM'].max()
temp_min = temp_recs.groupby('PATIENT_ID')['RECORD_DATA_NUM'].min()
df['TEMP_MAX_24H'] = df['PATIENT_ID'].map(temp_max)
df['TEMP_MIN_24H'] = df['PATIENT_ID'].map(temp_min)

# HR
hr_recs = early_vs[early_vs['RECORD_NAME'] == '脉搏']
hr_max = hr_recs.groupby('PATIENT_ID')['RECORD_DATA_NUM'].max()
df['HR_MAX_24H'] = df['PATIENT_ID'].map(hr_max)

# RR
rr_recs = early_vs[early_vs['RECORD_NAME'] == '呼吸']
rr_max = rr_recs.groupby('PATIENT_ID')['RECORD_DATA_NUM'].max()
df['RR_MAX_24H'] = df['PATIENT_ID'].map(rr_max)

# SBP
sbp_recs = early_vs[early_vs['RECORD_NAME'].str.contains('收缩|血压', na=False)]
if len(sbp_recs) == 0:
    sbp_recs = early_vs[early_vs['RECORD_NAME'] == '血压(收缩)']
sbp_min = sbp_recs.groupby('PATIENT_ID')['RECORD_DATA_NUM'].min()
df['SBP_MIN_24H'] = df['PATIENT_ID'].map(sbp_min)

# SIRS criteria
df['SIRS_TEMP'] = ((df['TEMP_MAX_24H'] > 38) | (df['TEMP_MIN_24H'] < 36)).astype(int)
df['SIRS_HR'] = (df['HR_MAX_24H'] > 90).astype(int)
df['SIRS_RR'] = (df['RR_MAX_24H'] > 20).astype(int)
df['SIRS_WBC'] = ((df.get('LAB_WBC_FIRST', 10) > 12) | (df.get('LAB_WBC_FIRST', 10) < 4)).astype(int)
df['SIRS_SCORE'] = df['SIRS_TEMP'] + df['SIRS_HR'] + df['SIRS_RR'] + df['SIRS_WBC']
df['SIRS_POSITIVE'] = (df['SIRS_SCORE'] >= 2).astype(int)
print(f"  SIRS positive: {df['SIRS_POSITIVE'].sum()} ({df['SIRS_POSITIVE'].mean()*100:.1f}%)")

# BISAP total (approximate, missing GCS and pleural effusion)
df['BISAP_SCORE'] = df['BISAP_BUN'] + df['BISAP_AGE'] + df['SIRS_POSITIVE']
print(f"  BISAP (3 items): mean={df['BISAP_SCORE'].mean():.2f}")

# ============================================================
# 4. VITAL SIGNS - Derived features
# ============================================================
print("\n[4] Computing vital sign statistics...")

# Admission vital signs (first 6 hours)
admission_vs = early_vs[early_vs['HOURS_FROM_ADM'] <= 6]
for measure in ['体温', '脉搏', '呼吸']:
    meas_data = admission_vs[admission_vs['RECORD_NAME'] == measure]
    col_name = {'体温': 'ADM_TEMP', '脉搏': 'ADM_HR', '呼吸': 'ADM_RR'}[measure]
    mean_vals = meas_data.groupby('PATIENT_ID')['RECORD_DATA_NUM'].mean()
    df[col_name] = df['PATIENT_ID'].map(mean_vals)

# Blood pressure
bp_recs = admission_vs[admission_vs['RECORD_NAME'].str.contains('收缩|血压', na=False)]
bp_mean = bp_recs.groupby('PATIENT_ID')['RECORD_DATA_NUM'].mean()
df['ADM_SBP'] = df['PATIENT_ID'].map(bp_mean)

print(f"  ADM_TEMP available: {df['ADM_TEMP'].notna().sum()}")
print(f"  ADM_HR available: {df['ADM_HR'].notna().sum()}")
print(f"  ADM_RR available: {df['ADM_RR'].notna().sum()}")
print(f"  ADM_SBP available: {df['ADM_SBP'].notna().sum()}")

# ============================================================
# 5. MEDICATION FEATURES
# ============================================================
print("\n[5] Extracting medication features...")
df_med = pd.read_csv(data_dir / "胰腺炎用药.csv", encoding="gbk")

# Key drug categories
drug_markers = {
    'MED_OCTREOTIDE': '奥曲肽',
    'MED_SOMATOSTATIN': '生长抑素',
    'MED_ULINASTATIN': '乌司他丁',
    'MED_NOREPINEPHRINE': '去甲肾上腺素',
    'MED_DOPAMINE': '多巴胺',
    'MED_ALBUMIN': '白蛋白',
    'MED_INSULIN': '胰岛素',
    'MED_HEPARIN': '肝素',
    'MED_ANTIBIOTIC': '头孢|青霉素|左氧|莫西|美罗培南|亚胺培南|万古|替考拉宁|哌拉西林',
    'MED_PPI': '奥美拉唑|泮托拉唑|兰索拉唑|埃索美拉唑|雷贝拉唑',
    'MED_MAGNESIUM': '硫酸镁',
}

for col, pattern in drug_markers.items():
    match = df_med[df_med['ORDER_TEXT'].str.contains(pattern, na=False, regex=True)]
    pats = set(match['PATIENT_ID'].unique())
    df[col] = df['PATIENT_ID'].isin(pats).astype(int)
    print(f"  {col}: {df[col].sum()} ({df[col].mean()*100:.1f}%)")

# Total unique drugs per patient
drug_count = df_med.groupby('PATIENT_ID')['ORDER_TEXT'].nunique()
df['MED_N_UNIQUE_DRUGS'] = df['PATIENT_ID'].map(drug_count)
print(f"  N unique drugs: mean={df['MED_N_UNIQUE_DRUGS'].mean():.0f}")

# ============================================================
# 6. IMAGING FEATURES
# ============================================================
print("\n[6] Extracting imaging features...")
df_img = pd.read_csv(data_dir / "检查.csv", encoding="gbk")

# CT done
ct_pats = set(df_img[df_img['EXAM_CLASS'].str.contains('CT', na=False)]['PATIENT_ID'].unique())
df['IMG_CT_DONE'] = df['PATIENT_ID'].isin(ct_pats).astype(int)

# MRI done
mri_pats = set(df_img[df_img['EXAM_CLASS'].str.contains('MRI|磁共振', na=False)]['PATIENT_ID'].unique())
df['IMG_MRI_DONE'] = df['PATIENT_ID'].isin(mri_pats).astype(int)

# Any abnormal finding
df_img['IS_ABNORMAL_NUM'] = df_img['IS_ABNORMAL'].map({'正常': 0, '异常': 1})
df_img['IS_ABNORMAL_NUM'] = pd.to_numeric(df_img['IS_ABNORMAL_NUM'], errors='coerce')
abnormal = df_img.groupby('PATIENT_ID')['IS_ABNORMAL_NUM'].max()
df['IMG_ABNORMAL'] = df['PATIENT_ID'].map(abnormal).fillna(0).astype(int)

# Pleural effusion from impression
effusion_pats = set(df_img[df_img['IMPRESSION'].str.contains('胸腔积液|胸水', na=False)]['PATIENT_ID'].unique())
df['IMG_PLEURAL_EFFUSION'] = df['PATIENT_ID'].isin(effusion_pats).astype(int)

# Ascites from impression
ascites_pats = set(df_img[df_img['IMPRESSION'].str.contains('腹腔积液|腹水', na=False)]['PATIENT_ID'].unique())
df['IMG_ASCITES'] = df['PATIENT_ID'].isin(ascites_pats).astype(int)

print(f"  CT done: {df['IMG_CT_DONE'].sum()} ({df['IMG_CT_DONE'].mean()*100:.1f}%)")
print(f"  MRI done: {df['IMG_MRI_DONE'].sum()} ({df['IMG_MRI_DONE'].mean()*100:.1f}%)")
print(f"  Pleural effusion: {df['IMG_PLEURAL_EFFUSION'].sum()}")
print(f"  Ascites: {df['IMG_ASCITES'].sum()}")

# ============================================================
# 7. SURGERY FEATURE
# ============================================================
print("\n[7] Extracting surgery features...")
df_surg = pd.read_csv(data_dir / "手术.csv", encoding="gbk")
surg_pats = set(df_surg['PATIENT_ID'].unique())
df['SURGERY_DONE'] = df['PATIENT_ID'].isin(surg_pats).astype(int)
print(f"  Surgery: {df['SURGERY_DONE'].sum()} ({df['SURGERY_DONE'].mean()*100:.1f}%)")

# ============================================================
# 8. FINAL CLEANUP
# ============================================================
print("\n[8] Final cleanup...")

# Remove non-feature columns
drop_cols = ['入院院科室', '出院科室', 'ADMISSION_DATE', 'DISCHARGE_DATE', 'DATE_OF_BIRTH',
             'VISIT_ID', 'AGE_GROUP', 'SEX', 'ADMISSION_DATE_TIME', 'DISCHARGE_DATE_TIME',
             'PAT_ADM_CONDITION', 'DIAGNOSIS_TYPE']
for c in drop_cols:
    if c in df.columns:
        df = df.drop(columns=[c])

# Count features
feature_cols = [c for c in df.columns if not c.startswith('OUTCOME_') and c != 'PATIENT_ID']
print(f"  Total feature columns: {len(feature_cols)}")
print(f"  Outcome columns: {[c for c in df.columns if c.startswith('OUTCOME_')]}")

# Missing summary
missing_pct = df[feature_cols].isnull().mean().sort_values(ascending=False)
print(f"\n  Top 10 missing features:")
print(missing_pct.head(10).to_string())

# Save
df.to_csv(out_dir / "patient_features_full.csv", index=False)
print(f"\nSaved patient_features_full.csv: {df.shape[0]} rows × {df.shape[1]} cols")
print("Done!")
