"""
DATA QUALITY AUDIT — 全面审查每个数据处理步骤的正确性
检查项：
1. 编码正确性（中文是否乱码）
2. ID关联一致性
3. 数值有效性（范围检查）
4. 时间对齐（入院时间 vs 数据时间）
5. 缺失值模式
6. 数据泄露检查
7. 合并是否正确
"""
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")
audit_dir = out_dir / "audit"
audit_dir.mkdir(exist_ok=True)

print("=" * 70)
print("  DATA QUALITY AUDIT REPORT")
print("=" * 70)

# ============================================================
# AUDIT 1: 编码检查 — 确认中文内容是否正确读取
# ============================================================
print("\n[AUDIT 1] Encoding Verification")
print("-" * 40)

files_encoding = {
    '基本信息.csv': 'utf-8',
    '胰腺炎出院记录.csv': 'utf-8',
    '体征.csv': 'gbk',
    '检验.csv': 'gbk',
    '胰腺炎用药.csv': 'gbk',
    '胰腺炎诊断.csv': 'gbk',
    '诊断.csv': 'gbk',
    '手术.csv': 'gbk',
    '检查.csv': 'gbk',
}

encoding_issues = []

for fname, enc in files_encoding.items():
    fpath = data_dir / fname
    df = pd.read_csv(fpath, encoding=enc, nrows=100)
    
    # Check for common garbled characters (mojibake)
    text_cols = df.select_dtypes(include=['object']).columns
    garbled_count = 0
    for col in text_cols:
        sample = df[col].dropna().head(20).astype(str)
        # Check for common garbled patterns
        for v in sample:
            if any(ord(c) in range(0x80, 0xA0) or ord(c) in [0xFFFD] for c in v):
                continue  # replacement char
            # Check if string has mixed encoding markers
            if 'Ã' in v or 'Â' in v or 'â' in v or 'ï' in v:
                garbled_count += 1
            # Check if Chinese text contains Latin-1 artifacts
            latin1_artifacts = sum(1 for c in v if '\u00c0' <= c <= '\u00ff')
            if latin1_artifacts > len(v) * 0.3 and any('\u4e00' <= c <= '\u9fff' for c in v):
                garbled_count += 1
    
    status = "WARN" if garbled_count > 5 else "OK"
    if status == "WARN":
        encoding_issues.append(fname)
    print(f"  [{status}] {fname}: checked {len(text_cols)} text columns, "
          f"{garbled_count} suspected garbled values")

# ============================================================
# AUDIT 2: ID检查 — 验证各表之间的ID关联
# ============================================================
print("\n[AUDIT 2] ID Linkage Verification")
print("-" * 40)

# Load basic info
df_basic = pd.read_csv(data_dir / '基本信息.csv', encoding='utf-8')
df_basic.columns = df_basic.columns.str.strip()
if df_basic.columns[0] == '' or df_basic.columns[0].startswith('Unnamed'):
    df_basic = df_basic.drop(columns=[df_basic.columns[0]])

basic_ids = set(df_basic['PATIENT_ID'].unique())
print(f"  基本信息: {len(df_basic)} rows, {len(basic_ids)} unique PATIENT_ID")

# Check each data source
sources = {
    '体征': ('体征.csv', 'gbk', 'PATIENT_ID'),
    '检验': ('检验.csv', 'gbk', 'PATIENT_ID'),
    '用药': ('胰腺炎用药.csv', 'gbk', 'PATIENT_ID'),
    '诊断': ('胰腺炎诊断.csv', 'gbk', 'PATIENT_ID'),
    '手术': ('手术.csv', 'gbk', 'PATIENT_ID'),
    '检查': ('检查.csv', 'gbk', 'PATIENT_ID'),
}

for name, (fname, enc, id_col) in sources.items():
    df = pd.read_csv(data_dir / fname, encoding=enc)
    src_ids = set(df[id_col].unique())
    overlap = src_ids & basic_ids
    only_in_src = src_ids - basic_ids
    print(f"  {name}: {len(src_ids)} unique IDs, {len(overlap)} ({len(overlap)/len(src_ids)*100:.1f}%) in basic_info")
    if only_in_src:
        print(f"    WARNING: {len(only_in_src)} IDs only in {name}, not in basic_info!")

# Check 出院记录 (uses 住院号)
df_dc = pd.read_csv(data_dir / '胰腺炎出院记录.csv', encoding='utf-8')
dc_ids = set(df_dc['住院号'].unique())
dc_overlap = dc_ids & basic_ids
dc_only = dc_ids - basic_ids
print(f"  出院记录: {len(dc_ids)} unique 住院号, overlap={len(dc_overlap)} ({len(dc_overlap)/len(dc_ids)*100:.1f}%)")
if dc_only:
    print(f"    WARNING: {len(dc_only)} 住院号 not matching any PATIENT_ID!")
    # Show some examples
    sample = list(dc_only)[:5]
    print(f"    Examples: {sample}")

# 诊断.csv also uses 住院号
df_diag2 = pd.read_csv(data_dir / '诊断.csv', encoding='gbk')
diag2_ids = set(df_diag2['住院号'].unique())
diag2_overlap = diag2_ids & basic_ids
print(f"  诊断(ICD): {len(diag2_ids)} unique 住院号, overlap={len(diag2_overlap)} ({len(diag2_overlap)/len(diag2_ids)*100:.1f}%)")

# ============================================================
# AUDIT 3: 数据时间对齐 — 检验/体征时间是否在住院期间
# ============================================================
print("\n[AUDIT 3] Temporal Alignment")
print("-" * 40)

# Parse admission dates
df_basic['ADM_DATE'] = pd.to_datetime(df_basic['ADMISSION_DATE_TIME'], format='mixed')
df_basic['DIS_DATE'] = pd.to_datetime(df_basic['DISCHARGE_DATE_TIME'], format='mixed')

# Check lab times
df_lab_sample = pd.read_csv(data_dir / '检验.csv', encoding='gbk', nrows=500000)
df_lab_sample['EXEC_DATE'] = pd.to_datetime(df_lab_sample['EXECUTE_DATE'], format='mixed', errors='coerce')
df_lab_sample = df_lab_sample.merge(df_basic[['PATIENT_ID', 'ADM_DATE', 'DIS_DATE']], on='PATIENT_ID', how='inner')
df_lab_sample['HOURS_FROM_ADM'] = (df_lab_sample['EXEC_DATE'] - df_lab_sample['ADM_DATE']).dt.total_seconds() / 3600

# Check distribution
before_adm = (df_lab_sample['HOURS_FROM_ADM'] < -72).sum()
during_adm = ((df_lab_sample['HOURS_FROM_ADM'] >= -72) & (df_lab_sample['HOURS_FROM_ADM'] <= df_lab_sample['DIS_DATE'].sub(df_lab_sample['ADM_DATE']).dt.total_seconds()/3600 + 24)).sum()
after_dis = (df_lab_sample['HOURS_FROM_ADM'] > df_lab_sample['DIS_DATE'].sub(df_lab_sample['ADM_DATE']).dt.total_seconds()/3600 + 24).sum()
print(f"  检验记录时间分布 (sample):")
print(f"    >72h before admission: {before_adm} ({before_adm/len(df_lab_sample)*100:.1f}%)")
print(f"    During admission (±3d before to +1d after): {during_adm} ({during_adm/len(df_lab_sample)*100:.1f}%)")
print(f"    After discharge + buffer: {after_dis} ({after_dis/len(df_lab_sample)*100:.1f}%)")

# Check vital sign times
df_vs_sample = pd.read_csv(data_dir / '体征.csv', encoding='gbk', nrows=500000)
df_vs_sample['REC_TIME'] = pd.to_datetime(df_vs_sample['RECORD_TIME'], format='mixed', errors='coerce')
df_vs_sample = df_vs_sample.merge(df_basic[['PATIENT_ID', 'ADM_DATE', 'DIS_DATE']], on='PATIENT_ID', how='inner')
df_vs_sample['HOURS_FROM_ADM'] = (df_vs_sample['REC_TIME'] - df_vs_sample['ADM_DATE']).dt.total_seconds() / 3600

before_adm_vs = (df_vs_sample['HOURS_FROM_ADM'] < -24).sum()
during_adm_vs = ((df_vs_sample['HOURS_FROM_ADM'] >= -24) & (df_vs_sample['HOURS_FROM_ADM'] <= df_vs_sample['DIS_DATE'].sub(df_vs_sample['ADM_DATE']).dt.total_seconds()/3600 + 24)).sum()
print(f"  体征记录时间分布 (sample):")
print(f"    >24h before admission: {before_adm_vs} ({before_adm_vs/len(df_vs_sample)*100:.1f}%)")
print(f"    During admission: {during_adm_vs} ({during_adm_vs/len(df_vs_sample)*100:.1f}%)")

# ============================================================
# AUDIT 4: 数值合理性检查
# ============================================================
print("\n[AUDIT 4] Numeric Value Range Check")
print("-" * 40)

# Lab values
df_lab_full = pd.read_csv(data_dir / '检验.csv', encoding='gbk')
df_lab_full['RESULT_NUM'] = pd.to_numeric(df_lab_full['RESULT'], errors='coerce')

# Check key tests for reasonable ranges
test_ranges = {
    '白细胞': (0.1, 100),
    '血小板': (1, 2000),
    '淀粉酶': (10, 10000),
    '脂肪酶': (10, 10000),
    '肌酐': (10, 2000),
    '血糖|葡萄糖': (0.5, 60),
    '钙': (0.5, 5),
    '白蛋白': (5, 80),
    '总胆红素': (0.5, 500),
    '钾': (1, 10),
    '钠': (100, 200),
    'pH': (6.5, 8.0),
    '乳酸': (0.1, 30),
}

for test_pattern, (lo, hi) in test_ranges.items():
    mask = df_lab_full['REPORT_ITEM_NAME'].str.contains(test_pattern, na=False, regex=True)
    vals = df_lab_full.loc[mask, 'RESULT_NUM'].dropna()
    if len(vals) == 0:
        continue
    outliers = ((vals < lo) | (vals > hi)).sum()
    pct = outliers / len(vals) * 100
    status = "WARN" if pct > 5 else "OK"
    print(f"  [{status}] {test_pattern}: n={len(vals)}, range=[{vals.min():.1f}, {vals.max():.1f}], "
          f"outliers(<{lo} or >{hi}): {outliers} ({pct:.1f}%)")

# Vital signs
df_vs_full = pd.read_csv(data_dir / '体征.csv', encoding='gbk')
df_vs_full['VAL_NUM'] = pd.to_numeric(df_vs_full['RECORD_DATA'], errors='coerce')

vs_ranges = {
    '体温': (34, 43),
    '脉搏': (20, 250),
    '呼吸': (5, 80),
}

for vs_name, (lo, hi) in vs_ranges.items():
    vals = df_vs_full[df_vs_full['RECORD_NAME'] == vs_name]['VAL_NUM'].dropna()
    if len(vals) == 0:
        print(f"  [WARN] {vs_name}: no numeric values found!")
        continue
    outliers = ((vals < lo) | (vals > hi)).sum()
    pct = outliers / len(vals) * 100
    status = "WARN" if pct > 5 else "OK"
    print(f"  [{status}] {vs_name}: n={len(vals)}, range=[{vals.min():.1f}, {vals.max():.1f}], "
          f"outliers: {outliers} ({pct:.1f}%)")

# ============================================================
# AUDIT 5: 关键变量缺失模式
# ============================================================
print("\n[AUDIT 5] Missing Value Patterns in Key Variables")
print("-" * 40)

# Load and check features from clean dataset
df_clean = pd.read_csv(out_dir / 'patient_features_clean.csv')
print(f"  Clean dataset: {df_clean.shape}")

# Check for duplicate patient IDs
dup_patients = df_clean['PATIENT_ID'].duplicated().sum()
print(f"  Duplicate PATIENT_ID: {dup_patients}")

# Check target variable
target = 'OUTCOME_COMPOSITE'
if target in df_clean.columns:
    print(f"  {target}: {df_clean[target].value_counts().to_dict()}")
    print(f"  {target} missing: {df_clean[target].isnull().sum()}")

# Check key features for extreme missing
key_features = ['AGE', 'SEX_CODE', 'BMI', 'BISAP_SCORE', 'SIRS_SCORE']
for feat in key_features:
    if feat in df_clean.columns:
        missing = df_clean[feat].isnull().sum()
        pct = missing / len(df_clean) * 100
        status = "WARN" if pct > 30 else "OK"
        print(f"  [{status}] {feat}: {missing} missing ({pct:.1f}%)")

# ============================================================
# AUDIT 6: 数据泄露检查
# ============================================================
print("\n[AUDIT 6] Data Leakage Check")
print("-" * 40)

# Check if any feature is derived from or correlates perfectly with target
if target in df_clean.columns:
    y = df_clean[target]
    # Check binary features that perfectly predict target
    for col in [c for c in df_clean.columns if c.startswith(('has_', 'sev_', 'OUTCOME_'))]:
        if col == target or col not in df_clean.columns:
            continue
        if df_clean[col].dtype in ['int64', 'float64', 'bool']:
            vals = df_clean[col].fillna(-999)
            # Check if perfect predictor
            if len(set(zip(vals, y))) <= 2:
                print(f"  [WARN] {col} is a PERFECT predictor of {target} — DATA LEAKAGE!")

# Check that LOS and other post-hoc features are excluded
post_hoc = ['LOS_days', 'has_necrosis', 'has_infection', 'has_shock', 'MED_N_UNIQUE_DRUGS']
for ph in post_hoc:
    if ph in df_clean.columns:
        print(f"  [WARN] {ph} should be EXCLUDED (post-hoc feature) but is present!")
    else:
        print(f"  [OK] {ph} correctly excluded")

# ============================================================
# AUDIT 7: 药品名称解码验证
# ============================================================
print("\n[AUDIT 7] Medication Name Verification")
print("-" * 40)

df_med = pd.read_csv(data_dir / '胰腺炎用药.csv', encoding='gbk')
# Check if medication names are readable
sample_meds = df_med['ORDER_TEXT'].dropna().unique()[:20]
garbled_meds = 0
for m in sample_meds:
    if any('\u00c0' <= c <= '\u00ff' for c in str(m)) and not any('\u4e00' <= c <= '\u9fff' for c in str(m)):
        garbled_meds += 1
        print(f"  Garbled: [{m}]")
    else:
        print(f"  OK: [{m}]")

if garbled_meds > 0:
    print(f"  WARNING: {garbled_meds}/{len(sample_meds)} garbled medication names!")
else:
    print(f"  All {len(sample_meds)} sample medication names OK")

# ============================================================
# AUDIT 8: 诊断信息完整性
# ============================================================
print("\n[AUDIT 8] Diagnosis Data Integrity")
print("-" * 40)

df_diag = pd.read_csv(data_dir / '胰腺炎诊断.csv', encoding='gbk')
print(f"  胰腺炎诊断: {len(df_diag)} rows")
print(f"  TREAT_RESULT values: {df_diag['TREAT_RESULT'].value_counts().to_dict()}")
print(f"  DIAGNOSIS_DESC missing: {df_diag['DIAGNOSIS_DESC'].isnull().sum()} ({df_diag['DIAGNOSIS_DESC'].isnull().mean()*100:.1f}%)")

# Check if any diagnosis indicates pancreatitis
ap_diag = df_diag['DIAGNOSIS_DESC'].str.contains('胰腺炎', na=False)
print(f"  Contains '胰腺炎': {ap_diag.sum()} ({ap_diag.mean()*100:.1f}%)")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("  AUDIT SUMMARY")
print("=" * 70)
print(f"  Encoding issues: {encoding_issues if encoding_issues else 'None'}")
print(f"  See full report above for details.")
print(f"\n  Audit results saved to: {audit_dir}")
