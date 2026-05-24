"""
FEATURE ENGINEERING v3 — Exact test name matching
Key fixes from audit:
1. Use EXACT test names, not regex  
2. Handle *-prefixed variant names
3. Proper specimen filtering
4. Within test-specimen winsorization
"""
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")

# ============================================================
# 0. LOAD
# ============================================================
print("Loading...")
df_basic = pd.read_csv(data_dir / "基本信息.csv", encoding="utf-8")
df_basic.columns = df_basic.columns.str.strip()
if df_basic.columns[0] == '' or df_basic.columns[0].startswith('Unnamed'):
    df_basic = df_basic.drop(columns=[df_basic.columns[0]])
df_basic['ADM_DATE'] = pd.to_datetime(df_basic['ADMISSION_DATE_TIME'], format='mixed')
df_basic['DIS_DATE'] = pd.to_datetime(df_basic['DISCHARGE_DATE_TIME'], format='mixed')
df_basic['LOS_days'] = (df_basic['DIS_DATE'] - df_basic['ADM_DATE']).dt.total_seconds() / 86400
df_basic['AGE'] = df_basic['ADM_DATE'].dt.year - pd.to_datetime(df_basic['DATE_OF_BIRTH'], format='mixed').dt.year
df_basic['SEX_CODE'] = df_basic['SEX'].map({'男': 1, '女': 0})

df_pat = df_basic[['PATIENT_ID', 'AGE', 'SEX_CODE', 'LOS_days', 'ADM_DATE', 'DIS_DATE',
                    '入院院科室', '出院科室']].copy()

# ============================================================
# 1. LAB FEATURES — EXACT NAME MATCHING
# ============================================================
print("\n" + "="*60)
print("  LAB FEATURES (Exact Name + Specimen)")
print("="*60)

df_lab = pd.read_csv(data_dir / "检验.csv", encoding="gbk")
df_lab['RESULT_NUM'] = pd.to_numeric(df_lab['RESULT'], errors='coerce')
df_lab['EXEC_DATE'] = pd.to_datetime(df_lab['EXECUTE_DATE'], format='mixed', errors='coerce')
df_lab = df_lab.merge(df_pat[['PATIENT_ID', 'ADM_DATE']], on='PATIENT_ID', how='inner')
df_lab['HOURS'] = (df_lab['EXEC_DATE'] - df_lab['ADM_DATE']).dt.total_seconds() / 3600
df_lab = df_lab[(df_lab['HOURS'] >= -6) & (df_lab['HOURS'] <= 72)]

# EXACT test name → (specimen, feature_prefix)
# Include both normal and *-prefixed variants
LAB_SPECS = {
    # Hematology — 全血
    ('白细胞', '全血', 'LAB_WBC'),
    ('血红蛋白', '全血', 'LAB_HGB'),
    ('血小板', '全血', 'LAB_PLT'),
    ('红细胞压积', '全血', 'LAB_HCT'),
    # Chemistry — 血清 (note: use '测定' suffix names for serum)
    ('钠测定', '血清', 'LAB_NA'),
    ('钾测定', '血清', 'LAB_K'),
    ('钙测定', '血清', 'LAB_CA'),
    ('氯测定', '血清', 'LAB_CL'),
    ('肌酐', '血清', 'LAB_CREAT'),
    ('尿素', '血清', 'LAB_BUN'),
    ('葡萄糖测定', '血清', 'LAB_GLUCOSE'),
    ('总胆红素', '血清', 'LAB_TBIL'),
    ('直接胆红素', '血清', 'LAB_DBIL'),
    ('白蛋白', '血清', 'LAB_ALB'),
    ('丙氨酸氨基转移酶', '血清', 'LAB_ALT'),
    ('总淀粉酶', '血清', 'LAB_AMYLASE'),
    ('脂肪酶测定', '血清', 'LAB_LIPASE'),
    ('C反应蛋白', '血清', 'LAB_CRP'),
    ('降钙素原', '血清', 'LAB_PCT'),
    ('甘油三酯', '血清', 'LAB_TRIG'),
    ('总胆固醇', '血清', 'LAB_CHOL'),
    ('肌酸激酶', '血清', 'LAB_CK'),
    ('乳酸脱氢酶', '血清', 'LAB_LDH'),
    # Coagulation — 全血
    ('凝血酶原时间', '全血', 'LAB_PT'),
    ('活化部分凝血活酶时间', '全血', 'LAB_APTT'),
    ('纤维蛋白原', '全血', 'LAB_FIB'),
    ('D-二聚体', '全血', 'LAB_DDIMER'),
    # Blood gas — 动脉血
    ('pH', '动脉血', 'LAB_PH'),
    ('PH', '动脉血', 'LAB_PH'),
    ('氧分压', '动脉血', 'LAB_PAO2'),
    ('二氧化碳分压', '动脉血', 'LAB_PACO2'),
    ('乳酸', '动脉血', 'LAB_LACTATE'),
    ('实际碳酸氢根', '动脉血', 'LAB_HCO3'),
    ('实际碱剩余', '动脉血', 'LAB_BE'),
}

results = []
for test_name, specimen, prefix in LAB_SPECS:
    # Exact match (handle both normal and *-prefixed)
    mask = df_lab['REPORT_ITEM_NAME'].isin([test_name, f'*{test_name}'])
    mask &= (df_lab['SPECIMEN'] == specimen)
    subset = df_lab[mask].copy()
    
    if len(subset) < 50:
        continue
    
    vals = subset['RESULT_NUM'].dropna()
    if len(vals) < 50:
        continue
    
    # Winsorize at 1%/99%
    lo, hi = vals.quantile(0.01), vals.quantile(0.99)
    subset['W'] = subset['RESULT_NUM'].clip(lo, hi)
    
    # Aggregate per patient
    agg = subset.groupby('PATIENT_ID')['W'].agg(['first', 'min', 'max', 'mean']).add_prefix(f'{prefix}_')
    df_pat = df_pat.merge(agg, on='PATIENT_ID', how='left')
    
    n_clipped = (subset['RESULT_NUM'] != subset['W']).sum()
    results.append({
        'feature': prefix, 'test': test_name, 'specimen': specimen,
        'n_records': len(subset), 'n_patients': agg.shape[0],
        'median': vals.median(), 'lo': lo, 'hi': hi,
        'outlier_pct': round(n_clipped / len(subset) * 100, 1),
    })
    print(f"  {prefix:18s} {test_name:16s} [{specimen}] n={len(subset):>6,} pts={agg.shape[0]:>5,} "
          f"med={vals.median():>8.1f} clip={n_clipped/len(subset)*100:>4.1f}%")

# Also add AST (谷草转氨酶) - different name
for ast_name in ['天冬氨酸氨基转移酶', '谷草转氨酶']:
    mask = df_lab['REPORT_ITEM_NAME'].isin([ast_name, f'*{ast_name}']) & (df_lab['SPECIMEN'] == '血清')
    subset = df_lab[mask].copy()
    if len(subset) >= 50:
        vals = subset['RESULT_NUM'].dropna()
        lo, hi = vals.quantile(0.01), vals.quantile(0.99)
        subset['W'] = subset['RESULT_NUM'].clip(lo, hi)
        agg = subset.groupby('PATIENT_ID')['W'].agg(['first', 'min', 'max', 'mean']).add_prefix('LAB_AST_')
        df_pat = df_pat.merge(agg, on='PATIENT_ID', how='left')
        print(f"  LAB_AST            {ast_name:16s} [血清] n={len(subset):>6,} pts={agg.shape[0]:>5,} med={vals.median():>8.1f}")
        break

pd.DataFrame(results).to_csv(out_dir / "audit/lab_features_v3.csv", index=False)

# ============================================================
# 2. VITAL SIGNS — exact name matching
# ============================================================
print("\n" + "="*60)
print("  VITAL SIGNS")
print("="*60)

df_vs = pd.read_csv(data_dir / "体征.csv", encoding="gbk")
df_vs['VAL_NUM'] = pd.to_numeric(df_vs['RECORD_DATA'], errors='coerce')
df_vs['REC_TIME'] = pd.to_datetime(df_vs['RECORD_TIME'], format='mixed', errors='coerce')
df_vs = df_vs.merge(df_pat[['PATIENT_ID', 'ADM_DATE']], on='PATIENT_ID', how='inner')
df_vs['HOURS'] = (df_vs['REC_TIME'] - df_vs['ADM_DATE']).dt.total_seconds() / 3600
df_vs = df_vs[(df_vs['HOURS'] >= -6) & (df_vs['HOURS'] <= 72)]

# Note: 体征 RECORD_NAME uses exact names
vs_map = {'体温': 'VS_TEMP', '脉搏': 'VS_HR', '呼吸': 'VS_RR'}
for vs_name, prefix in vs_map.items():
    subset = df_vs[df_vs['RECORD_NAME'] == vs_name].copy()
    if len(subset) < 100:
        continue
    vals = subset['VAL_NUM'].dropna()
    lo, hi = vals.quantile(0.01), vals.quantile(0.99)
    subset['W'] = subset['VAL_NUM'].clip(lo, hi)
    agg = subset.groupby('PATIENT_ID')['W'].agg(['first', 'min', 'max', 'mean']).add_prefix(f'{prefix}_')
    df_pat = df_pat.merge(agg, on='PATIENT_ID', how='left')
    print(f"  {prefix}: n={len(subset):,}, pts={agg.shape[0]:,}, med={vals.median():.1f} [{lo:.1f}, {hi:.1f}]")

# SBP from blood pressure records
bp_recs = df_vs[df_vs['RECORD_NAME'].str.contains('收缩|血压', na=False)].copy()
if len(bp_recs) > 100:
    vals = bp_recs['VAL_NUM'].dropna()
    lo, hi = vals.quantile(0.01), vals.quantile(0.99)
    bp_recs['W'] = bp_recs['VAL_NUM'].clip(lo, hi)
    agg = bp_recs.groupby('PATIENT_ID')['W'].agg(['first', 'min', 'max', 'mean']).add_prefix('VS_SBP_')
    df_pat = df_pat.merge(agg, on='PATIENT_ID', how='left')
    print(f"  VS_SBP: n={len(bp_recs):,}, pts={agg.shape[0]:,}, med={vals.median():.0f}")

# ============================================================
# 3. COMORBIDITIES
# ============================================================
print("\n" + "="*60)
print("  COMORBIDITIES")
print("="*60)

df_diag = pd.read_csv(data_dir / "胰腺炎诊断.csv", encoding="gbk")
df_diag2 = pd.read_csv(data_dir / "诊断.csv", encoding="gbk")

for col, pattern in [
    ('COMORB_HTN', '高血压'),
    ('COMORB_DM', '糖尿'),
    ('COMORB_STONE', '胆结石|胆囊结石|胆总管结石'),
    ('COMORB_HLIPID', '高脂血|高血脂|高甘油三酯'),
    ('COMORB_CAD', '冠心病|冠状动脉'),
    ('COMORB_CKD', '肾病|肾功能不全|肾衰竭'),
    ('COMORB_LIVER', '肝硬化|肝炎|脂肪肝'),
]:
    p1 = set(df_diag[df_diag['DIAGNOSIS_DESC'].str.contains(pattern, na=False, regex=True)]['PATIENT_ID'])
    p2 = set(df_diag2[df_diag2['诊断名称'].str.contains(pattern, na=False, regex=True)]['住院号'])
    df_pat[col] = df_pat['PATIENT_ID'].isin(p1 | p2).astype(int)

# ============================================================
# 4. MEDICATIONS
# ============================================================
print("\n" + "="*60)
print("  MEDICATIONS")
print("="*60)

df_med = pd.read_csv(data_dir / "胰腺炎用药.csv", encoding="gbk")

for col, pattern in [
    ('MED_OCTREOTIDE', '奥曲肽'),
    ('MED_SOMATOSTATIN', '生长抑素'),
    ('MED_ULINASTATIN', '乌司他丁'),
    ('MED_NOREPI', '去甲肾上腺素'),
    ('MED_DOPAMINE', '多巴胺'),
    ('MED_ALBUMIN', '白蛋白'),
    ('MED_INSULIN', '胰岛素'),
    ('MED_HEPARIN', '肝素'),
    ('MED_ANTIBIOTIC', '头孢|青霉素|左氧|莫西|美罗培南|亚胺培南'),
]:
    pats = set(df_med[df_med['ORDER_TEXT'].str.contains(pattern, na=False, regex=True)]['PATIENT_ID'])
    df_pat[col] = df_pat['PATIENT_ID'].isin(pats).astype(int)

# ============================================================
# 5. IMAGING
# ============================================================
print("\n" + "="*60)
print("  IMAGING")
print("="*60)

df_img = pd.read_csv(data_dir / "检查.csv", encoding="gbk")
for col, pattern in [
    ('IMG_CT', 'CT'),
    ('IMG_MRI', 'MRI|磁共振'),
    ('IMG_EFFUSION', '胸腔积液|胸水'),
    ('IMG_ASCITES', '腹腔积液|腹水'),
]:
    if 'CT' in pattern or 'MRI' in pattern:
        pats = set(df_img[df_img['EXAM_CLASS'].str.contains(pattern, na=False, regex=True)]['PATIENT_ID'])
    else:
        pats = set(df_img[df_img['IMPRESSION'].str.contains(pattern, na=False, regex=True)]['PATIENT_ID'])
    df_pat[col] = df_pat['PATIENT_ID'].isin(pats).astype(int)

# ============================================================
# 6. OUTCOMES + DERIVED SCORES
# ============================================================
print("\n" + "="*60)
print("  OUTCOMES & SCORES")
print("="*60)

df_pat['OUTCOME_ICU'] = (
    df_pat['入院院科室'].str.contains('ICU|重症|EICU|NICU|SICU|CCU', na=False) |
    df_pat['出院科室'].str.contains('ICU|重症|EICU|NICU|SICU|CCU', na=False)
).astype(int)

df_pat['_SEV'] = df_pat['PATIENT_ID'].isin(
    set(df_diag[df_diag['DIAGNOSIS_DESC'].str.contains('重症|坏死性|SAP|暴发性', na=False, regex=True)]['PATIENT_ID'])
).astype(int)
df_pat['_POOR'] = df_pat['PATIENT_ID'].isin(
    set(df_diag[df_diag['TREAT_RESULT'].isin(['死亡', '未愈', '无效'])]['PATIENT_ID'])
).astype(int)
df_pat['_SHOCK'] = df_pat['PATIENT_ID'].isin(
    set(df_diag[df_diag['DIAGNOSIS_DESC'].str.contains('休克', na=False)]['PATIENT_ID'])
).astype(int)

df_pat['OUTCOME_COMPOSITE'] = (
    (df_pat['_SEV'] == 1) | (df_pat['OUTCOME_ICU'] == 1) |
    (df_pat['_POOR'] == 1) | (df_pat['_SHOCK'] == 1)
).astype(int)

# Scores using properly extracted features
df_pat['BISAP_BUN'] = (df_pat.get('LAB_BUN_first', 10) > 8.9).astype(int)
df_pat['BISAP_AGE'] = (df_pat['AGE'] > 60).astype(int)
df_pat['SIRS_TEMP'] = ((df_pat.get('VS_TEMP_max', 37) > 38) | (df_pat.get('VS_TEMP_min', 37) < 36)).astype(int)
df_pat['SIRS_HR'] = (df_pat.get('VS_HR_max', 80) > 90).astype(int)
df_pat['SIRS_RR'] = (df_pat.get('VS_RR_max', 18) > 20).astype(int)
df_pat['SIRS_WBC'] = ((df_pat.get('LAB_WBC_first', 10) > 12) | (df_pat.get('LAB_WBC_first', 10) < 4)).astype(int)
df_pat['SIRS_SCORE'] = df_pat['SIRS_TEMP'] + df_pat['SIRS_HR'] + df_pat['SIRS_RR'] + df_pat['SIRS_WBC']
df_pat['SIRS_POS'] = (df_pat['SIRS_SCORE'] >= 2).astype(int)
df_pat['BISAP_SCORE'] = df_pat['BISAP_BUN'] + df_pat['BISAP_AGE'] + df_pat['SIRS_POS']

print(f"  OUTCOME_COMPOSITE: {df_pat['OUTCOME_COMPOSITE'].sum()} ({df_pat['OUTCOME_COMPOSITE'].mean()*100:.1f}%)")
print(f"  BISAP mean: {df_pat['BISAP_SCORE'].mean():.2f}")
print(f"  SIRS positive: {df_pat['SIRS_POS'].sum()} ({df_pat['SIRS_POS'].mean()*100:.1f}%)")

# ============================================================
# 7. SAVE
# ============================================================
drop_cols = ['ADM_DATE', 'DIS_DATE', '入院院科室', '出院科室', '_SEV', '_POOR', '_SHOCK']
df_pat = df_pat.drop(columns=[c for c in drop_cols if c in df_pat.columns])

feature_cols = [c for c in df_pat.columns if c != 'PATIENT_ID' and not c.startswith('OUTCOME_')]

print(f"\n{'='*60}")
print(f"  FINAL v3: {df_pat.shape[0]} rows × {len(feature_cols)} features")
print(f"{'='*60}")

df_pat.to_csv(out_dir / "patient_features_v3.csv", index=False)
print("Saved: patient_features_v3.csv")
