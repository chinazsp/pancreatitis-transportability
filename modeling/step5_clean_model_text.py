"""
STEP 5: Clean prediction model + LLM text features
- Remove data leakage features (necrosis, LOS, shock - part of outcome)
- Add TF-IDF text features from discharge notes
- Add TF-IDF text features from imaging impressions
- Re-train and compare performance
"""
import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")

# ============================================================
# 1. Load baseline features
# ============================================================
print("Loading features...")
df = pd.read_csv(out_dir / "patient_features_full.csv")
print(f"Shape: {df.shape}")

TARGET = 'OUTCOME_COMPOSITE'

# ============================================================
# 2. Define features that cause data leakage
# ============================================================
leaked_features = [
    # These are part of the outcome definition
    'has_necrosis', 'has_infection', 'has_shock',
    'sev_text', 'sev_outcome',
    # LOS is post-hoc, not available at admission
    'LOS_days',
    # These are treatment response markers, can't be used at admission
    'MED_N_UNIQUE_DRUGS',  
]

print(f"Removing {len(leaked_features)} leaked features: {leaked_features}")

# ============================================================
# 3. Encode discharge notes with TF-IDF
# ============================================================
print("\nEncoding discharge notes...")

df_dc = pd.read_csv(data_dir / "胰腺炎出院记录.csv", encoding="utf-8")

# The discharge note contains the full clinical course - we need admission-relevant text
# Extract the first part (入院情况/主诉) as this is known at admission
def extract_admission_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    # Try to find the "入院情况" or initial presentation section
    # Discharge notes usually start with 入院日期, 主诉, 入院情况
    patterns = ['入院情况', '主诉', '入院诊断', '体格检查']
    for p in patterns:
        idx = text.find(p)
        if idx >= 0:
            return text[idx:idx+1000]  # First 1000 chars
    # Fallback: first 500 chars
    return text[:500]

df_dc['admission_text'] = df_dc['出院记录'].apply(extract_admission_text)
print(f"  Discharge notes: {len(df_dc)} records")
print(f"  Avg admission text length: {df_dc['admission_text'].str.len().mean():.0f}")

# TF-IDF encoding
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

vectorizer = TfidfVectorizer(
    max_features=300, ngram_range=(1, 2),
    min_df=5, max_df=0.9,
    token_pattern=r'(?u)\b\w+\b'  # Chinese character matching
)
# Use character-level for Chinese
vectorizer_char = TfidfVectorizer(
    max_features=200, analyzer='char', ngram_range=(2, 3),
    min_df=10, max_df=0.9,
)

texts = df_dc['admission_text'].fillna('').tolist()

# Word-level
print("  Word-level TF-IDF...")
tfidf_word = vectorizer.fit_transform(texts)
svd_word = TruncatedSVD(n_components=32)
embeddings_word = svd_word.fit_transform(tfidf_word)
print(f"  Word embeddings: {embeddings_word.shape}, explained var: {svd_word.explained_variance_ratio_.sum():.2%}")

# Char-level
print("  Char-level TF-IDF...")
tfidf_char = vectorizer_char.fit_transform(texts)
svd_char = TruncatedSVD(n_components=32)
embeddings_char = svd_char.fit_transform(tfidf_char)
print(f"  Char embeddings: {embeddings_char.shape}, explained var: {svd_char.explained_variance_ratio_.sum():.2%}")

# Merge with patient IDs
# 出院记录 uses 住院号 which overlaps 99.6% with PATIENT_ID
dc_features = pd.DataFrame({
    '住院号': df_dc['住院号'].values,
})
for i in range(embeddings_word.shape[1]):
    dc_features[f'TEXT_DC_W{i}'] = embeddings_word[:, i]
for i in range(embeddings_char.shape[1]):
    dc_features[f'TEXT_DC_C{i}'] = embeddings_char[:, i]

# Map 住院号 to PATIENT_ID - aggregate text features per patient
# (one patient may have multiple discharge notes)
dc_features_agg = dc_features.groupby('住院号').mean().reset_index()
df = df.merge(dc_features_agg, left_on='PATIENT_ID', right_on='住院号', how='left')
df = df.drop(columns=['住院号'])
text_dc_cols = [c for c in df.columns if c.startswith('TEXT_DC_')]
text_dc_cols = [c for c in text_dc_cols if df[c].notna().sum() > 100]
print(f"  Added {len(text_dc_cols)} text features from discharge notes")

# ============================================================
# 4. Encode imaging impressions
# ============================================================
print("\nEncoding imaging impressions...")

df_img = pd.read_csv(data_dir / "检查.csv", encoding="gbk")

# Combine IMPRESSION and DESCRIPTION for each patient
df_img['img_text'] = df_img['IMPRESSION'].fillna('') + ' ' + df_img['DESCRIPTION'].fillna('')

# Aggregate per patient
patient_texts = df_img.groupby('PATIENT_ID')['img_text'].apply(
    lambda x: ' '.join(x.fillna('').tolist())
).reset_index()
patient_texts['text_len'] = patient_texts['img_text'].str.len()
print(f"  Imaging: {len(patient_texts)} patients")
print(f"  Avg text length: {patient_texts['text_len'].mean():.0f}")

# TF-IDF on imaging text
img_texts = patient_texts['img_text'].fillna('').tolist()
tfidf_img = vectorizer.fit_transform(img_texts)
svd_img = TruncatedSVD(n_components=32)
embeddings_img = svd_img.fit_transform(tfidf_img)
print(f"  Imaging embeddings: {embeddings_img.shape}")

img_features = pd.DataFrame({'PATIENT_ID': patient_texts['PATIENT_ID'].values})
for i in range(embeddings_img.shape[1]):
    img_features[f'TEXT_IMG_{i}'] = embeddings_img[:, i]

# Already one row per patient since we grouped by PATIENT_ID
df = df.merge(img_features, on='PATIENT_ID', how='left')
text_img_cols = [c for c in df.columns if c.startswith('TEXT_IMG_')]
text_img_cols = [c for c in text_img_cols if df[c].notna().sum() > 100]
print(f"  Added {len(text_img_cols)} text features from imaging")

# ============================================================
# 5. Build clean feature set
# ============================================================
print("\nBuilding clean feature set...")

# Remove leaked features
df_clean = df.drop(columns=[c for c in leaked_features if c in df.columns])

# Exclude columns
exclude = ['PATIENT_ID', 'VISIT_ID']
outcome_cols = [c for c in df_clean.columns if c.startswith('OUTCOME_') or c == 'TREAT_RESULT']
exclude.extend(outcome_cols)

feature_cols = [c for c in df_clean.columns if c not in exclude]

# Drop high-missing
missing_pct = df_clean[feature_cols].isnull().mean()
drop_cols = missing_pct[missing_pct > 0.80].index.tolist()
feature_cols = [c for c in feature_cols if c not in drop_cols]

print(f"  Final features: {len(feature_cols)}")
print(f"  Text features: {len([c for c in feature_cols if c.startswith('TEXT_')])}")

# ============================================================
# 6. Train clean model
# ============================================================
print("\n" + "="*60)
print("  CLEAN MODEL TRAINING (no leakage features)")
print("="*60)

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, recall_score
import xgboost as xgb
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

X = df_clean[feature_cols].copy()
y = df_clean[TARGET].values

# Impute and scale
imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()
X_processed = scaler.fit_transform(imputer.fit_transform(X))

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42, stratify=y
)

# Models
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Logistic Regression': LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42),
    'XGBoost': xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                  scale_pos_weight=(y_train==0).sum()/(y_train==1).sum(),
                                  random_state=42, eval_metric='logloss', verbosity=0),
    'LightGBM': lgb.LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.05,
                                    class_weight='balanced', random_state=42, verbose=-1),
}

print(f"\n  Train: {X_train.shape}, Test: {X_test.shape}")
print(f"  y distribution: train={dict(zip(*np.unique(y_train, return_counts=True)))}, "
      f"test={dict(zip(*np.unique(y_test, return_counts=True)))}")

results = []
for name, model in models.items():
    scores = cross_validate(model, X_train, y_train, cv=cv,
                           scoring=['roc_auc', 'average_precision'],
                           n_jobs=-1)
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    results.append({
        'Model': name,
        'CV_AUC': round(scores['test_roc_auc'].mean(), 4),
        'CV_AUC_std': round(scores['test_roc_auc'].std(), 4),
        'CV_AUPRC': round(scores['test_average_precision'].mean(), 4),
        'Test_AUC': round(roc_auc_score(y_test, y_proba), 4),
        'Test_AUPRC': round(average_precision_score(y_test, y_proba), 4),
    })
    print(f"  {name}: CV AUC={results[-1]['CV_AUC']:.4f} ± {results[-1]['CV_AUC_std']:.4f}, "
          f"Test AUC={results[-1]['Test_AUC']:.4f}")

df_results = pd.DataFrame(results).set_index('Model')
print(f"\n{df_results.to_string()}")
df_results.to_csv(out_dir / "model_results_clean.csv")

# ============================================================
# 7. Ablation: with vs without text features
# ============================================================
print(f"\n{'='*60}")
print("  ABLATION: Text features contribution")
print("="*60)

text_cols_all = [c for c in feature_cols if c.startswith('TEXT_')]
struct_cols = [c for c in feature_cols if not c.startswith('TEXT_')]

for label, cols in [('Structured only', struct_cols), 
                     ('Structured + Text', feature_cols)]:
    X_sub = df_clean[cols].copy()
    X_sub = scaler.fit_transform(imputer.fit_transform(X_sub))
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sub, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model = lgb.LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.05,
                                class_weight='balanced', random_state=42, verbose=-1)
    model.fit(X_tr, y_tr)
    y_pr = model.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, y_pr)
    auprc = average_precision_score(y_te, y_pr)
    print(f"  {label:25s}: AUC={auc:.4f}, AUPRC={auprc:.4f}")

# ============================================================
# 8. Save final dataset (ensure no duplicate patients)
# ============================================================
# Deduplicate in case of merge artifacts
df_clean = df_clean.drop_duplicates(subset='PATIENT_ID', keep='first')
print(f"\nFinal dedup: {df_clean.shape}")
df_clean.to_csv(out_dir / "patient_features_clean.csv", index=False)
print("Done!")
