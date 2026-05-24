"""
BERT Text Encoding for Clinical Notes
- Encode discharge notes (admission-relevant text)
- Encode imaging impressions
- Generate patient-level text embeddings
- Compare with TF-IDF baseline
"""
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")

# ============================================================
# 1. Load BERT model
# ============================================================
MODEL_NAME = 'bert-base-chinese'
BATCH_SIZE = 32
MAX_LENGTH = 512

print(f"Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = model.to(device)
model.eval()
print(f"Model on {device}")

def encode_texts(texts, batch_size=BATCH_SIZE, max_length=MAX_LENGTH):
    """Encode list of texts to [CLS] embeddings"""
    all_embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch = [str(t)[:max_length * 4] for t in texts[i:i+batch_size]]  # Truncate input
        
        inputs = tokenizer(
            batch, padding=True, truncation=True,
            max_length=max_length, return_tensors='pt'
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            # Use [CLS] token embedding
            embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        all_embeddings.append(embeddings)
        
        if (i // batch_size) % 10 == 0:
            print(f"  {min(i+batch_size, len(texts))}/{len(texts)}")
    
    return np.vstack(all_embeddings)

# ============================================================
# 2. Encode Discharge Notes
# ============================================================
print("\n" + "="*60)
print("  ENCODING DISCHARGE NOTES")
print("="*60)

df_dc = pd.read_csv(data_dir / "胰腺炎出院记录.csv", encoding="utf-8")
print(f"  {len(df_dc)} notes")

# Extract admission-relevant portion (first 500 chars)
def extract_admission_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    # Try to find key sections
    for section in ['入院情况', '主诉', '现病史', '体格检查']:
        idx = text.find(section)
        if idx >= 0:
            return text[idx:idx+600]
    return text[:500]

df_dc['adm_text'] = df_dc['出院记录'].apply(extract_admission_text)
print(f"  Avg text length: {df_dc['adm_text'].str.len().mean():.0f} chars")

texts = df_dc['adm_text'].tolist()
embeddings = encode_texts(texts)
print(f"  Embeddings: {embeddings.shape}")

# Reduce with PCA to manageable dimensions
from sklearn.decomposition import PCA
pca_dc = PCA(n_components=64)
emb_dc_reduced = pca_dc.fit_transform(embeddings)
print(f"  PCA 768→64, explained var: {pca_dc.explained_variance_ratio_.sum():.2%}")

# Build feature dataframe
dc_features = pd.DataFrame({'住院号': df_dc['住院号'].values})
for i in range(64):
    dc_features[f'BERT_DC_{i}'] = emb_dc_reduced[:, i]

# Aggregate per patient (mean if multiple notes)
dc_agg = dc_features.groupby('住院号').mean().reset_index()

# ============================================================
# 3. Encode Imaging Impressions
# ============================================================
print("\n" + "="*60)
print("  ENCODING IMAGING REPORTS")
print("="*60)

df_img = pd.read_csv(data_dir / "检查.csv", encoding="gbk")
df_img['img_text'] = df_img['IMPRESSION'].fillna('') + ' ' + df_img['DESCRIPTION'].fillna('')

# Aggregate per patient (concatenate all reports)
patient_texts = df_img.groupby('PATIENT_ID')['img_text'].apply(
    lambda x: ' '.join(x.fillna('').tolist())
).reset_index()
patient_texts['text_len'] = patient_texts['img_text'].str.len()
print(f"  {len(patient_texts)} patients, avg text: {patient_texts['text_len'].mean():.0f} chars")

img_embeddings = encode_texts(patient_texts['img_text'].tolist())
print(f"  Embeddings: {img_embeddings.shape}")

pca_img = PCA(n_components=32)
emb_img_reduced = pca_img.fit_transform(img_embeddings)
print(f"  PCA 768→32, explained var: {pca_img.explained_variance_ratio_.sum():.2%}")

img_features = pd.DataFrame({'PATIENT_ID': patient_texts['PATIENT_ID'].values})
for i in range(32):
    img_features[f'BERT_IMG_{i}'] = emb_img_reduced[:, i]

# ============================================================
# 4. Merge with patient features
# ============================================================
print("\n" + "="*60)
print("  MERGING WITH PATIENT DATA")
print("="*60)

df_pat = pd.read_csv(out_dir / "patient_features_v3.csv")

# Map 住院号 to PATIENT_ID for discharge notes
df_pat = df_pat.merge(dc_agg, left_on='PATIENT_ID', right_on='住院号', how='left')
df_pat = df_pat.drop(columns=['住院号'])

# Merge imaging
df_pat = df_pat.merge(img_features, on='PATIENT_ID', how='left')

# Count BERT features
bert_cols = [c for c in df_pat.columns if c.startswith('BERT_')]
print(f"  Added {len(bert_cols)} BERT features")
print(f"  Final shape: {df_pat.shape}")

# ============================================================
# 5. Quick model comparison: with vs without BERT
# ============================================================
print("\n" + "="*60)
print("  BERT ABLATION")
print("="*60)

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb

TARGET = 'OUTCOME_COMPOSITE'
model = lgb.LGBMClassifier(
    n_estimators=400, max_depth=7, learning_rate=0.03,
    num_leaves=127, min_child_samples=20,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=0.1,
    class_weight='balanced', random_state=42, verbose=-1, n_jobs=-1
)
cv = StratifiedKFold(5, shuffle=True, random_state=42)

for label, col_filter in [
    ('Structured only', lambda c: not c.startswith('BERT_')),
    ('Structured + BERT', lambda c: True),
]:
    cols = [c for c in df_pat.columns if c not in ['PATIENT_ID'] 
            and not c.startswith('OUTCOME_') and col_filter(c)]
    cols = [c for c in cols if df_pat[c].isnull().mean() <= 0.80]
    
    X = df_pat[cols].values
    y = df_pat[TARGET].values
    
    X = SimpleImputer(strategy='median').fit_transform(X)
    X = VarianceThreshold(1e-6).fit_transform(X)
    X = StandardScaler().fit_transform(X)
    
    y_proba = cross_val_predict(model, X, y, cv=cv, method='predict_proba')[:, 1]
    auc = roc_auc_score(y, y_proba)
    auprc = average_precision_score(y, y_proba)
    print(f"  {label:25s}: {X.shape[1]:>4d} features → AUC={auc:.4f}, AUPRC={auprc:.4f}")

# ============================================================
# 6. Save
# ============================================================
df_pat.to_csv(out_dir / "patient_features_v3_bert.csv", index=False)
print(f"\nSaved: patient_features_v3_bert.csv ({df_pat.shape})")
print("Done!")
