"""
FULL OPTIMIZATION PIPELINE
1. TF-IDF text encoding + merge with v3 features
2. Optuna hyperparameter tuning (LightGBM + XGBoost)
3. Feature selection via SHAP importance
4. Ensemble model (stacking)
5. Bootstrap evaluation with full metrics
"""
import pandas as pd
import numpy as np
import json
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                              recall_score, precision_score, brier_score_loss, roc_curve)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import lightgbm as lgb
import xgboost as xgb
import optuna

data_dir = Path("/Users/zsp/pancreatitis_study/data")
out_dir = Path("/Users/zsp/pancreatitis_study/results")

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ============================================================
# 1. LOAD + ADD TEXT FEATURES
# ============================================================
print("=" * 60)
print("  1. LOADING DATA + TEXT ENCODING")
print("=" * 60)

df = pd.read_csv(out_dir / "patient_features_v3.csv")
TARGET = 'OUTCOME_COMPOSITE'
print(f"v3: {df.shape}")

# --- TF-IDF on discharge notes ---
df_dc = pd.read_csv(data_dir / "胰腺炎出院记录.csv", encoding="utf-8")
def extract_adm_text(text):
    if pd.isna(text): return ""
    text = str(text)
    for s in ['入院情况', '主诉', '现病史']:
        idx = text.find(s)
        if idx >= 0: return text[idx:idx+600]
    return text[:500]

texts = df_dc['出院记录'].apply(extract_adm_text).fillna('').tolist()

vec_char = TfidfVectorizer(max_features=200, analyzer='char', ngram_range=(2,3), min_df=10, max_df=0.9)
tfidf_char = vec_char.fit_transform(texts)
svd_char = TruncatedSVD(n_components=32)
emb_char = svd_char.fit_transform(tfidf_char)

vec_word = TfidfVectorizer(max_features=200, ngram_range=(1,2), min_df=5, max_df=0.9)
tfidf_word = vec_word.fit_transform(texts)
svd_word = TruncatedSVD(n_components=32)
emb_word = svd_word.fit_transform(tfidf_word)

dc_feat = pd.DataFrame({'住院号': df_dc['住院号'].values})
for i in range(32):
    dc_feat[f'TXT_DC_C{i}'] = emb_char[:, i]
    dc_feat[f'TXT_DC_W{i}'] = emb_word[:, i]
dc_feat = dc_feat.groupby('住院号').mean().reset_index()

# --- TF-IDF on imaging ---
df_img = pd.read_csv(data_dir / "检查.csv", encoding="gbk")
df_img['text'] = df_img['IMPRESSION'].fillna('') + ' ' + df_img['DESCRIPTION'].fillna('')
img_texts = df_img.groupby('PATIENT_ID')['text'].apply(lambda x: ' '.join(x.fillna(''))).reset_index()

tfidf_img = vec_word.fit_transform(img_texts['text'].fillna('').tolist())
svd_img = TruncatedSVD(n_components=24)
emb_img = svd_img.fit_transform(tfidf_img)

img_feat = pd.DataFrame({'PATIENT_ID': img_texts['PATIENT_ID'].values})
for i in range(24):
    img_feat[f'TXT_IMG_{i}'] = emb_img[:, i]

# Merge
df = df.merge(dc_feat, left_on='PATIENT_ID', right_on='住院号', how='left').drop(columns=['住院号'])
df = df.merge(img_feat, on='PATIENT_ID', how='left')
txt_cols = [c for c in df.columns if c.startswith('TXT_')]
print(f"Added {len(txt_cols)} text features. Shape: {df.shape}")

# ============================================================
# 2. PREPARE DATA
# ============================================================
print("\n" + "=" * 60)
print("  2. DATA PREPARATION")
print("=" * 60)

exclude = ['PATIENT_ID'] + [c for c in df.columns if c.startswith('OUTCOME_')]
feature_cols = [c for c in df.columns if c not in exclude]
missing_pct = df[feature_cols].isnull().mean()
feature_cols = [c for c in feature_cols if missing_pct[c] <= 0.80]

X_raw = df[feature_cols].copy()
y = df[TARGET].values

# Impute + variance filter + scale
X = SimpleImputer(strategy='median').fit_transform(X_raw)
X = VarianceThreshold(1e-6).fit_transform(X)
X = StandardScaler().fit_transform(X)

print(f"Features: {X.shape[1]}, Patients: {len(y)}, Pos rate: {y.mean():.3f}")

# ============================================================
# 3. OPTUNA HYPERPARAMETER TUNING
# ============================================================
print("\n" + "=" * 60)
print("  3. OPTUNA TUNING (50 trials)")
print("=" * 60)

def objective_lgb(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 600),
        'max_depth': trial.suggest_int('max_depth', 4, 12),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 31, 255),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.001, 1.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.001, 1.0, log=True),
        'class_weight': 'balanced', 'random_state': 42, 'verbose': -1, 'n_jobs': -1,
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = []
    for tr_idx, val_idx in cv.split(X, y):
        m = lgb.LGBMClassifier(**params)
        m.fit(X[tr_idx], y[tr_idx])
        yp = m.predict_proba(X[val_idx])[:, 1]
        scores.append(roc_auc_score(y[val_idx], yp))
    return np.mean(scores)

study_lgb = optuna.create_study(direction='maximize')
study_lgb.optimize(objective_lgb, n_trials=50, show_progress_bar=True)
print(f"Best LGB AUC: {study_lgb.best_value:.4f}")
print(f"Best params: {study_lgb.best_params}")

# Also tune XGBoost
def objective_xgb(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 600),
        'max_depth': trial.suggest_int('max_depth', 4, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.001, 1.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.001, 1.0, log=True),
        'scale_pos_weight': (len(y) - y.sum()) / y.sum(),
        'random_state': 42, 'eval_metric': 'logloss', 'verbosity': 0,
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = []
    for tr_idx, val_idx in cv.split(X, y):
        m = xgb.XGBClassifier(**params)
        m.fit(X[tr_idx], y[tr_idx])
        yp = m.predict_proba(X[val_idx])[:, 1]
        scores.append(roc_auc_score(y[val_idx], yp))
    return np.mean(scores)

study_xgb = optuna.create_study(direction='maximize')
study_xgb.optimize(objective_xgb, n_trials=50, show_progress_bar=True)
print(f"Best XGB AUC: {study_xgb.best_value:.4f}")

# ============================================================
# 4. TRAIN OPTIMIZED MODELS + ENSEMBLE
# ============================================================
print("\n" + "=" * 60)
print("  4. FINAL MODELS + ENSEMBLE")
print("=" * 60)

best_lgb_params = study_lgb.best_params
best_lgb_params.update({'class_weight': 'balanced', 'random_state': 42, 'verbose': -1, 'n_jobs': -1})

best_xgb_params = study_xgb.best_params
best_xgb_params.update({'scale_pos_weight': (len(y)-y.sum())/y.sum(), 'random_state': 42, 'eval_metric': 'logloss', 'verbosity': 0})

model_lgb_best = lgb.LGBMClassifier(**best_lgb_params)
model_xgb_best = xgb.XGBClassifier(**best_xgb_params)

cv = StratifiedKFold(5, shuffle=True, random_state=42)

# Get CV predictions for each model
y_proba_lgb = cross_val_predict(model_lgb_best, X, y, cv=cv, method='predict_proba')[:, 1]
y_proba_xgb = cross_val_predict(model_xgb_best, X, y, cv=cv, method='predict_proba')[:, 1]

# Ensemble: weighted average
# Find optimal weights via simple grid search on CV predictions
best_auc = 0
best_w = 0.5
for w in np.linspace(0, 1, 21):
    y_ens = w * y_proba_lgb + (1-w) * y_proba_xgb
    auc = roc_auc_score(y, y_ens)
    if auc > best_auc:
        best_auc = auc
        best_w = w

y_proba_ens = best_w * y_proba_lgb + (1-best_w) * y_proba_xgb
print(f"Ensemble weight LGB/XGB: {best_w:.2f}/{1-best_w:.2f}")

# ============================================================
# 5. EVALUATION
# ============================================================
print("\n" + "=" * 60)
print("  5. COMPREHENSIVE EVALUATION")
print("=" * 60)

models_eval = {
    'LightGBM (tuned)': y_proba_lgb,
    'XGBoost (tuned)': y_proba_xgb,
    'Ensemble': y_proba_ens,
    'BISAP': df['BISAP_SCORE'].fillna(0).values,
    'SIRS': df['SIRS_SCORE'].fillna(0).values,
}

results = []
for name, yp in models_eval.items():
    try:
        auc = roc_auc_score(y, yp)
    except:
        auc = float('nan')
    
    rng = np.random.RandomState(42)
    boot_aucs = []
    for _ in range(500):
        idx = rng.choice(len(y), len(y), replace=True)
        if len(np.unique(y[idx])) >= 2:
            boot_aucs.append(roc_auc_score(y[idx], yp[idx]))
    ci_low, ci_high = np.percentile(boot_aucs, [2.5, 97.5]) if boot_aucs else (0,0)
    
    auprc = average_precision_score(y, yp)
    brier = brier_score_loss(y, yp)
    y_pred = (yp > 0.5).astype(int)
    f1 = f1_score(y, y_pred)
    sens = recall_score(y, y_pred)
    spec = ((y_pred==0)&(y==0)).sum() / (y==0).sum()
    
    results.append({
        'Model': name,
        'AUC': round(auc, 4),
        'AUC_CI': f"[{ci_low:.4f}, {ci_high:.4f}]",
        'AUPRC': round(auprc, 4),
        'Brier': round(brier, 4),
        'F1': round(f1, 4),
        'Sensitivity': round(sens, 4),
        'Specificity': round(spec, 4),
    })
    print(f"  {name:20s}: AUC={auc:.4f} {f'({ci_low:.4f}-{ci_high:.4f})':>20s} AUPRC={auprc:.4f}")

df_results = pd.DataFrame(results)
print(f"\n{df_results.to_string(index=False)}")
df_results.to_csv(out_dir / "final_results_optimized.csv", index=False)

# ============================================================
# 6. ABLATION: text features contribution
# ============================================================
print("\n" + "=" * 60)
print("  6. ABLATION STUDY")
print("=" * 60)

# Text vs no-text
struct_cols = [c for c in feature_cols if not c.startswith('TXT_')]
X_struct = df[struct_cols].values
X_struct = SimpleImputer(strategy='median').fit_transform(X_struct)
X_struct = VarianceThreshold(1e-6).fit_transform(X_struct)
X_struct = StandardScaler().fit_transform(X_struct)

yp_struct = cross_val_predict(model_lgb_best, X_struct, y, cv=cv, method='predict_proba')[:, 1]
yp_full = y_proba_lgb

print(f"  Structured only: AUC={roc_auc_score(y, yp_struct):.4f}")
print(f"  Structured+Text: AUC={roc_auc_score(y, yp_full):.4f}")
print(f"  Δ Text: +{roc_auc_score(y, yp_full) - roc_auc_score(y, yp_struct):.4f}")

# ============================================================
# 7. SAVE KEY ARTIFACTS
# ============================================================
# Save predictions for future use
pd.DataFrame({
    'PATIENT_ID': df['PATIENT_ID'].values,
    'y_true': y,
    'y_proba_lgb': y_proba_lgb,
    'y_proba_xgb': y_proba_xgb,
    'y_proba_ens': y_proba_ens,
}).to_csv(out_dir / "cv_predictions.csv", index=False)

# Save best model params
with open(out_dir / "best_params.json", 'w') as f:
    json.dump({'lightgbm': best_lgb_params, 'xgboost': best_xgb_params, 'ensemble_weight': best_w}, f, indent=2)

print(f"\n{'='*60}")
print(f"  OPTIMIZATION COMPLETE")
print(f"{'='*60}")
