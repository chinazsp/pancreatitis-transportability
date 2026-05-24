# Pancreatitis-ML

Code repository for: **"From Data Preprocessing to Cross-Population Transportability: A Multi-Modal Framework for Predicting Adverse Outcomes in Acute Pancreatitis"**

## Repository Structure

```
├── preprocessing/           # Data quality pipeline and feature engineering
│   ├── audit_data_quality.py        # Comprehensive data quality audit
│   ├── step1_build_dataset.py       # Multi-source data integration
│   ├── step2_outcomes_features.py   # Outcome definition + structured features
│   ├── step3_feature_engineering.py # Text features (TF-IDF + SVD)
│   └── rebuild_features_v3.py      # Final feature matrix assembly
├── modeling/                # Model training and optimization
│   ├── step4_train_models.py        # LightGBM + XGBoost training
│   ├── step5_clean_model_text.py    # Multi-modal (structured + text) training
│   ├── step6_final_model.py         # Final ensemble + hyperparameter tuning
│   ├── full_optimization.py         # Optuna Bayesian optimization
│   └── bert_encode.py               # Clinical text encoding
├── external_validation/     # Cross-population validation on eICU-CRD
│   ├── external_validation_v4.py    # eICU cohort construction + validation
│   ├── comprehensive_optimization.py # Multi-model benchmark (LGB/XGB/CB)
│   ├── supplementary_optimization.py # Bidirectional + population-aligned
│   ├── multi_task_validation.py     # Multi-task complication prediction
│   └── multi_task_fix.py            # Fixed complication extraction
├── transfer_learning/       # Transfer learning experiments
│   └── transfer_learning.py         # 6 strategies: warm-start, joint, etc.
├── figures/                 # Figure generation
│   ├── final_figures.py             # Main figures (ROC, SHAP, DCA, etc.)
│   └── additional_figures.py        # SHAP dependence, heatmap, external
├── requirements.txt
└── README.md
```

## Key Results

| Metric | Value |
|--------|-------|
| Internal AUC (5-fold CV) | 0.931 [0.922, 0.938] |
| BISAP AUC | 0.636 |
| SIRS AUC | 0.631 |
| Data quality pipeline gain | +0.047 AUC |
| Text feature contribution | +0.013 AUC |
| External AUC (eICU, optimized) | 0.78 [0.76, 0.81] |
| APACHE IV reference | 0.78 |

## Requirements

- Python 3.9+
- See `requirements.txt` for package dependencies

## Data Availability

The development dataset (Chinese hospital EHR) cannot be shared publicly due to institutional data governance policies. The eICU Collaborative Research Database (v2.0) is available via [PhysioNet](https://physionet.org/content/eicu-crd/2.0/) with appropriate credentialing.

## Citation

If you use this code, please cite:

```
Zhao S, Yang B, Li X, Lu Y, Tang G.
From Data Preprocessing to Cross-Population Transportability: 
A Multi-Modal Framework for Predicting Adverse Outcomes in 
Acute Pancreatitis. (under review)
```
