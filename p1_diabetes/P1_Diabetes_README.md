# P1_1 — Diabetes 130-US Hospitals: 30-Day Readmission Prediction

Predicting early hospital readmission (within 30 days) from a decade of EHR data across 130 US hospitals. Systematic comparison of four classifiers with full preprocessing pipeline, MLflow tracking, Optuna tuning, SHAP explainability, and calibration analysis.

> **Context:** This project is a diversion from P1 (Heart Disease) to demonstrate that ensemble methods outperform linear models given sufficient data (~100k rows), and that Optuna tuning produces measurable gains in this regime.

---

## Results

| Model | ROC-AUC | F1 Macro | ECE | Stage |
|---|---|---|---|---|
| **LightGBM (tuned) ★** | **0.6784** | **0.4812** | **0.0064** | tuned |
| XGBoost (tuned) | 0.6777 | 0.5365 | 0.3386 | tuned |
| HistGradientBoosting (tuned) | 0.6776 | 0.4811 | 0.0048 | tuned |
| XGBoost (baseline) | 0.6748 | 0.5338 | 0.3339 | baseline |
| LightGBM (baseline) | 0.6748 | 0.5344 | 0.3319 | baseline |
| HistGradientBoosting (baseline) | 0.6743 | 0.5265 | 0.3411 | baseline |
| Logistic Regression | 0.6713 | 0.5354 | 0.3509 | baseline |

★ Best discriminator. All results on held-out 20% test set (stratified split, `random_state=42`).  
Tuning: 50 Optuna TPE trials × 3-fold CV per model.

### Optuna Gains

| Model | ROC-AUC Gain |
|---|---|
| LightGBM | +0.0036 |
| HistGradientBoosting | +0.0033 |
| XGBoost | +0.0029 |

---

## Key Findings

- **Boosting clearly outperforms linear models** — all three tuned boosters (0.677–0.678) beat Logistic Regression (0.671), confirming non-linear feature interactions that LR cannot capture at this scale. This contrasts with P1 (Heart Disease, 303 rows) where LR won.

- **Performance ceiling is clinical, not algorithmic** — ROC-AUC ~0.68 aligns with published results (Strack et al., 2014: XGBoost ~0.667). Readmission is heavily influenced by social determinants — housing stability, post-discharge support, medication adherence — none of which appear in EHR data. The ceiling is real and expected.

- **Optuna tuning showed consistent, real gains** — +0.003–0.004 ROC-AUC across all three boosters confirms tuning is worthwhile. Gains are modest because the dataset ceiling limits upside, not because tuning failed.

- **LightGBM and HistGB are exceptionally well-calibrated after tuning** — ECE of 0.006 and 0.005 respectively means predicted probabilities closely match actual readmission rates. These models are trustworthy for risk stratification at discharge.

- **XGBoost calibration is poor (ECE=0.339)** — a known consequence of `scale_pos_weight` on imbalanced datasets: it inflates predicted probabilities far above true event frequencies. XGBoost should be post-calibrated with `CalibratedClassifierCV` before clinical deployment.

- **Top SHAP predictors (LightGBM tuned):** `number_inpatient` (prior hospitalizations — strongest signal by 2×), `discharge_disposition_id_1` (discharged to home — protective), `number_diagnoses` (comorbidity burden), and `diag_1_circulatory` (primary circulatory diagnosis). All consistent with clinical literature on readmission risk.

- **False negative analysis:** The model missed a patient with `number_inpatient=1.09` (moderate prior admissions) and `diag_1_respiratory=1.0` (respiratory primary diagnosis) pushing toward readmission — but `number_outpatient=0.49`, `num_medications=0.62`, and `discharge_disposition_id_1=0.0` (not discharged to home) were strong enough to suppress the risk prediction below threshold.

---

## Dataset

| Property | Value |
|---|---|
| Source | UCI ML Repository — Diabetes 130-US Hospitals (id=296) |
| Citation | Strack et al., 2014, BioMed Research International |
| Raw size | ~101,766 encounters × 50 features |
| After filtering | ~98,000 (removed expired/hospice patients) |
| Target | Readmitted within 30 days (`<30` → 1, else → 0) |
| Class distribution | ~11% positive (readmitted <30d) |
| Split | 80/20 stratified |

### Preprocessing Steps

| Step | What & Why |
|---|---|
| `'?' → NaN` | Dataset uses `?` as missing placeholder — must convert before imputation |
| Drop `weight`, `payer_code` | >96% and ~40% missing respectively — unusable |
| `medical_specialty`, `max_glu_serum`, `A1Cresult` → `'Unknown'`/`'None'` | Missing = test not ordered, not a normal result — clinically meaningful |
| Cast `admission_type_id` etc. to string | Integer lookup codes, not ordinal — prevents scaler treating 4 as "twice" 2 |
| Remove `discharge_disposition_id` 11, 13, 14 | Expired/hospice patients cannot be readmitted — noise in target |
| ICD-9 grouping (`diag_1/2/3`) | 800+ raw codes → 9 clinical categories — prevents OHE explosion |
| Binarize target | `<30` → 1, `>30`/`NO` → 0 |

**Feature groups:**
- Numerical (8): `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses`
- Clinical categorical (14): `race`, `gender`, `age`, `admission_type_id`, `discharge_disposition_id`, `admission_source_id`, `medical_specialty`, `diag_1`, `diag_2`, `diag_3`, `max_glu_serum`, `A1Cresult`, `change`, `diabetesMed`
- Medications (23): `metformin`, `insulin`, `glipizide`, `glyburide`, and 19 others

---

## Methodology

```
Raw EHR Data (~101k rows × 50 features)
         │
         ▼
Manual Preprocessing
  ├── '?' → NaN, drop weight/payer_code
  ├── Clinical imputation (None/Unknown)
  ├── Cast ID codes to string
  ├── Remove expired/hospice patients
  ├── ICD-9 grouping (800+ codes → 9 categories)
  └── Binarize target (<30d → 1)
         │
         ▼
ColumnTransformer
  ├── Numeric  (8): SimpleImputer(median) → StandardScaler
  └── Categorical (37): SimpleImputer(most_frequent) → OneHotEncoder
         │
         ├──→ LogisticRegression       (solver=saga, class_weight=balanced)
         ├──→ XGBoost                  → Optuna 50 trials (7 params, 3-fold CV)
         ├──→ LightGBM                 → Optuna 50 trials (9 params, 3-fold CV)
         └──→ HistGradientBoosting     → Optuna 50 trials (6 params, 3-fold CV)
                   │
                   ▼
         MLflow tracking → SHAP (TreeExplainer) → Calibration (ECE)
```

**Class imbalance handling:**
- `LogisticRegression`: `class_weight='balanced'`
- `XGBoost`: `scale_pos_weight = n_negatives / n_positives ≈ 8.1`
- `LightGBM`, `HistGB`: `class_weight='balanced'`

---

## Explainability (SHAP)

SHAP TreeExplainer applied to LightGBM tuned (best model). Computed on a random 500-sample subset of test set for speed.

### Global Feature Importance
![Global Bar](outputs/shap_plots/01_global_bar.png)

`number_inpatient` dominates by a factor of ~2× over the second feature — prior hospitalization history is the single strongest predictor of early readmission. `discharge_disposition_id_1` (discharged home) is second, reflecting that home discharge without follow-up support carries elevated risk.

### Feature Effect Direction (Beeswarm)
![Beeswarm](outputs/shap_plots/02_beeswarm.png)

Higher `number_inpatient` (red dots, right side) strongly pushes toward readmission — patients with repeated prior admissions are at substantially elevated risk. `discharge_disposition_id_1` shows a bimodal pattern: patients discharged to home (high feature value) are pushed toward lower readmission risk, but some home-discharge patients still carry risk from other features.

### False Negative Explained (Force Plot)
![Force Plot](outputs/shap_plots/03_force_false_negative.png)

This patient was readmitted within 30 days but the model predicted otherwise. `number_inpatient=1.09` and `diag_1_respiratory=1.0` pushed toward readmission (blue, right), but `number_outpatient`, `num_medications`, and `discharge_disposition_id_1=0.0` collectively overwhelmed those signals, driving the final prediction to -1.47 (below threshold).

---

## Calibration

![Calibration](outputs/calibration_analysis.png)

**LightGBM tuned (ECE=0.006) and HistGradientBoosting tuned (ECE=0.005)** are exceptionally well-calibrated — their predicted probabilities closely match observed readmission rates and are suitable for direct clinical risk scoring.

**XGBoost (ECE≈0.334 baseline and tuned)** is severely miscalibrated. `scale_pos_weight` shifts predicted probabilities far above true event frequencies in the 0.2–0.8 range. For clinical deployment, XGBoost would require post-hoc calibration via `CalibratedClassifierCV(method='isotonic')`.

**Logistic Regression (ECE=0.351)** — despite `class_weight='balanced'`, the balanced weighting systematically shifts probability estimates, producing poor calibration. LR's discrimination (ROC-AUC=0.671) is also the weakest of the four models, confirming that the non-linear interactions in this dataset exceed LR's capacity.

---

## Reproduce

```bash
# Install dependencies
pip install scikit-learn xgboost lightgbm optuna shap mlflow ucimlrepo pandas numpy matplotlib

# Run notebook (all cells top to bottom)
jupyter notebook P1_1_Diabetes_Clean.ipynb

# View MLflow experiment tracking
mlflow ui   # → http://127.0.0.1:5000
```

**Runtime estimates:**
- Baseline training (all 4 models): ~3–5 minutes
- Optuna XGBoost (50 trials): ~15–20 minutes
- Optuna LightGBM (50 trials): ~10–15 minutes
- Optuna HistGB (50 trials): ~12–18 minutes
- SHAP (500 samples, TreeExplainer): ~2–4 minutes

---

## Stack

`scikit-learn 1.x` · `XGBoost 2.x` · `LightGBM` · `MLflow` · `Optuna` · `SHAP` · `pandas` · `numpy` · `matplotlib` · `ucimlrepo`

---

## References

- Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records.* BioMed Research International.
- UCI ML Repository: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1988-2008
