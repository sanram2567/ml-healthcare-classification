# P1 — UCI Heart Disease Classification

Systematic comparison of three classifiers on the UCI Heart Disease dataset, with full sklearn Pipeline design, MLflow experiment tracking, Optuna hyperparameter tuning, SHAP explainability, and calibration analysis.

---

## Results

| Model | ROC-AUC | F1 Macro | ECE | Stage |
|---|---|---|---|---|
| **Logistic Regression ★** | **0.9665** | **0.8851** | **0.0825** | baseline |
| Gradient Boosting (tuned) | 0.9578 | 0.8848 | 0.1122 | tuned |
| Random Forest (tuned) | 0.9502 | 0.8688 | 0.1072 | tuned |

★ Best model. All results on held-out 20% test set (stratified split, `random_state=42`).  
Tuning: 50 Optuna TPE trials × 5-fold CV per ensemble model.

---

## Key Findings

- **Logistic Regression outperformed both ensembles** — on 303 rows with strong linear separability (thalassemia type, vessel count, chest pain type), L2-regularized LR is the correct model. Ensembles did not have enough data to learn meaningful non-linear splits.

- **Optuna confirmed the ceiling, not missed it** — even with optimal hyperparameters, tuned GB (0.9578) and RF (0.9502) could not close the gap to LR (0.9665). This is a valid finding: the relationship between features and heart disease is near-linear in this dataset.

- **Calibration favors LR** — LR achieved ECE=0.083, closest to the 0.08 threshold. Ensembles showed ECE > 0.10, consistent with the known tendency of tree ensembles to overfit probability estimates on small datasets.

- **Top SHAP predictors (LR):** `ca_0.0` (zero major vessels — dominant protective signal), `cp_4.0` (asymptomatic chest pain — counterintuitively high risk), `thal_7.0` (reversible defect), and `thalach` (max heart rate — higher = lower risk). All four align with established cardiology literature.

- **False negative analysis:** Patient idx=37 was predicted disease-free despite having `oldpeak=1.79` and `slope_2.0=1` — features pushing toward disease — while `ca_0.0=1`, `thal_3.0=1` (normal thalassemia), and low cholesterol overwhelmed the model's risk estimate. A genuine edge case.

---

## Dataset

| Property | Value |
|---|---|
| Source | UCI ML Repository — Heart Disease (id=45) |
| Citation | Detrano et al., Cleveland Clinic Foundation |
| Size | 303 patients × 13 features |
| Target | Presence of heart disease (binary: 0/1) |
| Missing values | `ca`, `thal` — handled by `SimpleImputer` in pipeline |
| Split | 80/20 stratified |

**Feature groups:**
- Numerical (5): `age`, `trestbps`, `chol`, `thalch`, `oldpeak`
- Categorical (8): `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`

---

## Methodology

```
Raw Data (303 × 13, mixed types)
         │
         ▼
ColumnTransformer
  ├── Numeric  (5): SimpleImputer(median)  → StandardScaler
  └── Categorical (8): SimpleImputer(most_frequent) → OneHotEncoder
         │
         ├──→ LogisticRegression   (C=1.0, solver=lbfgs)
         ├──→ RandomForest         → Optuna 50 trials (5-fold CV)
         └──→ GradientBoosting     → Optuna 50 trials (5-fold CV)
                   │
                   ▼
         MLflow tracking → SHAP (LinearExplainer) → Calibration (ECE)
```

**Why Pipeline over manual fitting:** Scaler fits only on training data and is applied to test data — prevents data leakage. All preprocessing and model steps are version-controlled as a single MLflow artifact.

---

## Explainability (SHAP)

SHAP LinearExplainer applied to the winning Logistic Regression model. 500-sample subsample of test set for stability.

### Global Feature Importance
![Global Bar](outputs/shap_plots/01_global_bar.png)

`ca_0.0` (zero major vessels colored by fluoroscopy) is the strongest predictor by a wide margin — patients with no blocked vessels are strongly predicted disease-free.

### Feature Effect Direction (Beeswarm)
![Beeswarm](outputs/shap_plots/02_beeswarm.png)

`thalach` (max heart rate) shows a clear protective gradient — higher heart rate during exercise (red dots, right side) pushes the prediction toward no disease. `cp_4.0` (asymptomatic chest pain) pushes strongly toward disease despite the name — a well-documented clinical paradox in this dataset.

### False Negative Explained (Force Plot)
![Force Plot](outputs/shap_plots/03_force_false_negative.png)

Patient idx=37: the model predicted no disease, but the patient had disease. `ca_0.0=1` (no blocked vessels), `thal_3.0=1` (normal thalassemia), and negative cholesterol contribution overwhelmed the risk signals from `oldpeak=1.79` and `slope_2.0=1`.

---

## Calibration

![Calibration](outputs/calibration_analysis.png)

Logistic Regression is the best-calibrated model (ECE=0.083) — its predicted probabilities are closest to true event frequencies. Both ensemble models show ECE > 0.10, a known effect of tree ensembles overconfidently clustering probabilities near 0 and 1 on small datasets. On 303 rows, LR's theoretical calibration properties hold better than data-driven ensemble calibration.

---

## Reproduce

```bash
# Install dependencies
pip install scikit-learn mlflow optuna shap ucimlrepo pandas numpy matplotlib

# Run notebook (all cells top to bottom)
jupyter notebook P1_Heart_Disease_Clean.ipynb

# View MLflow experiment tracking
mlflow ui   # → http://127.0.0.1:5000
```

**Runtime:** ~8–12 minutes total (Optuna 50 trials × 2 models dominates).

---

## Stack

`scikit-learn 1.x` · `MLflow` · `Optuna` · `SHAP` · `pandas` · `numpy` · `matplotlib` · `ucimlrepo`

---

## References

- Detrano, R. et al. (1989). *International application of a new probability algorithm for the diagnosis of coronary artery disease.* American Journal of Cardiology.
- UCI ML Repository: https://archive.ics.uci.edu/dataset/45/heart+disease
