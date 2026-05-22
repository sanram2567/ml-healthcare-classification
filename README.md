# ML Healthcare Classification Suite

End-to-end classical ML classification pipelines on clinical datasets — built as Layer 1 of an ML/AI portfolio progression from classical methods through deep learning.

Each project demonstrates a complete production-oriented workflow: sklearn Pipeline design, experiment tracking, hyperparameter tuning, SHAP explainability, and calibration analysis.

---

## Projects

| # | Folder | Dataset | Size | Best Model | ROC-AUC |
|---|---|---|---|---|---|
| P1 | [`p1_heart_disease`](./p1_heart_disease) | UCI Heart Disease | 303 rows | Logistic Regression | 0.9665 |
| P1_1 | [`p1_diabetes`](./p1_diabetes) | Diabetes 130-US Hospitals | ~100k rows | LightGBM (tuned) | 0.6784 |

> P1_1 is a deliberate diversion from P1 — same methodology, larger dataset — to demonstrate that model selection is data-size-dependent. LR won P1; boosting won P1_1.

---

## P1 — UCI Heart Disease

**Goal:** Predict presence of heart disease (binary) from clinical measurements.  
**Key result:** Logistic Regression (ROC-AUC 0.9665) outperformed tuned Random Forest (0.9502) and Gradient Boosting (0.9578) — on 303 rows with near-linear feature separability, L2-regularized LR is the correct model choice.

**SHAP top features:** `ca` (major vessels colored), `cp` (chest pain type), `thal` (thalassemia), `thalach` (max heart rate) — all consistent with cardiology literature.

→ [Full results and methodology](./p1_heart_disease/README.md)

---

## P1_1 — Diabetes 130-US Hospitals

**Goal:** Predict 30-day hospital readmission from 10 years of EHR data across 130 US hospitals.  
**Key result:** All three boosters (LightGBM 0.6784, XGBoost 0.6777, HistGB 0.6776) clearly outperformed Logistic Regression (0.6713). ROC-AUC ~0.68 aligns with published benchmarks (Strack et al., 2014) — the ceiling is clinical (social determinants absent from EHR), not algorithmic.

**SHAP top features:** `number_inpatient` (prior hospitalizations — dominant by 2×), `discharge_disposition_id` (discharge destination), `number_diagnoses` (comorbidity burden).

**Calibration finding:** LightGBM tuned (ECE=0.006) and HistGB tuned (ECE=0.005) are production-ready for probability-based risk scoring. XGBoost (ECE≈0.34) requires post-hoc calibration due to `scale_pos_weight` inflating predicted probabilities.

→ [Full results and methodology](./p1_diabetes/README.md)

---

## Stack

| Category | Libraries |
|---|---|
| ML | `scikit-learn` · `XGBoost` · `LightGBM` |
| Experiment Tracking | `MLflow` |
| Hyperparameter Tuning | `Optuna` (TPE sampler) |
| Explainability | `SHAP` (LinearExplainer · TreeExplainer) |
| Data | `pandas` · `numpy` · `ucimlrepo` |
| Visualization | `matplotlib` |

---

## Reproduce

```bash
# Clone
git clone https://github.com/sanram2567/ml-healthcare-classification.git
cd ml-healthcare-classification

# Install dependencies
pip install -r requirements.txt

# Run a project (all cells top to bottom)
jupyter notebook p1_heart_disease/P1_Heart_Disease_Clean.ipynb
jupyter notebook p1_diabetes/P1_1_Diabetes_Clean.ipynb

# View experiment tracking
mlflow ui   # → http://127.0.0.1:5000
```

---

## Repository Structure

```
ml-healthcare-classification/
├── p1_heart_disease/
│   ├── P1_Heart_Disease_Clean.ipynb   ← production notebook
│   ├── README.md
│   └── outputs/
│       ├── shap_plots/
│       │   ├── 01_global_bar.png
│       │   ├── 02_beeswarm.png
│       │   └── 03_force_false_negative.png
│       └── calibration_analysis.png
├── p1_diabetes/
│   ├── P1_1_Diabetes_Clean.ipynb      ← production notebook
│   ├── README.md
│   └── outputs/
│       ├── shap_plots/
│       │   ├── 01_global_bar.png
│       │   ├── 02_beeswarm.png
│       │   └── 03_force_false_negative.png
│       └── calibration_analysis.png
├── requirements.txt
├── .gitignore
└── README.md
```

---

## References

- Detrano, R. et al. (1989). *International application of a new probability algorithm for the diagnosis of coronary artery disease.* American Journal of Cardiology.
- Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records.* BioMed Research International.
- UCI ML Repository: https://archive.ics.uci.edu
