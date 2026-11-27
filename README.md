# Baseline Predictive Pipeline -- ETAI

## Gonçalo Mealha
## Student number: 20260565

This is the **starting point** for your semester project: a small but *complete* predictive pipeline -- every piece a real project needs (entry point, config, data loading, preprocessing, model, evaluation), just kept as simple as possible for now.

The task: predict two-year recidivism using ProPublica's COMPAS
dataset -- the data behind a real 2016 investigation into a risk-
assessment algorithm actually used by US courts to help inform bail and sentencing decisions. See `data/README.md` for the full problem description and a complete data dictionary before you start.

It has some **deliberately weak spots**. Part of your work this
semester is finding them and making them better -- see the pipeline progress table below, which tracks what changes and why as the weeks
go on.

## Project structure

```
.
├── main.py                # entry point: run the whole pipeline
├── config.yaml             # all tunable settings live here
├── requirements.txt
├── src/
│   ├── data.py             # loading
│   ├── preprocessing.py    # cleaning + train/test split
│   ├── model.py             # model construction
│   ├── evaluate.py         # accuracy metrics + fairness check
│   └── results.py          # saves each run's report to disk
├── results/                # created automatically -- one file per run (not tracked in git)
└── data/
    ├── compas_two_year_recidivism.csv
    └── README.md            # problem description + full data dictionary
```


# My progress & results

**Gonçalo Mealha**  
**Student number:** 20260565

---

## Overview
This project focuses on predicting two-year recidivism using ProPublica's COMPAS dataset, which originates from an algorithm utilized across US courts to guide bail and sentencing decisions. The primary goal is to establish an end-to-end, leak-safe machine learning pipeline while systematically auditing predictive performance against ethical fairness (specifically examining disparity in false-positive rates across racial groups).

---

## Pipeline Progress

| Week | Practical Class Focus | Added / Changed in the Pipeline | Results & Impact |
|---|---|---|---|
| **2** | Introduction & baseline pipeline | Initial setup: naive single train/test split, simple `dropna()`, dummy encoding, baseline Decision Tree and Logistic Regression models. | **DT (`max_depth=5`):** Train: 0.680, Test: 0.668<br/>**LR (`max_iter=1000`):** Train: 0.679, Test: 0.680 |
| **3** | EDA & Diagnosis-Preprocessing | Added `diagnostics.py` (statistical missingness mechanism checks via $\chi^2$ and Cramér's V, domain validity rules, duplicate detection) and `preprocessing.py` (leak-safe category standardization, MNAR indicators, empirical encoder/scaler pairing via `ColumnTransformer`, redundant feature elimination). | **DT (`max_depth=5`):** Train: 0.684, Test: 0.665<br/>**LR (`max_iter=1000`):** Train: 0.676, Test: 0.657 |
| **4** | Model comparison & cross-validation | Added a Dummy majority-class baseline and evaluated Dummy, Logistic Regression, Decision Tree, and Random Forest using 5-fold stratified cross-validation. Monitored train-val gaps. | **Dummy:** CV accuracy = 0.549 ± 0.000<br/>**LR:** CV accuracy = 0.673 ± 0.013<br/>**DT:** CV accuracy = 0.675 ± 0.013<br/>**RF:** CV accuracy = 0.641 ± 0.017 |
| **5** | Hyperparameter tuning & model selection | Implemented Bayesian hyperparameter optimization (Optuna) across tree-based models on the development set using 5-fold stratified CV, followed by out-of-fold diagnostic classification reports and fairness audits. | **Tuned DT (trial 14):** CV accuracy = 0.680<br/>**Tuned RF (trial 20):** CV accuracy = **0.684** |
| **6** | Ensemble methods | Extended pipeline to advanced ensemble architectures (AdaBoost with decision stumps and Oblique Random Forest with multivariate linear projections), evaluating baseline vs. tuned variants using 5-fold stratified CV. | **AdaBoost (untuned / tuned):** CV accuracy = 0.676 ± 0.011 / 0.676 ± 0.012<br/>**Oblique RF (untuned / tuned):** CV accuracy = 0.649 ± 0.008 / 0.646 ± 0.010 |
| **7** | Boosting algorithms, probabilistic baseline & model scoreboard | Integrated `GradientBoostingClassifier`, `HistGradientBoostingClassifier`, and `GaussianNB` into the nested cross-validation and Optuna tuning pipelines. Transitioned primary selection metric to `roc_auc`, expanded multi-metric evaluation, and implemented automated tracking via `scoreboard` and `runs.csv`. | **Gradient Boosting (untuned / tuned):** `roc_auc` = 0.727 / **0.726 ± 0.014**<br/>**Hist Gradient Boosting (untuned / tuned):** `roc_auc` = 0.716 / **0.727 ± 0.015**<br/>**Naive Bayes (untuned):** `roc_auc` = **0.684 ± 0.011** |
| **8** | Feature selection & XGBoost | Integrated `XGBClassifier` and `VoteSelector` (Random Forest, Gradient Boosting, and L1 Logistic Regression) fitted strictly inside cross-validation folds. Added memory caching (`tempfile`) and jointly tuned `select__min_votes` with the model via nested CV. | **XGBoost (without selection):** `roc_auc` = **0.727 ± 0.015**<br/>**XGBoost (with selection):** `roc_auc` = **0.725 ± 0.012** (Features kept: 2 of 10) |
| **9** | Adapting pipeline to Adult Income (Option A) | Refactored data ingestion, placeholder-to-NaN mapping (`?`), and evaluation scripts to support census data while maintaining target-agnostic inference for `adult_new.csv`. | **XGBoost (tuned):** `roc_auc` = **0.909 ± 0.015**<br/>**HistGradientBoosting (tuned):** `roc_auc` = **0.910 ± 0.017** |
| **10** | Missing Values, Advanced Imputation & New Data Prediction | Integrated `KNNImputer`, `IterativeImputer` (MICE), and `RandomForestRegressor` into `src/preprocessing.py`. Implemented numeric scaling before imputation to support distance-based methods and empirically evaluated the different strategies. Additionally, implemented a prediction workflow for new observations: the final fitted pipeline is saved with `joblib` and loaded by a `predict.py` script to generate predictions for 20 new observations. | **Median:** `roc_auc` = 0.707 ± 0.014<br/>**KNN:** `roc_auc` = 0.704 ± 0.019<br/>**Iterative (MICE):** `roc_auc` = **0.708 ± 0.012**<br/>**Random Forest:** `roc_auc` = 0.704 ± 0.010<br/>**New Data Prediction:** Successfully generated predictions for 20 new observations using the saved pipeline. |
| **11** | Outliers & Anomaly Detection | Implemented the leak-safe `AnomalyScore` transformer in `src/preprocessing.py`, supporting both `Isolation Forest` and `Local Outlier Factor`. Integrated the anomaly detection step into `build_pipeline()`, immediately after preprocessing, added the corresponding configuration options, and included the selected anomaly detection methods in the runs.csv log. Also verified that `predict.py` works correctly with `compas_new_people.csv`. | **None (baseline):** `roc_auc` = **0.704 ± 0.013**<br/>**Isolation Forest:** `roc_auc` = 0.691 ± 0.016<br/>**LOF (`k=20`):** `roc_auc` = 0.686 ± 0.013<br/>**Top 5% Reoffense Rate:** 56.2% (IF) and 54.0% (LOF) vs. 45.1% overall. |

---

## Outliers & Anomaly Detection Analysis (Week 11)
### Hypothesis (Before Running)

- **Initial Guess:** Individuals with unusual profiles, such as extreme combinations of juvenile records and adult prior offenses or characteristics rarely found among other defendants, were expected to have higher recidivism rates. However, I did not expect adding a single `anomaly_score` feature to XGBoost to significantly improve predictive performance. Since XGBoost is a tree-based model, it can already identify unusual combinations of features through its decision splits.

### Recidivism Rate Among the Top 5% Most Anomalous Rows

The analysis was performed on the preprocessed development set (`n = 5,771`), where the overall recidivism rate was **45.1%**.

| Detector | Top 5% Threshold | Top 5% Rows | Reoffend Rate (Top 5%) | Reoffend Rate (Rest 95%) | Difference vs. Rest |
|---|---:|---:|---:|---:|---:|
| **Isolation Forest** (`random_state=42`) | `0.5612` | 289 (`159/289`) | **55.0%** (`0.550`) | 44.5% (`0.445`, `2442/5482`) | **+10.5 pp** |
| **LOF** (`n_neighbors=20`) | `1.7498` | 291 (`158/291`) | **54.3%** (`0.543`) | 44.6% (`0.446`, `2443/5480`) | **+9.7 pp** |

Both methods identified groups with higher recidivism rates than the rest of the population. In particular, the top 5% most anomalous individuals had recidivism rates between 9.7 and 10.5 percentage points higher than the remaining defendants.

### Pipeline Experiment (`none` vs. `isolation_forest` vs. `lof`)

To determine whether anomaly detection could also improve predictive performance, I compared three pipeline configurations.

All experiments used 5-fold stratified cross-validation with XGBoost, `TargetEncoder`, `RobustScaler`, and `feature_selection=True`. I also checked that `predict.py` continued to generate predictions for all **20 observations** in `data/compas_new_people.csv`.

| Anomaly Method | Mean `roc_auc` | Std (`roc_auc`) | Diff vs. `none` |
|---|---:|---:|---:|
| **`none`**  | **0.7037** | 0.0132 | — |
| **`isolation_forest`**  | **0.6912** | 0.0158 | -0.0126 (-1.26 pp) |
| **`lof`** |  **0.6859** | 0.0127 | -0.0178 (-1.78 pp) |

The results show that neither anomaly detection method improved the model's performance. In fact, both configurations achieved lower ROC-AUC scores than the baseline without anomaly detection.

### Post-Experiment Reflection

- **Was the initial hypothesis correct?** Partially. The analysis confirmed that the most anomalous individuals had higher recidivism rates, with differences ranging from 9.7 to 10.5 percentage points compared with the rest of the population. However, including the anomaly scores in the predictive pipeline did not improve performance. ROC-AUC decreased by 0.0126 with Isolation Forest and 0.0178 with LOF.

- **Why did anomaly detection not improve the model?** One possible explanation is that XGBoost can already capture unusual combinations of features through its tree-based splits, making an additional anomaly score less useful. Furthermore, although the most anomalous group showed a higher recidivism rate, it represented only around 5% of the development set (approximately 290 observations). The additional score may therefore have introduced information that was not sufficiently useful for distinguishing the remaining individuals.

- **Final Decision:** Based on these results, anomaly detection will not be included as a default feature in the predictive pipeline. The configuration **`anomaly.method: "none"`** remains the recommended choice, as it achieved the highest ROC-AUC among the three tested alternatives.

---


## Missing Values & Imputation Analysis (Week 10)

### Comparison of Numeric Imputers
Tested five numeric imputation strategies within the 5-fold stratified cross-validation pipeline (`xgboost` with feature selection enabled):

1. **`median` / `mean` (`SimpleImputer`):** Stable baselines, but ignore relationships between columns (`roc_auc` ≈ 0.705–0.707).
2. **`knn` (`KNNImputer`):** Captures local similarities but scales distance measures across features; sensitive to scaling and computationally heavier (`roc_auc` = 0.704).
3. **`iterative` (`IterativeImputer` / MICE):** Models each feature with missing values as a function of other features in an iterative loop. Achieved the highest performance (`roc_auc` = **0.708 ± 0.012**).
4. **`random_forest` (`missForest`):** Uses random forests inside the iterative loop; robust non-linear modeling of gaps, highly stable (`std = 0.010`), but computationally expensive (`roc_auc` = 0.704).

**Decision:** We keep **`iterative` (MICE)** as the default numeric imputer because it strikes the optimal balance between high predictive accuracy, robustness, and stability.


### Predicting New Data

Implemented a prediction workflow to apply the trained pipeline to new observations without retraining the model.

**Implementation:**
- Modified `main.py` to save the final fitted pipeline after the final refit using `joblib`, with the model path configured in `config.yaml` (`models/model.joblib`).
- Created `predict.py` to load the saved pipeline, preprocess new observations using the same transformations applied during training, and generate predictions.
- Added command-line arguments to specify the input CSV and the output file.

**Execution:**

First, train the model and save the final fitted pipeline. Then, generate predictions for new observations: 
```bash
python predict.py data/compas_new_people.csv predictions.csv
```

---
## Beyond COMPAS (Adult Income - Option A)

### How to Run The New Config
To execute the pipeline using the Adult Income dataset configuration, run the following command in your terminal:
```bash
python main.py config_adult.yaml
```

### What Broke, Why, and How Fixed It

| **Issue / Error** | **Why It Happened** | **How It Was Fixed** |
|---|---|---|
| **`KeyError: 'score_text'`** | The evaluation script hardcoded COMPAS metrics not present in census data. | Added conditional column checks (`if "score_text" in df.columns:`) to make fairness audits dataset-agnostic. |
| **Text Placeholders (`?`)** | Categorical encoders treated `?` as a valid category rather than missing data. | Implemented an explicit `placeholder_to_nan` mapping in `clean_dataset()` to convert text tokens into real `NaN`s. |
| **Dataset Integration & Pathing** | Moving to the new data required distinct train/inference paths and specific cleaning rules not covered by the default config. | Created and structured a dedicated `config_adult.yaml` to govern feature selection, target definitions (`income_over_50k`), and data paths (`adult_new.csv`) cleanly. |

---
### Results Table & Features Kept

Selection metric: **`roc_auc`** (5-Fold CV with Optuna tuning).

| Model | Tuned (Nested CV) | Feature Selection | Encoder | Scaler | Untuned (`roc_auc`) | Tuned (`roc_auc`) | Accuracy | F1 (Class 1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | Yes | True (`min_votes=2`) | Target | Robust | 0.904 | **0.910 ± 0.017** | 0.860 ± 0.014 | 0.673 ± 0.039 |
| **XGBoost** | Yes | True (`min_votes=2`) | Target | Robust | 0.903 | **0.909 ± 0.015** | 0.859 ± 0.007 | 0.671 ± 0.024 |


* **Features Kept (8 of 38):** 
  `['numeric__age', 'numeric__education_num', 'numeric__capital_gain', 'numeric__capital_loss', 'numeric__hours_per_week', 'categorical__marital_status', 'categorical__occupation', 'categorical__relationship']`. None of the `v` columns were retained.

---

### Analysis & Reflection

Identifying and converting hidden text placeholders (`?`) disguised as valid categories in employment and demographic columns was the hardest validation hurdle. Reaching the performance targets was successfully achieved by combining robust Bayesian hyperparameter tuning (Optuna) with target encoding and feature selection (`VoteSelector`), effectively controlling overfitting and capturing non-linear census patterns. Both tuned XGBoost and HistGradientBoosting comfortably surpassed the performance thresholds (ROC-AUC $\ge$ 0.90, Accuracy $\ge$ 0.855, F1 $\ge$ 0.66).

## Preprocessing Decisions

- **`age`:** Filtered through domain validity rules ($18 \le \text{age} \le 100$). Impossible boundary values are converted to `NaN` and imputed using the median.
- **`decile_score` & `score_text`:** Excluded from the model feature set via `drop_columns` to avoid target leakage, as they represent COMPAS's proprietary predictions rather than raw individual characteristics.
- **`priors_count`:** Diagnosed as Missing Not At Random (MNAR) via $\chi^2$ test and Cramér's V association against demographic predictors. An explicit `priors_count_was_missing` binary indicator was constructed prior to median imputation so the informative absence pattern is preserved for downstream models.
- **`prior_offenses`, `age_in_months`, `juvenile_total`:** Dropped permanently due to severe multicollinearity confirmed through high Variance Inflation Factor (VIF) scores and direct linear dependency on `priors_count` and `age`.
- **`sex` & `c_charge_degree`:** Standardized via canonical category mapping to resolve capitalization and whitespace inconsistencies; missing values imputed with the mode (`most_frequent`) along with an MNAR flag for charge degree.
- **`race`:** Dropped from model training inputs to prevent explicit proxy bias, but tracked alongside `y_test` strictly for the disparate impact and fairness audit.
- **Transformations:** Encoder and scaler selections configured through the `ColumnTransformer` (`TargetEncoder` + `RobustScaler`), fitted strictly on `X_train` to prevent test-fold leakage.

---

## Best Model & Results

### Scoreboard

Selection metric: **`roc_auc`** (5-Fold Stratified Cross-Validation, nested tuning with Optuna where applicable). Values extracted directly from `results/runs.csv`:

| Model | Tuned (Nested CV) | Feature Selection | Encoder | Scaler | Floor | Untuned (`roc_auc`) | Tuned (`roc_auc`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | Yes | False | Target | Robust | 0.500 | 0.701 | **0.727 ± 0.015** |
| **HistGradientBoosting** | Yes | False | Target | Robust | 0.500 | 0.716 | 0.727 ± 0.015 |
| **AdaBoost** | Yes | False | Target | Robust | 0.500 | 0.723 | 0.727 ± 0.014 |
| **Oblique Random Forest** | Yes | False | Target | Robust | 0.500 | 0.685 | 0.727 ± 0.015 |
| **Gradient Boosting** | Yes | False | Target | Robust | 0.500 | 0.727 | 0.726 ± 0.014 |
| **XGBoost** | Yes | **True (min_votes=1)** | Target | Robust | 0.500 | 0.706 | **0.725 ± 0.012** |
| **Random Forest** | Yes | False | Target | Robust | 0.500 | 0.684 | 0.725 ± 0.015 |
| **Logistic Regression** | No | False | Target | Robust | 0.500 | 0.719 | 0.719 ± 0.014 |
| **Decision Tree** | Yes | False | Target | Robust | 0.500 | 0.600 | 0.712 ± 0.007 |
| **Naive Bayes** | No | False | Target | Robust | 0.500 | 0.684 | 0.684 ± 0.011 |
| **Dummy** | No | False | Target | Robust | 0.500 | 0.500 | 0.500 ± 0.000 |

---

### Selection Metric

I chose **`roc_auc`** as the primary selection metric because it assesses the models' discriminative capacity across all possible decision thresholds, making it invariant to class imbalance and arbitrary probability cutoffs. In a recidivism setting, ranking relative probability accurately is critical prior to setting operating thresholds. Furthermore, it directly measures separability against the random-guess baseline floor of 0.500.

---

### Analysis & Feature Selection (Week 8 Task)

- **Feature Selection & Pruning Impact:** 
  The final model fitted on the development set with `VoteSelector` retained only **2 of the 10 available features**: `numeric__age` and `numeric__priors_count`. When comparing the tuned XGBoost with feature selection (`roc_auc = 0.725 ± 0.012`) against the full-feature tuned XGBoost (`roc_auc = 0.727 ± 0.015`), the performance gap is negligible ($\text{mean diff} = -0.0020$). Retaining feature selection is strongly recommended: it eliminates 8 noisy or redundant predictors, reduces model complexity, prevents spurious split overfitting, and yields a highly interpretable model centered on the two strongest behavioral and demographic risk drivers without any meaningful drop in discrimination.

- **Fairness Audit:** 
  Evaluated across out-of-fold predictions on the development set, both tuned XGBoost models maintain a substantial reduction in racial disparity compared to COMPAS's proprietary score. For the model with feature selection, the false positive rate (FPR) for African-American defendants is **0.30** (versus COMPAS's **0.45**) and **0.16** for Caucasian defendants (versus COMPAS's **0.23**). Without feature selection, the FPRs are **0.31** and **0.17**, respectively. While a systemic disparity of $\Delta \text{FPR} = 0.14$ remains across racial groups, both models show a marked improvement over COMPAS's original disparity gap ($\Delta \text{FPR} = 0.22$).

- **Ensemble & Tuning History:**
  - **Boosting vs. Trees:** Tree ensembles consistently outperform linear and naive baselines on this dataset. Hyperparameter optimization with Optuna was essential: it resolved baseline overfitting in tree-based algorithms and narrowed the train–validation gap (e.g., from $+0.087$ to $+0.009$ in XGBoost).
  - **Regularization Knobs:** XGBoost’s split-level regularization parameters (`gamma` $\approx 3.0$–$4.9$, `min_child_weight` $\approx 1.2$–$15.5$, and L1/L2 penalties) effectively pruned uninformative splits, allowing it to tie with the best historical gradient-boosted ensembles while remaining faster and more compact.

## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py
```

This loads `config.yaml`, loads and preprocesses the data, trains the model, and prints:
- **train accuracy and test accuracy, side by side.** Comparing the two is how you catch overfitting: if the model looks much better on the data it was trained on than on data it's never seen, it has memorised rather than learned something that generalises. 
- a classification report on the test set
- a false-positive-rate-by-race comparison between our model and
  COMPAS's own score

All of this is also saved to a timestamped file in `results/` (e.g.`results/run_20260916_143012.txt`), so it doesn't just scroll past in your terminal -- open it later, or change something in `config.yaml` (like the model type) and compare the new file to the last one.
`results/` is created automatically the first time you run the
pipeline, and isn't tracked in git (see `.gitignore`) since it's
generated output, not source.

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Dataset

See `data/README.md`.
