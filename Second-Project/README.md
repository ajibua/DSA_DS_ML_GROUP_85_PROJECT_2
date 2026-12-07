# Liquidity Stress Prediction for Mobile Money Customers

**DSA DS/ML Capstone | Group 85 | Project II: Financial**
Author: Ajibua David Oluwadamilare

Predict whether a mobile money customer will experience **liquidity stress in the next 30 days** (liquidity_stress_next_30d : 1 = stress, 0 = no stress), so the provider can reach out before the customer runs short of funds.

## Highlights

- **Final model:** tuned LightGBM with engineered features, **PR-AUC 0.703**, ROC-AUC 0.909, F1 0.639 in 5-fold customer-grouped cross-validation (no-skill PR-AUC is 0.150, the stress rate).
- **Engineered features matter most:** trend, net cash flow and balance-dynamics features lift PR-AUC by about **+0.06** over raw features alone.
- **Main risk signals (SHAP):** a falling balance, weakening net inflows, low 90-day activity, rising withdrawals and paybills, and unstable balances.
- **Test predictions:** all 30,000 test rows scored; 16.3% flagged as stressed, close to the 15.0% stress rate in training.

## Data

| Item | Description |
|---|---|
| Training data | 40,000 rows, 184 columns (Train_2.csv) |
| Test data | 30,000 rows (Test (1).csv) |
| Data dictionary | data_dictionary (1).csv |
| Target | liquidity_stress_next_30d, 15% positive (6,000 of 40,000) |

The columns cover customer profile (ARPU, age, gender, region, smartphone, segment, earning pattern), a 90-day activity rate, six monthly average balances, and 168 behaviour columns (volume, value, highest amount and counterparties per transaction type for each of the last six months, M1 = latest, M6 = oldest).

**Data structure:** the 40,000 rows come from 10,000 distinct customer profiles with exactly 4 rows each, and the label changes between rows for 4,729 customers. Splits are therefore made by customer to prevent leakage.

The data files are not redistributed here. Place them in the same folder as the notebook.

## Approach

1. **Exploratory analysis:** data quality, target imbalance, distributions, features vs target, M1 to M6 behaviour trends, multicollinearity.
2. **Customer grouping check:** detected repeated customers and used StratifiedGroupKFold so no customer appears in both train and validation.
3. **Feature engineering:** per-metric 6-month sum, standard deviation and recent-vs-old trend (M1-M3 vs M4-M6); inflow drop (M3 vs M4); net cash flow; balance mean, std, minimum and trend; one-hot categoricals. All transformations are stateless, so the same function is applied to train and test.
4. **Modelling:** logistic regression baseline (signed log transform plus scaling) against LightGBM with class weighting. Models are compared on **PR-AUC** (main metric, because the classes are imbalanced), with ROC-AUC and F1 alongside.
5. **Tuning:** randomised search on PR-AUC using the same grouped folds.
6. **Threshold selection:** the F1-optimal cutoff from out-of-fold predictions (0.697).
7. **Interpretation:** SHAP summary plot.
8. **Test predictions:** same feature function, column alignment to the training matrix, final threshold.

## Results (5-fold grouped CV, mean)

| Model | PR-AUC | ROC-AUC | F1 |
|---|---|---|---|
| No-skill baseline | 0.150 | 0.500 | n/a |
| Logistic regression | 0.549 | 0.852 | 0.539 |
| LightGBM, raw features only | 0.641 | 0.881 | 0.595 |
| LightGBM, engineered features | 0.700 | 0.908 | 0.636 |
| **LightGBM, tuned (final)** | **0.703** | **0.909** | **0.639** |

At the chosen threshold (0.697), out-of-fold precision is 0.63 and recall is 0.64: 3,854 of the 6,000 stressed rows are caught, with 2,296 false alarms.

## Repository contents

```
.
├── DSA_DS_ML_Capstone_group_85_submission.ipynb   # full analysis and modelling notebook
├── requirements.txt
├── submission.csv                                  # test predictions: ID and label
├── test_predictions_with_probabilities.csv         # ID, stress probability, label
└── README.md
```

## How to run

```bash
git clone https://github.com/ajibua/DSA_DS_ML_GROUP_85_PROJECT_2.git
cd DSA_DS_ML_GROUP_85_PROJECT_2
pip install -r requirements.txt
jupyter notebook DSA_DS_ML_Capstone_group_85_PROJECT_2.ipynb
```

Put the training file, test file and data dictionary in the same folder and check the file names set in the notebook (TRAIN_PATH, DICT_PATH, TEST_PATH), then run all cells from top to bottom. The tuning cell takes a few minutes. The notebook writes submission.csv and test_predictions_with_probabilities.csv.

## Recommendations

1. Monitor 3-month balance and inflow trends as an early-warning indicator of liquidity stress.
2. Flag customers above the 0.697 threshold for proactive outreach.
3. Lower the threshold if missing a stressed customer costs more than a false alert, and raise it if outreach capacity is limited.
4. Track activity rate and withdrawal trends as secondary indicators.

## Limitations

- The threshold was chosen on the same out-of-fold predictions it is evaluated on, so the reported F1 is slightly optimistic.
- Results come from one dataset and have not been checked on external data.
- Possible improvements: balance relative to monthly outflow, and blending LightGBM with CatBoost or XGBoost.