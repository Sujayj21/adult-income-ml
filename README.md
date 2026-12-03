# Adult Census Income — Machine Learning Project

Predicting whether an individual's annual income exceeds \$50K from U.S. Census
data (48,842 records, 14 features) using an end-to-end scikit-learn pipeline.

## Overview
- **Task:** binary classification (`>50K` vs `<=50K`)
- **Data:** Adult Census Income dataset (Becker & Kohavi, UCI / OpenML id 1590)
- **Models:** Logistic Regression, Random Forest, Gradient Boosting (HistGradientBoosting)
- **Pipeline:** median/most-frequent imputation → one-hot encoding (categoricals) +
  standardization (numerics) → model, all wrapped in a `ColumnTransformer` + `Pipeline`

## Results (held-out 20% test set)
| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.852 | 0.656 | 0.904 |
| Random Forest | 0.857 | 0.677 | 0.905 |
| **Gradient Boosting** | **0.876** | **0.716** | **0.929** |

## Run
```bash
pip install -r requirements.txt
python src/train.py
```
Figures are written to `figures/` and metrics to `results.json`.

## Author
Sujay Jayakumar — UNC Charlotte
