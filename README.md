# Client Churn Prediction

An end-to-end classification project asking whether client churn can be predicted from account and usage data — and, importantly, honestly reporting the answer even when it's "no."

## Business problem

A subscription business wants to flag clients likely to churn so retention efforts can be targeted proactively.

## Approach

1. **Data quality checks** — 10,000 rows, 18 columns, no missing values, no duplicates. Target class balance: ~20% churned / 80% retained.
2. **Feature-level significance testing** — independent two-sample t-tests on numeric features and chi-squared tests on categorical features against churn, before touching any model.
3. **Preprocessing** — 80/20 train/test split done *before* fitting any transformer, one-hot encoding and standard scaling fit only on train.
4. **Model comparison** — Logistic Regression, KNN, Naive Bayes, Decision Tree, and SVM evaluated against a majority-class baseline.
5. **Hyperparameter tuning** — grid search over KNN, Decision Tree, and Logistic Regression.
6. **Final evaluation** — ROC and precision-recall curves on a held-out test set.

## Key finding

**None of the five models beat the majority-class baseline in any meaningful way.** Every individual feature failed the significance tests (all p-values > 0.05), and the tuned models topped out with ROC-AUC at chance level (~0.50). The honest recommendation is **not to deploy any of these models** — the dataset as given does not contain a learnable churn signal, and manufacturing a "positive" result here would mean shipping a model that's effectively guessing.

This project is as much a demonstration of recognizing a negative result and explaining *why* (with the diagnostic steps that rule out a data or methodology error) as it is a modeling exercise.

## Stack

Python, pandas, NumPy, SciPy (stats), scikit-learn, Matplotlib, Seaborn

## Data

`data_file.csv` is included in this repo (10k rows, client account/usage features + churn label).

## Run it

```bash
pip install -r requirements.txt
jupyter notebook churn_prediction.ipynb
```
# Client-Churn-Prediction-
