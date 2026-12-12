<div align="center">

# 📉 Client Churn Prediction: When the Right Answer Is "Don't Ship It"

**Five models, a tuning sweep and a held-out test set. No model beat guessing, and this repo shows how I proved it wasn't my mistake.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)

<img src="assets/roc-pr-test-set.png" alt="ROC and precision-recall curves for tuned models: all sit on the random-guess line" width="850">

*Every tuned model's ROC curve sits on the diagonal (AUC ≈ 0.50) on the held-out test set.*

</div>

---

## The problem

A subscription business wants to flag clients who are likely to churn so the retention team can reach out first. The dataset has **10,000 clients and 17 features**: usage, logins, support tickets, plan, pricing, contract type, engagement, and so on. **20.4% of clients churned.**

## The catch

With 80% of clients staying, a model that **predicts "no churn" for everyone scores 79% accuracy** while catching zero churners. Accuracy alone would hide a useless model, so every model here is judged on recall, F1 and ROC-AUC against that baseline.

## Approach

```mermaid
flowchart LR
    A["10,000 clients<br/>17 features"] --> B["Data quality<br/>0 missing · 0 duplicates"]
    B --> C["Stats first<br/>t-tests (12 numeric)<br/>χ² tests (5 categorical)"]
    C --> D["80/20 split BEFORE<br/>any scaling / encoding"]
    D --> E["5 model families<br/>LogReg · KNN · Naive Bayes<br/>SVM · Decision Tree"]
    E --> F["GridSearchCV tuning<br/>KNN · Tree · LogReg"]
    F --> G["Held-out test<br/>vs majority baseline"]
    G --> H["❌ Don't deploy"]
```

## Results

**1. No single feature predicts churn.** All 12 t-tests and all 5 χ² tests come out at p > 0.05. The strongest correlation with churn is `base_price_usd` at **0.019**.

**2. No model beats the baseline (held-out test set):**

| Model (tuned) | Accuracy | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Majority-class baseline | 0.809 | 0.00 | 0.00 | — |
| Logistic Regression | 0.809 | 0.00 | 0.00 | 0.513 |
| KNN | 0.768 | 0.07 | 0.11 | 0.506 |
| Decision Tree | 0.659 | 0.24 | 0.21 | 0.499 |

Logistic Regression just copies the baseline by flagging nobody. KNN and the Decision Tree flag some clients, but they rank them **no better than random** (AUC ≈ 0.50).

**3. Tuning can't create signal.** The best cross-validated F1 was 0.23 (Decision Tree), and its test AUC stayed at chance.

<details>
<summary>📊 Feature distributions: churned vs retained</summary>

<img src="assets/feature-distributions.png" alt="Box plots of base price, usage hours and days since last login by churn" width="900">

Even the "best" features overlap almost completely between churned and retained clients.
</details>

## The recommendation

**Don't deploy any of these models.** This dataset has no learnable churn signal. Shipping a model anyway would mean the retention team chases clients picked essentially at random. The useful next step is collecting better signals, such as product events, support sentiment or billing failures, before modelling again.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook churn_prediction.ipynb
```

`data_file.csv` (10k rows) is included.

---

Part of my MMAI coursework at the Schulich School of Business. **Yousif Sarmad** · [LinkedIn](https://www.linkedin.com/in/yousif-sarmad-16794692) · [GitHub](https://github.com/YousifSarmad)
