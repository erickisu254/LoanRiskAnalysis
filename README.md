# Financial Risk For Loan Approval

## Overview
This repository contains a machine learning pipeline designed to automate and optimize the loan approval process for traditional partner banks. By evaluating historical applicant data, the model predicts the likelihood of loan approval while strictly minimizing the severe financial penalties associated with false approvals (defaults).

## Business Context
The current manual review process is slow and prone to inconsistency. Furthermore, the financial implications of approval errors are highly asymmetric:
* **False Positive (Approving a bad loan):** Costs the bank $50,000.
* **False Negative (Denying a good loan):** Costs the bank $8,000.

Because a bad loan is over six times more expensive than a missed opportunity, standard accuracy is not a viable metric. This project optimizes a custom business-cost function to find a decision threshold that minimizes total expected dollar loss.

## Methodology
1.  **Exploratory Data Analysis:** Investigated 20,000 historical records, removed variables causing target leakage (e.g., `RiskScore`, `InterestRate`), and verified the target class imbalance (~24% approval rate).
2.  **Data Preprocessing:** Utilized a `ColumnTransformer` to handle missing values and scale data. Numeric features were median-imputed and scaled, ordinal features were ranked, and nominal features were one-hot encoded.
3.  **Modeling:** Evaluated baseline models using 5-fold Stratified Cross-Validation. `LogisticRegression` was selected as the final model due to its strong ROC-AUC performance and high interpretability, which is required for regulatory compliance.
4.  **Threshold Optimization:** Swept through probability thresholds to find the exact cutoff that minimized the $50k/$8k asymmetric penalty, resulting in a highly conservative, cost-saving model.

## Tech Stack
* **Language:** Python 3
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (Pipelines, Logistic Regression, GridSearchCV)
* **Visualization:** Matplotlib, Seaborn

