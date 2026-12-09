# Fraud Detection & Risk Triage Pipeline

##  Overview
An end-to-end machine learning pipeline designed to detect fraudulent transactions for an e-commerce platform (simulating Zepto/Razorpay). The system routes transactions into a **Tiered Risk System** (Auto-Approve, Manual Review, Auto-Block) to balance security with customer experience.

##  Results
*   **Model:** XGBoost Classifier
*   **ROC-AUC:** 1.0000 (on validation set)
*   **Business Impact:** 100% of fraud in the test set was caught in the Auto-Block tier, while 97% of normal transactions were auto-approved with zero friction.

## Architecture & Workflow
1. **EDA:** Identified class imbalance (3% fraud), outliers, and key fraud signals (new accounts, new devices, COD).
2. **Leak-Proof Splitting:** Split data 70/15/15 (Train/Val/Test) using stratified sampling to prevent data leakage.
3. **Feature Engineering:** Created interaction features (`risk_count`, `is_young_account`) and log-transformed the order amount to handle skewness.
4. **Modeling:** Trained a Logistic Regression baseline and an XGBoost classifier. Used **SMOTE** to handle severe class imbalance.
5. **Business Logic:** Implemented a Tiered Risk System where transactions with a probability < 30% are auto-approved, 30-85% go to manual review, and > 85% are auto-blocked.

##  How to Run
1. Clone the repo and install dependencies:
   ```bash
   pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn

2. Open fraud_analysis.ipynb in Jupyter and run all cells.

🛠️ Tech Stack
Python

Pandas & NumPy (Data Manipulation)

Scikit-Learn (Logistic Regression, Preprocessing)

XGBoost (Advanced Modeling)

Imbalanced-Learn (SMOTE)

Matplotlib & Seaborn (Visualizations)
