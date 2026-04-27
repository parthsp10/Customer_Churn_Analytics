# Customer Churn Analytics
An end-to-end churn analytics and prediction system to identify at-risk customers and enable proactive retention actions.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange) ![Status](https://img.shields.io/badge/status-complete-brightgreen)

## Project Overview
Customer churn is one of the biggest challenges for subscription-based businesses. This project builds a machine learning pipeline to identify customers at risk of churn and take proactive retention actions. Designed to mirror a real-world applied data science workflow, it utilizes Python and SQL. The end result emphasizes actionable business insights and explainability, not just theoretical model accuracy.

## Results
| Metric | Logistic Regression | Random Forest |
|--------|--------------------:|-------------:|
| Accuracy | 0.807 | 0.776 |
| Precision | 0.658 | 0.566 |
| Recall | 0.567 | 0.676 |
| F1 Score | 0.609 | 0.616 |
| ROC-AUC | 0.842 | 0.840 |
| CV ROC-AUC | 0.848 | 0.840 |

Random Forest was selected as the final model due to higher recall — minimizing missed churners is the primary business objective.

## Project Structure
```text
Customer_Churn_Analytics/
├── data/               # Raw and processed datasets
├── db/                 # SQLite database
├── figures/            # Generated visualizations
├── models/             # Saved model files (.pkl)
├── notebooks/
│   ├── 01_data_ingestion.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_modeling.ipynb
├── requirements.txt
└── readme.md
```

## Setup & Reproduction
```bash
git clone https://github.com/parthsp10/Customer_Churn_Analytics.git
cd Customer_Churn_Analytics
conda create -n churn-analytics python=3.11
conda activate churn-analytics
pip install -r requirements.txt
jupyter notebook
```
Then run notebooks 01 through 04 in order.

## Key Visualizations
- Confusion Matrix
- ROC Curve Comparison
- Feature Importance (Top 15)
- Churn Probability Distribution
- SHAP Summary Plot

## Key Business Insights
- Customers on month-to-month contracts are at highest risk, indicating a need for incentives toward longer commitments.
- The highest churn risk exists within the first six months, making this the critical window for engagement programs.
- Higher monthly charges elevate churn probability, emphasizing the necessity of targeted loyalty discounts for high-value users.
- Lack of bundled features (especially tech support and security) correlates with higher churn, surfacing cross-selling opportunities.

## Skills Demonstrated
Python (pandas, numpy, scikit-learn, matplotlib, seaborn, SHAP), SQL & SQLite, Exploratory Data Analysis, Feature Engineering, Classification Modeling, Model Evaluation & Cross-Validation, Explainable AI (SHAP), Business Insight Communication
