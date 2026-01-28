# Customer Churn Analytics & Prediction

## Project Overview
Customer churn is one of the biggest challenges for subscription-based businesses.  
This project builds an **end-to-end churn analytics and prediction system** that helps a company **identify customers at risk of churn and take proactive retention actions**.

The project is designed to mirror a **real-world applied data science workflow**, using **Python + SQL**, and emphasizes **business insights**, not just model accuracy.

## Dataset

The project uses the **Telco Customer Churn dataset**, a publicly available dataset
commonly used for churn analysis and customer behavior modeling.

- Source: IBM Sample Data (Kaggle)
- Records: ~7,000 customers
- Target variable: `Churn` (Yes / No)
- Data includes:
  - Customer demographics
  - Account information
  - Subscribed services
  - Billing and payment details

The dataset represents a realistic telecom subscription scenario and is well-suited
for demonstrating churn prediction and retention analysis.

## Business Objective
- Predict which customers are likely to churn
- Understand **why customers churn**
- Enable **proactive retention strategies** instead of reactive analysis
- Support business decisions with data-driven insights

## Key Questions Answered
- Who is most likely to churn?
- Which services and customer behaviors increase churn?
- Does customer tenure reduce churn risk?
- Which model performs best for churn prediction?
- How can the business act on these predictions?

## Tech Stack
**Programming & Analysis**
- Python (pandas, numpy, scikit-learn, matplotlib, seaborn)
- SQL (SQLite)

**Environment & Tools**
- VS Code
- Miniconda
- Jupyter Notebooks
- SQLite database

## Project Notebooks

### Notebook 1 – Data Ingestion
- Loaded a real-world customer churn dataset
- Stored data in a SQLite database
- Ensured reproducibility and clean schema design

### Notebook 2 – SQL-Based Exploratory Data Analysis
- Performed EDA using **SQL queries**
- Analyzed:
  - Churn rate by contract type
  - Churn vs tenure
  - Churn vs monthly charges
- Answered business questions directly using SQL

### Notebook 3 – Feature Engineering
- Cleaned and encoded categorical variables
- Created model-ready features
- Exported engineered dataset for modeling

### Notebook 4 – (1) Baseline Modeling
- Built a **Logistic Regression** model
- Used feature scaling and proper train/test split
- Evaluated with:
  - Accuracy
  - Precision
  - Recall
  - F1 Score
  - ROC-AUC

### (2) Advanced Modeling & Comparison
- Trained a **Random Forest** model
- Handled class imbalance using class weighting
- Compared models side-by-side
- Selected Random Forest based on **business-relevant metrics**

### (3) Business Insights & Action Plan
- Generated churn probability scores
- Segmented customers into:
  - Low Risk
  - Medium Risk
  - High Risk
- Identified key churn drivers using feature importance
- Created a **high-risk customer target list** for retention campaigns
- Translated model output into **clear business actions**

## Model Performance Summary
- Logistic Regression provided a strong, interpretable baseline
- Random Forest improved **Recall** and **ROC-AUC**
- Recall was prioritized to minimize missed churners
- Random Forest selected as final model due to better business alignment

## Key Business Insights
- Customers on month-to-month contracts churn more
- Short-tenure customers are at higher risk
- Higher monthly charges increase churn probability
- Lack of bundled services correlates with higher churn

## Business Actions Enabled
- Immediate retention offers for high-risk customers
- Proactive engagement for medium-risk customers
- Upsell and loyalty programs for low-risk customers
- Data-driven targeting to maximize retention ROI

## Final Outcome
This project demonstrates the ability to:
- Build an end-to-end data pipeline
- Use SQL and Python together effectively
- Apply machine learning in a business context
- Communicate insights clearly to non-technical stakeholders

## ToDo Enhancements For Future
- Deploy a Streamlit dashboard
- Automate retraining pipeline
- Integrate with live customer data
