# CRM Customer Churn Predictor
**Live Demo:** [Launch App on Streamlit]([https://your-app-url.streamlit.app](https://telecom-customer-churn-predictor-efhlbwadmjvtusudcpzqzu.streamlit.app/))
An interactive machine learning web application built with **Streamlit** and a balanced **CatBoost** pipeline to estimate customer churn probability, identify at-risk accounts, and support proactive CRM retention workflows.

## Business & CRM Value
Customer churn directly reduces recurring revenue. By scoring customer accounts on churn risk, this application helps CRM and retention teams move from reactive cancellations to proactive outreach:
- **Prioritize Retention Queues:** Flag high-risk customers early so retention and account teams focus on accounts most likely to leave.
- **Tailor Interventions:** Use usage, complaint, and account signals to guide targeted offers, support follow-ups, or plan adjustments.
- **Close the CRM Loop:** Log retention actions and outcomes back into CRM records to refine future campaigns and retrain models over time.

## Overview
- **Domain:** Telecom & CRM customer retention (built on the Iranian Telecom churn dataset)
- **Model:** CatBoost (Balanced) serialized pipeline (`models/churn_pipeline.pkl`)
- **Features Evaluated:** Customer demographics, account/plan attributes, usage & activity metrics, service complaints/call failures, and customer value

## Model Performance (Test Set — CatBoost Balanced)
| Metric | Score |
| :--- | :---: |
| **Test ROC-AUC** | `0.9822` |
| **Churn F1-Score** | `0.8264` |
| **Churn Precision** | `0.7576` |
| **Churn Recall** | `0.9091` |

## Project Structure
```text
Telecom_Customer_Churn/
├── .streamlit/
│   └── config.toml
├── dataset/
│   └── customer_churn.csv
├── models/
│   └── churn_pipeline.pkl
├── app.py
├── churn_predict.ipynb
├── requirements.txt
├── .gitignore
└── README.md
