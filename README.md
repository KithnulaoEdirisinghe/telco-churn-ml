# Telco Customer Churn Prediction

CM2604 Machine Learning coursework (Part 01), 2026/2027.

This project predicts whether a telecom customer will **churn** (cancel their service). It is a binary classification problem, and it compares three models:

- K-Nearest Neighbours (KNN)
- Logistic Regression
- Random Forest

Each model is evaluated in two experimental settings:

1. **Baseline:** default hyperparameters.
2. **Tuned:** hyperparameters chosen with `GridSearchCV` and 5-fold stratified cross-validation.

## Dataset

The data is IBM's *Telco Customer Churn* sample dataset, which is also published on Kaggle. It has 7,043 customers and 21 columns.

- Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- Source file used here: https://github.com/IBM/telco-customer-churn-on-icp4d (`data/Telco-Customer-Churn.csv`)

A copy is stored in `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

## Project structure

```
telco-churn-ml/
├── data/                 # raw dataset
├── figures/              # plots produced by the notebook
├── results/              # model results and fairness check (CSV)
├── telco_churn.ipynb     # full analysis: cleaning, EDA, preprocessing, models, evaluation
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook telco_churn.ipynb
```

Run all cells from top to bottom. The random seed is fixed (`random_state=42`), so the results can be reproduced.

The notebook also runs on Google Colab. Upload the `data/` folder and create an empty `figures/` folder first.
