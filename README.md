# Churn Prediction Pipeline

End-to-end, portfolio-style churn prediction project using the Telco Customer Churn dataset.

## Key results

| Metric | Logistic Regression | XGBoost |
|--------|--------------------|---------|
| Accuracy | 75.87% | 76.86% |
| Recall | 63.90% | 56.68% |
| ROC-AUC | 81.20% | 80.96% |

## What the model found

- Top 3 churn predictors: `InternetService_Fiber optic`, `PaymentMethod_Electronic check`, `tenure`
- At threshold **0.317**, the XGBoost model maximises F1 on the test set
- High-risk customer profile: customers with fiber optic internet service, electronic check payments, and lower tenure are consistently higher risk in explainability outputs

## Business value (simple estimate)

Using assumptions from the notebook (monthly revenue $65, lifetime 24 months, intervention cost $15, success rate 20%):

- True positives (churners correctly identified in test set): **212**
- Customers targeted for intervention (predicted churners at 0.5): **376**
- Estimated revenue protected: **$66,144**
- Intervention cost: **$5,640**
- Net value: **$60,504**

## Project structure

- `data/raw/`: original Kaggle data file (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- `data/processed/`: saved train/test artifacts from preprocessing
- `notebooks/`: business framing, EDA, preprocessing, modelling, and explainability notebooks
- `outputs/figures/`: all generated figures from analysis and modelling
- `models/`: saved model artifacts (`.pkl`)

## Key visualisations

### SHAP feature importance

![SHAP summary](outputs/figures/shap_summary.png)

### ROC curve (XGBoost)

![ROC curve](outputs/figures/xgb_roc_curve.png)

### Churn distribution

![Churn distribution](outputs/figures/churn_distribution.png)

## Workflow

1. Business framing in `notebooks/01_business_understanding.ipynb`
2. EDA in `notebooks/02_eda.ipynb`
3. Preprocessing and feature engineering in `notebooks/03_preprocessing.ipynb`
4. Modelling and threshold tuning in `notebooks/04_modelling.ipynb`
5. Explainability and business value in `notebooks/05_explainability_insights.ipynb`

## Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

## Notes

- `*.pkl` files are ignored in `.gitignore` for this portfolio project.
- In production, model artifact tracking would typically use tools such as MLflow or DVC.

## Author

Faheem Dehalvi — Master of Data Science, RMIT Melbourne  
[LinkedIn](https://linkedin.com/in/faheem-dehalvi) · [GitHub](https://github.com/faheemdehalvi)
