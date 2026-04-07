# Churn Prediction Pipeline

End-to-end, portfolio-style churn prediction project using the Telco Customer Churn dataset.

## Project structure

- `data/raw/`: original Kaggle data file (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- `data/processed/`: saved train/test artifacts from preprocessing
- `notebooks/`: business framing, EDA, preprocessing, modelling, and explainability notebooks
- `outputs/figures/`: all generated figures from analysis and modelling
- `models/`: saved model artifacts (`.pkl`)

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
