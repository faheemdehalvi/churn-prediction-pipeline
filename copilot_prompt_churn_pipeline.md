# GitHub Copilot Chat Prompt — Churn Prediction Pipeline
# Paste this entire prompt into the Copilot Chat panel in VS Code (Ctrl+Shift+I)
# Build one notebook at a time, confirm before moving to the next

---

I want to build a complete, portfolio-quality end-to-end churn prediction ML pipeline project.
This project must demonstrate the full data science lifecycle:
discovery → cleaning → feature engineering → modelling → evaluation → explainability → production thinking.

## Project overview
Predict which telecom customers are likely to churn using the Telco Customer Churn dataset from Kaggle.
The goal is not just to build a model — it is to build a production-ready pipeline with explainability
and business recommendations, the way a professional data scientist would.

## Dataset
Telco Customer Churn — download from:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn
File name: WA_Fn-UseC_-Telco-Customer-Churn.csv
Place in: data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv

## Step 1 — Project structure

Create this exact folder structure:

```
churn-prediction-pipeline/
├── data/
│   ├── raw/                        ← dataset goes here
│   └── processed/                  ← cleaned + engineered data
├── notebooks/
│   ├── 01_business_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_modelling.ipynb
│   └── 05_explainability_insights.ipynb
├── outputs/
│   └── figures/                    ← all saved plots
├── models/                         ← saved model files
├── README.md
├── requirements.txt
└── .gitignore
```

## Step 2 — requirements.txt

Include:
pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, shap,
imbalanced-learn, jupyter, joblib

## Step 3 — Build notebook 01_business_understanding.ipynb

This notebook is markdown only — no code. It must contain:

1. A heading: "Business problem"
   Content: "A telecom company loses revenue every time a customer churns.
   Acquiring a new customer costs 5-7x more than retaining an existing one.
   This project builds a model to predict which customers are likely to churn
   so the retention team can intervene proactively."

2. A heading: "What success looks like"
   Content: Define the target variable (Churn: Yes/No),
   explain why we care more about recall than accuracy for this problem
   (missing a churner is more costly than a false alarm),
   and define what a production-ready model needs to deliver.

3. A heading: "Questions this analysis will answer"
   - Which customer characteristics most strongly predict churn?
   - What is the profile of a high-risk churner?
   - At what threshold should we trigger a retention intervention?
   - What is the expected business value of deploying this model?

4. A heading: "Constraints and assumptions"
   - Dataset is a static snapshot, not a live stream
   - We assume retention interventions have a 20% success rate
   - We define "high risk" as churn probability > 0.5

## Step 4 — Build notebook 02_eda.ipynb

1. Opening markdown cell: restate the 3 key business questions from notebook 01

2. Load data:
```python
df = pd.read_csv('../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv')
```

3. Initial inspection:
   - df.shape, df.dtypes, df.isnull().sum()
   - df['Churn'].value_counts(normalize=True) — print class imbalance clearly
   - Convert TotalCharges to numeric (it's stored as string in this dataset):
     df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
   - Print how many nulls appeared after conversion and what to do with them

4. Univariate analysis — save all plots to outputs/figures/:
   - Churn distribution bar chart (show the ~26%/74% split) — churn_distribution.png
   - Distribution of tenure coloured by churn — tenure_churn.png
   - Distribution of MonthlyCharges coloured by churn — charges_churn.png
   - Contract type vs churn rate (grouped bar) — contract_churn.png

5. Bivariate analysis:
   - Correlation heatmap of numeric features — correlation_heatmap.png
   - Churn rate by InternetService type — internet_churn.png
   - Churn rate by PaymentMethod — payment_churn.png
   - Churn rate by SeniorCitizen status — senior_churn.png

6. A markdown summary cell — plain English findings:
   - What is the churn rate in this dataset?
   - Which 3 features show the strongest visual relationship with churn?
   - Is there class imbalance? How severe?
   - One surprising finding from the EDA

## Step 5 — Build notebook 03_preprocessing.ipynb

1. Load raw data (repeat cleaning from notebook 02)

2. Handle missing values:
   - TotalCharges: fill nulls with median (explain why median not mean)
   - Drop customerID column (not a feature)

3. Encode target variable:
   - Convert Churn Yes/No to 1/0
   - Print value counts after encoding

4. Encode categorical features — use two approaches and explain why:
   - Binary categoricals (Yes/No columns): LabelEncoder
   - Multi-class categoricals (InternetService, Contract, PaymentMethod): 
     pd.get_dummies with drop_first=True to avoid dummy variable trap
   - Print shape before and after encoding

5. Feature engineering — add these new features:
   - tenure_group: bin tenure into 0-12, 13-24, 25-48, 49-60, 61+ months
     (explain why binning tenure adds value over raw tenure)
   - charges_per_month: TotalCharges / (tenure + 1)
     (explain what this captures that MonthlyCharges alone doesn't)
   - has_multiple_services: 1 if customer has 3+ services, else 0
     (count PhoneService, InternetService, OnlineSecurity, TechSupport, 
      StreamingTV, StreamingMovies)

6. Train/test split:
   - 80/20 split, stratified on target, random_state=42
   - Print class distribution in both train and test sets

7. Handle class imbalance using SMOTE on training set only:
   - Import SMOTE from imblearn
   - Apply ONLY to X_train and y_train (never to test set — explain why)
   - Print class distribution before and after SMOTE

8. Scale features:
   - StandardScaler fit on X_train only, transform both X_train and X_test
   - Explain why we fit only on training data (data leakage)

9. Save processed data:
   - Save X_train, X_test, y_train, y_test to data/processed/ using joblib

10. A markdown cell explaining data leakage:
    "Data leakage occurs when information from outside the training dataset
    is used to create the model. Fitting the scaler on the full dataset before
    splitting would leak test set statistics into training — the model would
    effectively 'know' things about the test set it shouldn't."

## Step 6 — Build notebook 04_modelling.ipynb

1. Load processed data from data/processed/

2. Baseline model — Logistic Regression:
   - Fit on X_train_resampled, y_train_resampled
   - Predict on X_test (original, not resampled)
   - Print: accuracy, precision, recall, F1, ROC-AUC
   - Plot confusion matrix — save as lr_confusion_matrix.png
   - Plot ROC curve — save as lr_roc_curve.png
   - A markdown cell: "Why we care more about recall than accuracy here"

3. Main model — XGBoost:
   - Fit XGBClassifier(random_state=42, eval_metric='logloss')
   - Same evaluation metrics as above
   - Plot confusion matrix — xgb_confusion_matrix.png
   - Plot ROC curve — xgb_roc_curve.png
   - Feature importance bar chart (top 15 features) — xgb_feature_importance.png

4. Model comparison table — markdown cell with a clean table:
   | Metric | Logistic Regression | XGBoost |
   |--------|--------------------|---------| 
   | Accuracy | X% | X% |
   | Precision | X% | X% |
   | Recall | X% | X% |
   | F1 Score | X% | X% |
   | ROC-AUC | X% | X% |

5. Threshold analysis:
   - Plot precision-recall curve for XGBoost — pr_curve.png
   - Find optimal threshold using F1 score maximisation
   - Print: "At threshold X, we catch Y% of churners (recall) 
     with Z% precision"

6. Save best model:
```python
import joblib
joblib.dump(xgb_model, '../models/churn_model_xgb.pkl')
joblib.dump(scaler, '../models/scaler.pkl')
print("Models saved successfully")
```

## Step 7 — Build notebook 05_explainability_insights.ipynb

1. Load model and test data

2. SHAP analysis:
   - Create SHAP explainer: explainer = shap.TreeExplainer(xgb_model)
   - Calculate shap_values = explainer.shap_values(X_test)
   
3. SHAP visualisations — save all to outputs/figures/:
   - Summary plot (beeswarm) — shap_summary.png
     This shows EVERY feature's impact on EVERY prediction
   - Bar plot of mean absolute SHAP values — shap_importance.png
     This shows overall feature importance
   - SHAP dependence plot for top 2 features — shap_dependence_tenure.png, shap_dependence_charges.png
     This shows HOW each feature affects predictions

4. A markdown cell after each SHAP plot explaining what it shows in plain English:
   After summary plot: "Red dots on the right mean high feature values push 
   towards churn prediction. Blue dots on the left mean high feature values 
   reduce churn probability."
   
5. High-risk customer profile:
   - Filter test set for predicted churn probability > 0.7
   - Print mean feature values for this high-risk group vs overall population
   - Describe the profile in a markdown cell:
     "A high-risk churner in this dataset is typically..."

6. Business value calculation:
   - Assume: average customer monthly revenue = $65
   - Assume: average customer lifetime = 24 months
   - Assume: retention intervention cost = $15 per customer
   - Assume: intervention success rate = 20%
   Calculate and print:
   - Number of true positives (churners correctly identified) from test set
   - Revenue saved if we intervene on all predicted churners
   - Cost of interventions
   - Net value of deploying the model
   Show the formula clearly in a markdown cell

7. Final markdown cell — "What I would do next in production":
   - Deploy model as a REST API endpoint using FastAPI or Flask
   - Schedule weekly scoring run on full customer base
   - Build monitoring dashboard tracking: prediction drift, 
     feature distribution shift, model performance over time
   - Set up automated retraining trigger when AUC drops below 0.75
   - A/B test: compare retention rate of model-targeted group 
     vs random intervention group over 90 days
   - Expand features: add clickstream data, support ticket history, 
     NPS scores

## Coding standards throughout

- Every code cell has a markdown cell above explaining what AND why
- All plots saved to outputs/figures/ before plt.show()
- random_state=42 everywhere
- Descriptive variable names: X_train not X1
- Print shapes after every transformation so you can see what changed
- Use f-strings for all printed results:
  print(f"Churn rate: {df['Churn'].mean():.1%}")

## After all notebooks

1. .gitignore must include:
```
data/raw/
data/processed/
models/
*.csv
__pycache__/
.ipynb_checkpoints/
*.pkl
.env
venv/
```

2. Note: *.pkl is ignored because model files can be large.
   In a real project you'd use MLflow or DVC to track models.
   For this portfolio project, document the model metrics in the README instead.

---

Build one notebook at a time. Start with folder structure and requirements.txt,
confirm before moving to notebook 01.
