# Telco Customer Churn Prediction & Streamlit App

## Overview
Predicts customer churn (`Churn`: `Yes`/`No`) across 7,043 telecom customer records and 21 columns using preprocessing pipelines, multiple classification models, hyperparameter tuning (`RandomizedSearchCV`), and an interactive Streamlit web app (`app.py`).

## Tech Stack
- **Data & EDA:** Python, Pandas, NumPy, Matplotlib, Seaborn, Statsmodels
- **Machine Learning:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `LabelEncoder`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, `RandomizedSearchCV`), XGBoost (`XGBClassifier`)
- **App & Serialization:** Streamlit, Pickle

## Key Dataset & Project Highlights
- **Dataset:** 7,043 customers × 21 attributes (`tenure`: 0–72 months, mean 32.37; `MonthlyCharges`: $18.25–$118.75, mean $64.76; `TotalCharges` numeric range: $18.80–$8,684.80 with 11 non-numeric/blank strings).
- **Target Distribution:** 5,174 retained (`No`, 73.46%) vs. 1,869 churned (`Yes`, 26.54%).
- **Workflow:** Data preprocessing checks, outlier capping, univariate/bivariate/multivariate EDA, VIF multicollinearity check, 80/20 train-test split (`random_state=30`), baseline model evaluation (`Accuracy`, `Precision`, `Recall`, `F1`), hyperparameter tuning, and saved model (`CustomerChurn.pkl`) powering `app.py`.

## Project Structure
- `app.py` — Multi-page Streamlit app (`Home`, `Customer Churn Prediction`, `About`).
- `customer_churn_prediction.ipynb` — End-to-end EDA, preprocessing, model training, evaluation, and tuning notebook.
- `CustomerChurn.pkl` — Serialized Scikit-learn pipeline/model used by `app.py`.
- `requirements.txt` — Python dependencies.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
2. Run the Streamlit app from the project folder
   ````bash
    streamlit run app.py
3. Or open customer_churn_prediction.ipynb in Jupyter Notebook to run the training and evaluation workflow.
