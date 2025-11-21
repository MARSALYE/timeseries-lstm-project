# Advanced Time Series Forecasting with Deep Learning (LSTM)

## Project Overview
This project builds a synthetic time series dataset, evaluates a baseline ARIMA model, trains a tuned LSTM model using Optuna, and applies SHAP for interpretability.

## How to Run

### 1. Install dependencies
pip install -r requirements.txt

### 2. Generate dataset
python src/preprocess.py

### 3. Run baseline model (ARIMA)
python src/baseline_arima.py

### 4. Run LSTM + Optuna tuning
python src/lstm_optuna.py

### 5. Run SHAP explainability
python src/interpretability_shap.py

## Submission
Use GitIngest:
1. Go to https://gitingest.com
2. Paste your GitHub repo URL
3. Copy the markdown
4. Submit it
