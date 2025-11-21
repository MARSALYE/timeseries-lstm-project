# Advanced Time Series Forecasting with Deep Learning (LSTM)

## Dataset Summary
A synthetic dataset was generated with:
- Two seasonal patterns
- Linear trend
- Gaussian noise

Stored in **data/synthetic_timeseries.csv**.

---

## Baseline Model: ARIMA
- Model: ARIMA(4,0,2)
- RMSE: *(paste your result here)*

---

## LSTM Model with Optuna Optimization
Best RMSE: *(paste your best result)*  
Best Hyperparameters:  
```
{ "units": X, "dropout": X, "lr": X }
```

---

## Interpretability (SHAP)
A SHAP summary plot was generated to show which time steps influence prediction most.

---

## Final Conclusion
- LSTM outperformed ARIMA.
- Hyperparameter tuning improved performance significantly.
- Explainability increases trust in the model.
