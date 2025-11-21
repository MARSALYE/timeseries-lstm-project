import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

df = pd.read_csv('./data/synthetic_timeseries.csv')

train_size = int(len(df) * 0.8)
train, test = df.value[:train_size], df.value[train_size:]

model = ARIMA(train, order=(4, 0, 2))
model_fit = model.fit()

forecast = model_fit.forecast(steps=len(test))
rmse = mean_squared_error(test, forecast, squared=False)

print("ARIMA RMSE:", rmse)
