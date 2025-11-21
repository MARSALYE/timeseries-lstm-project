import numpy as np
import pandas as pd
import optuna
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error


def create_sequences(data, seq_len):
    xs, ys = [], []
    for i in range(len(data) - seq_len):
        xs.append(data[i:i + seq_len])
        ys.append(data[i + seq_len])
    return np.array(xs), np.array(ys)


df = pd.read_csv('./data/synthetic_timeseries.csv')

scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df)

seq_len = 20
train_size = int(len(df) * 0.8)

X, y = create_sequences(df_scaled, seq_len)

X_train = X[:train_size - seq_len]
X_test = X[train_size - seq_len:]
y_train = y[:train_size - seq_len]
y_test = y[train_size - seq_len:]


def objective(trial):
    units = trial.suggest_int("units", 16, 64)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

    model = Sequential([
        LSTM(units, input_shape=(seq_len, 1)),
        Dropout(dropout),
        Dense(1)
    ])

    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='mse')

    model.fit(X_train, y_train, epochs=10, batch_size=16, verbose=0)

    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds, squared=False)

    return rmse


study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=20)

print("Best RMSE:", study.best_value)
print("Best Params:", study.best_params)
