import numpy as np
import pandas as pd
import shap
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler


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

best_units = 32
best_dropout = 0.2
best_lr = 0.001

model = Sequential([
    LSTM(best_units, input_shape=(seq_len, 1)),
    Dropout(best_dropout),
    Dense(1)
])

model.compile(optimizer=tf.keras.optimizers.Adam(best_lr), loss='mse')
model.fit(X_train, y_train, epochs=10, batch_size=16, verbose=0)

explainer = shap.DeepExplainer(model, X_train[:100])
shap_values = explainer.shap_values(X_test[:10])

shap.summary_plot(shap_values[0], X_test[:10])
