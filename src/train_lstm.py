import pandas as pd
import numpy as np
import joblib
import os

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

df = pd.read_csv("data/processed/featured_sales.csv")
df['Date'] = pd.to_datetime(df['Date'])

state_name = "California"
state_df = df[df['State'] == state_name].sort_values(by='Date')

data = state_df[['Total']].values

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

window = 30

X, y = [], []

for i in range(window, len(scaled_data)):
    X.append(scaled_data[i-window:i])
    y.append(scaled_data[i])

X = np.array(X)
y = np.array(y)

train_size = int(len(X) * 0.8)

X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

model = Sequential()

model.add(LSTM(64, return_sequences=True, input_shape=(X.shape[1], 1)))
model.add(LSTM(64))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')

early_stop = EarlyStopping(
    monitor='loss',
    patience=3,
    restore_best_weights=True
)

model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    verbose=1,
    callbacks=[early_stop]
)

predictions = model.predict(X_test)

predictions = scaler.inverse_transform(predictions)
y_test_actual = scaler.inverse_transform(y_test)

mae = mean_absolute_error(y_test_actual, predictions)
rmse = np.sqrt(mean_squared_error(y_test_actual, predictions))
mape = np.mean(np.abs((y_test_actual - predictions) / y_test_actual)) * 100

print("\nLSTM MODEL RESULTS")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"MAPE : {mape:.2f}")

os.makedirs("models/lstm", exist_ok=True)

model.save("models/lstm/lstm_model.keras")
joblib.dump(scaler, "models/lstm/scaler.pkl")
joblib.dump(window, "models/lstm/window_size.pkl")

print("\nLSTM Model, Scaler & Config Saved Successfully")