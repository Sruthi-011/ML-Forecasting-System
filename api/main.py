from fastapi import FastAPI
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model


app = FastAPI()

lstm_model = load_model("models/lstm/lstm_model.keras", compile=False)
scaler = joblib.load("models/lstm/scaler.pkl")
window = joblib.load("models/lstm/window_size.pkl")

df = pd.read_csv("data/processed/featured_sales.csv")
df['Date'] = pd.to_datetime(df['Date'])

@app.get("/")
def home():
    return {
        "message": "Sales Forecasting API Running",
        "best_model": "LSTM"
    }

@app.get("/forecast/{state}")
def forecast(state: str):

    state_df = df[df['State'] == state].sort_values("Date")

    if state_df.empty:
        return {"error": "State not found"}

    data = state_df[['Total']].values
    scaled_data = scaler.transform(data)

    input_seq = scaled_data[-window:].reshape(1, window, 1)

    predictions_scaled = []

    current_input = input_seq

    for _ in range(8):

        pred = lstm_model.predict(current_input, verbose=0)[0][0]

        pred = np.clip(pred, 0, 1)

        predictions_scaled.append(pred)

        current_input = np.concatenate(
            [current_input[:, 1:, :], [[[pred]]]],
            axis=1
        )

    predictions_scaled = np.array(predictions_scaled).reshape(-1, 1)

    predictions = scaler.inverse_transform(predictions_scaled).flatten().tolist()

    return {
        "state": state,
        "model_used": "LSTM",
        "forecast_next_8_weeks": [round(float(x), 2) for x in predictions]
    }