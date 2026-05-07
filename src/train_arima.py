import pandas as pd
import joblib
import numpy as np

from statsmodels.tsa.statespace.sarimax import SARIMAX

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error


df = pd.read_csv(
    "data/processed/featured_sales.csv"
)

df['Date'] = pd.to_datetime(df['Date'])


state_name = "California"

state_df = df[df['State'] == state_name]


state_df = state_df.sort_values(by='Date')

state_df.set_index('Date', inplace=True)


state_df = state_df.resample('W').sum()


state_df['Total'] = (
    state_df['Total']
    .replace(0, np.nan)
)

state_df['Total'] = (
    state_df['Total']
    .interpolate()
)

state_df = state_df.dropna()


train_size = int(len(state_df) * 0.8)

train = state_df[:train_size]

test = state_df[train_size:]


model = SARIMAX(
    train['Total'],
    order=(1,1,1),
    seasonal_order=(1,1,1,12)
)

results = model.fit(disp=False)


predictions = results.forecast(
    steps=len(test)
)


mae = mean_absolute_error(
    test['Total'],
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        test['Total'],
        predictions
    )
)

test_nonzero = test['Total'].replace(0, np.nan)

mape = np.mean(
    np.abs(
        (test_nonzero - predictions)
        / test_nonzero
    )
) * 100


print("\n ARIMA MODEL RESULTS")

print(f"MAE  : {mae:.2f}")

print(f"RMSE : {rmse:.2f}")

print(f"MAPE : {mape:.2f}")


joblib.dump(
    results,
    "models/arima/arima_model.pkl"
)

print("\nARIMA Model Saved Successfully")