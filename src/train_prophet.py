import pandas as pd
import numpy as np
import joblib

from prophet import Prophet

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error


df = pd.read_csv(
    "data/processed/featured_sales.csv"
)

df['Date'] = pd.to_datetime(df['Date'])


state_name = "California"

state_df = df[df['State'] == state_name]


state_df = state_df.sort_values(by='Date')


state_df = (
    state_df
    .groupby('Date')['Total']
    .sum()
    .reset_index()
)


state_df.columns = ['ds', 'y']


train_size = int(len(state_df) * 0.8)

train = state_df[:train_size]

test = state_df[train_size:]


model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False
)

model.fit(train)


future = model.make_future_dataframe(
    periods=len(test),
    freq='D'
)

forecast = model.predict(future)

predictions = forecast['yhat'][-len(test):].values


mae = mean_absolute_error(
    test['y'],
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        test['y'],
        predictions
    )
)

test_nonzero = test['y'].replace(0, np.nan)

mape = np.mean(
    np.abs(
        (test_nonzero - predictions)
        / test_nonzero
    )
) * 100


print("\nPROPHET MODEL RESULTS")

print(f"MAE  : {mae:.2f}")

print(f"RMSE : {rmse:.2f}")

print(f"MAPE : {mape:.2f}")


joblib.dump(
    model,
    "models/prophet/prophet_model.pkl"
)

print("\nProphet Model Saved Successfully")