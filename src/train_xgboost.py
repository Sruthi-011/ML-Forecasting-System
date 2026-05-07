import pandas as pd
import numpy as np
import joblib

from xgboost import XGBRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error


df = pd.read_csv(
    "data/processed/featured_sales.csv"
)

df['Date'] = pd.to_datetime(df['Date'])


state_name = "California"

state_df = df[df['State'] == state_name]


state_df = state_df.sort_values(by='Date')


features = [
    'lag_1',
    'lag_7',
    'lag_30',
    'rolling_mean_7',
    'rolling_std_7',
    'day_of_week',
    'month',
    'week',
    'year',
    'holiday_flag'
]

target = 'Total'

train_size = int(len(state_df) * 0.8)

train = state_df[:train_size]

test = state_df[train_size:]

X_train = train[features]

y_train = train[target]

X_test = test[features]

y_test = test[target]


model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)


predictions = model.predict(X_test)


mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

y_nonzero = y_test.replace(0, np.nan)

mape = np.mean(
    np.abs(
        (y_nonzero - predictions)
        / y_nonzero
    )
) * 100

print("\nXGBOOST MODEL RESULTS")

print(f"MAE  : {mae:.2f}")

print(f"RMSE : {rmse:.2f}")

print(f"MAPE : {mape:.2f}")


joblib.dump(
    model,
    "models/xgboost/xgb_model.pkl"
)

print("\nXGBoost Model Saved Successfully")