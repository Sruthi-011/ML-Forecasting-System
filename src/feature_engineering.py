import pandas as pd
import holidays

df = pd.read_csv("data/processed/cleaned_sales.csv")

df['Date'] = pd.to_datetime(df['Date'])

df = df.sort_values(by=['State', 'Date'])

df['lag_1'] = df.groupby('State')['Total'].shift(1)

df['lag_7'] = df.groupby('State')['Total'].shift(7)

df['lag_30'] = df.groupby('State')['Total'].shift(30)


df['rolling_mean_7'] = (
    df.groupby('State')['Total']
    .transform(lambda x: x.rolling(7).mean())
)

df['rolling_std_7'] = (
    df.groupby('State')['Total']
    .transform(lambda x: x.rolling(7).std())
)


df['day_of_week'] = df['Date'].dt.dayofweek

df['month'] = df['Date'].dt.month

df['week'] = df['Date'].dt.isocalendar().week

df['year'] = df['Date'].dt.year


india_holidays = holidays.India()

df['holiday_flag'] = df['Date'].apply(
    lambda x: 1 if x in india_holidays else 0
)


df = df.dropna()


df.to_csv(
    "data/processed/featured_sales.csv",
    index=False
)

print("Feature Engineering Completed Successfully")

print(df.head())