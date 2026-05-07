import pandas as pd

df = pd.read_excel("data/raw/sales_data.xlsx")

print(df.head())

print(df.columns)

df['Date'] = pd.to_datetime(df['Date'])

df = df.sort_values(by='Date')

print(df.isnull().sum())

df['Total'] = df['Total'].interpolate()

all_dates = pd.date_range(
    start=df['Date'].min(),
    end=df['Date'].max(),
    freq='D'
)

states = df['State'].unique()

final_data = []

for state in states:

    temp = df[df['State'] == state]

    temp = temp.set_index('Date')

    temp = temp.reindex(all_dates)

    temp['State'] = state

    temp['Total'] = temp['Total'].interpolate()

    temp = temp.reset_index()

    temp.rename(columns={'index':'Date'}, inplace=True)

    final_data.append(temp)

cleaned_df = pd.concat(final_data)

cleaned_df = cleaned_df.dropna()

cleaned_df.to_csv(
    "data/processed/cleaned_sales.csv",
    index=False
)

print("Preprocessing Completed Successfully")

print(cleaned_df.head())