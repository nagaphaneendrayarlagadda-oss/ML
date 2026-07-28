import pandas as pd

df = pd.read_csv("boston.csv")
print(df.tail())
print(df.head())
print(df.info())
print(df.describe())
print(df.columns())