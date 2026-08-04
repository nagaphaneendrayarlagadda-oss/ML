import pandas as pd
import numpy as np
from scipy.interpolate import dfitpack


def load_data():
    data = pd.read_csv("placement_predict_50k Dataset1.csv")
    df.rename(columns={"target":"placement_status"},
              inplace=True
              )
    return df
def summarize(df):
    return df.shape, df.columns
