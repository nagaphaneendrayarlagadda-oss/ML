import pandas as pd
import os

print("Current Working Directory:", os.getcwd())
print("Script Folder:", os.path.dirname(os.path.abspath(__file__)))
print("Files in Script Folder:", os.listdir(os.path.dirname(os.path.abspath(__file__))))

df = pd.read_csv("placement_predict_50k_dataset.csv")

print(df.head())