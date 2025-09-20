
import pandas as pd, numpy as np
df = pd.read_csv("data/processed/processed_data.csv")
non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c != "Label"]
print("Non-numeric columns:", non_numeric)

