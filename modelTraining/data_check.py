import pandas as pd
df_train = pd.read_csv('data/splits/train.csv')
df_test = pd.read_csv('data/splits/test.csv')
print("Train features:", df_train.columns.tolist())
print("\n")
print("Test features:", df_test.columns.tolist())