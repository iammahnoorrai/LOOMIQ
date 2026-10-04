import pandas as pd

file_path = r"data/raw/figshare/ground_truth.xlsx"

df = pd.read_excel(
    file_path,
    sheet_name="Sheet 1",
    header=None
)

print("Header rows:")
print(df.iloc[0:3].to_string())

print("\nData rows:")
print(df.iloc[3:].to_string())