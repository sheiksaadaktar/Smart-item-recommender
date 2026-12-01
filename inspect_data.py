# inspect_data.py - prints the real structure of a dataset
# Usage:  python inspect_data.py "data\your_file.csv"
import sys
import pandas as pd

if len(sys.argv) < 2:
    raise SystemExit('Usage: python inspect_data.py "data\\your_file.csv"')
PATH = sys.argv[1]
print("Using file:", PATH)

try:
    df = pd.read_csv(PATH)
except UnicodeDecodeError:
    df = pd.read_csv(PATH, encoding="latin-1")

print("SHAPE (rows, columns):", df.shape)
print("\nCOLUMNS AND TYPES:")
print(df.dtypes)
print("\nFIRST 3 ROWS:")
print(df.head(3).to_string())
print("\nMISSING VALUES PER COLUMN:")
print(df.isna().sum())
print("\nDUPLICATE ROWS:", df.duplicated().sum())
print("\nPRICE-LIKE COLUMN SUMMARY:")
for c in df.columns:
    if "price" in c.lower():
        print(df[c].describe())
for c in df.columns:
    if str(df[c].dtype) in ("object", "str", "string"):
        print(f"\n{c}: {df[c].nunique()} unique, examples: {df[c].dropna().unique()[:5].tolist()}")