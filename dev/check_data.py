import pandas as pd

# Load the parquet file
# df = pd.read_parquet('/home/myid/yz44466/Quixer/imdb/plain_text/train-00000-of-00001.parquet')
df = pd.read_parquet('/home/myid/yz44466/Quixer/imdb/plain_text/test-00000-of-00001.parquet')

# Print basic info about the dataset
print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Data types:")
print(df.dtypes)
print("\n" + "="*50 + "\n")

# Print a sample
print("Sample data:")
sample = df.iloc[0]
for column in df.columns:
    print(f"{column}: {sample[column]}")
    print("-" * 30)
