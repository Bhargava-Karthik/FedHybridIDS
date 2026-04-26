import pandas as pd

print("Converting UNSW-NB15 training set...")
train = pd.read_parquet("UNSW_NB15_training-set.parquet")
print(f"Training: {len(train)} rows")
print(f"Columns: {list(train.columns)}")

print("Converting UNSW-NB15 testing set...")
test = pd.read_parquet("UNSW_NB15_testing-set.parquet")
print(f"Testing: {len(test)} rows")

combined = pd.concat([train, test], ignore_index=True)
combined.to_csv("unsw_nb15.csv", index=False)
print(f"\nDone! unsw_nb15.csv created with {len(combined)} rows")
print(f"Label distribution:\n{combined['label'].value_counts()}")