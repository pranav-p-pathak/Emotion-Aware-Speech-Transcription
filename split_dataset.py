import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Load metadata
metadata_path = "data/metadata/ravdess_metadata.csv"
df = pd.read_csv(metadata_path)

# First split: Train vs Temp (Val + Test)
train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df['emotion'])

# Second split: Validation vs Test (from Temp)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df['emotion'])

# Make sure split directories exist
os.makedirs("data/metadata/splits", exist_ok=True)

# Save CSVs
train_df.to_csv("data/metadata/splits/train.csv", index=False)
val_df.to_csv("data/metadata/splits/val.csv", index=False)
test_df.to_csv("data/metadata/splits/test.csv", index=False)

print(f"Train: {len(train_df)} files")
print(f"Validation: {len(val_df)} files")
print(f"Test: {len(test_df)} files")
