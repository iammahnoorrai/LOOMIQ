import pandas as pd
from pathlib import Path


# ==========================================
# 1. Define file paths
# ==========================================

input_path = Path("data/raw/figshare/ground_truth.xlsx")
output_path = Path("data/processed/figshare/ground_truth_cleaned.csv")


# ==========================================
# 2. Read the original Excel file
# ==========================================

df = pd.read_excel(
    input_path,
    sheet_name="Sheet 1",
    header=None
)


# ==========================================
# 3. Keep only the actual sample data
# ==========================================

df = df.iloc[3:].copy()
df = df.dropna(how="all").copy()


# ==========================================
# 4. Assign meaningful column names
# ==========================================

df.columns = [
    "yarn",
    "filename",
    "yarn_linear_density",
    "sample_no",
    "evenness_cv",
    "thin_places_03",
    "thin_places_04",
    "thin_places_05",
    "thick_places_35",
    "thick_places_50",
    "neps_140",
    "neps_200",
    "neps_400",
    "hairiness_h_index"
]


# ==========================================
# 5. Fill values from merged Excel cells
# ==========================================

df["yarn"] = df["yarn"].ffill()
df["yarn_linear_density"] = df["yarn_linear_density"].ffill()


# ==========================================
# 6. Display cleaned data
# ==========================================

print("Cleaned shape:", df.shape)

print("\nCleaned columns:")
print(df.columns.tolist())

print("\nCleaned data:")
print(df.to_string(index=False))


# ==========================================
# 7. Create processed data folder
# ==========================================

output_path.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# 8. Save cleaned dataset
# ==========================================

df.to_csv(output_path, index=False)

print("\nCleaned dataset saved to:")
print(output_path)


# ==========================================
# 9. Read the saved CSV again
#    to verify the saved file
# ==========================================

verified_df = pd.read_csv(output_path)


# ==========================================
# 10. Validate the processed dataset
# ==========================================

print("\n" + "=" * 50)
print("VALIDATION")
print("=" * 50)

print("\nFile exists:", output_path.exists())

print("Shape:", verified_df.shape)

print("\nColumns:")
print(verified_df.columns.tolist())

print("\nMissing values:")
print(verified_df.isnull().sum())

print("\nFirst 5 rows of saved CSV:")
print(verified_df.head().to_string(index=False))


# ==========================================
# 11. Basic validation checks
# ==========================================

expected_columns = [
    "yarn",
    "filename",
    "yarn_linear_density",
    "sample_no",
    "evenness_cv",
    "thin_places_03",
    "thin_places_04",
    "thin_places_05",
    "thick_places_35",
    "thick_places_50",
    "neps_140",
    "neps_200",
    "neps_400",
    "hairiness_h_index"
]

print("\nValidation checks:")

if verified_df.shape == (9, 14):
    print("✓ Shape is correct: 9 rows × 14 columns")
else:
    print("✗ Shape is:", verified_df.shape)

if verified_df.columns.tolist() == expected_columns:
    print("✓ Column names are correct")
else:
    print("✗ Column names are incorrect")

if verified_df.isnull().sum().sum() == 0:
    print("✓ No missing values found")
else:
    print("✗ Missing values found")

if verified_df["filename"].tolist() == [
    "A1.avi", "A2.avi", "A3.avi",
    "B1.avi", "B2.avi", "B3.avi",
    "C1.avi", "C2.avi", "C3.avi"
]:
    print("✓ Sample filenames are preserved correctly")
else:
    print("✗ Sample filenames do not match expected values")

print("\nValidation completed.")