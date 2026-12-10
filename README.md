# example9


from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = (
    Path.home()
    / "Downloads"
    / "sample_seavue_trident_360_train_val_samples.csv"
)

OUTPUT_DIR = INPUT_FILE.parent / "seavue_dataset_profiling"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading dataset...")

df = pd.read_csv(
    INPUT_FILE,
    dtype=str,
    low_memory=False,
    keep_default_na=False,
    encoding="utf-8-sig",
)

print("\nDataset loaded successfully.")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns):,}")
print(f"File size: {INPUT_FILE.stat().st_size / 1024**2:.2f} MiB")


# ============================================================
# COLUMN PROFILING
# ============================================================

column_profiles = []

for column in df.columns:

    values = df[column].str.strip()
    populated = values[values.ne("")]

    column_profiles.append(
        {
            "column_name": column,
            "total_records": len(values),
            "non_missing": len(populated),
            "missing": len(values) - len(populated),
            "missing_pct": round(
                (len(values) - len(populated))
                / max(len(values), 1)
                * 100,
                2,
            ),
            "unique_values": populated.nunique(),
            "max_value_length": (
                populated.str.len().max()
                if not populated.empty
                else 0
            ),
            "multiline_records": values.str.contains(
                r"[\r\n]", regex=True
            ).sum(),
        }
    )

profile = pd.DataFrame(column_profiles)

profile.to_csv(
    OUTPUT_DIR / "01_column_profile.csv",
    index=False,
)


# ============================================================
# IDENTIFY POTENTIAL KEY COLUMNS
# ============================================================

keywords = [
    "study",
    "subject",
    "patient",
    "subj",
    "visit",
    "event",
    "bag_id",
    "dataset",
    "fold",
]

key_columns = [
    column
    for column in df.columns
    if any(
        keyword in column.lower()
        for keyword in keywords
    )
]

print("\nPotential identification columns:")

for column in key_columns:
    print(f"  - {column}")


# ============================================================
# STUDY DISTRIBUTION
# ============================================================

study_columns = [
    column
    for column in df.columns
    if "study" in column.lower()
]

study_distributions = []

for column in study_columns:

    counts = df[column].value_counts(dropna=False)

    print(f"\nStudy distribution: {column}")
    print(counts.head(20))

    for value, count in counts.items():
        study_distributions.append(
            {
                "column_name": column,
                "study_value": value,
                "record_count": count,
            }
        )

pd.DataFrame(
    study_distributions,
    columns=[
        "column_name",
        "study_value",
        "record_count",
    ],
).to_csv(
    OUTPUT_DIR / "02_study_distribution.csv",
    index=False,
)


# ============================================================
# COLUMN INVENTORY
# ============================================================

pd.DataFrame(
    {
        "column_position": range(1, len(df.columns) + 1),
        "column_name": df.columns,
    }
).to_csv(
    OUTPUT_DIR / "03_column_inventory.csv",
    index=False,
)


# ============================================================
# SUMMARY
# ============================================================

print("\nAll dataset columns:")

for index, column in enumerate(df.columns, start=1):
    print(f"{index:03d}. {column}")

print("\nProfiling completed successfully.")
print(f"Reports saved to: {OUTPUT_DIR}")

