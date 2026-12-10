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

OUTPUT_DIR = INPUT_FILE.parent / "seavue_clinical_extraction"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STUDY_COLUMN = "data_name"
TARGET_STUDY = "SEAVUE"


# ============================================================
# TECHNICAL COLUMNS TO EXCLUDE
# ============================================================

TECHNICAL_COLUMNS = [
    "frame_dir",
    "masked_frame_dir",
    "video_file_path",
    "frames_count",
    "bag_dir",
    "masked_frames_count",
    "instances_path",
    "instances_loc",
    "crop_loc",
    "description",
    "segment",
    "frame_location",
    "start_index_ileum",
    "end_index_ileum",
    "start_index_rcolon",
    "end_index_rcolon",
    "start_index_tcolon",
    "end_index_tcolon",
    "start_index_lcolon",
    "end_index_lcolon",
    "start_index_rectum",
    "end_index_rectum",
    "fps",
    "height",
    "width",
    "Key",
    "ETag",
]


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading original dataset...")

df = pd.read_csv(
    INPUT_FILE,
    dtype=str,
    low_memory=False,
    keep_default_na=False,
    encoding="utf-8-sig",
)

print(f"Original records: {len(df):,}")
print(f"Original columns: {len(df.columns):,}")

required_columns = [
    STUDY_COLUMN,
    "USUBJID",
    "VISIT",
    "bag_id",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns not found: {missing_columns}"
    )


# ============================================================
# STUDY DISTRIBUTION
# ============================================================

df["_study_normalized"] = (
    df[STUDY_COLUMN]
    .str.strip()
    .str.upper()
)

study_summary = (
    df.groupby("_study_normalized", dropna=False)
    .agg(
        records=("bag_id", "size"),
        unique_bags=("bag_id", "nunique"),
        unique_subjects=(
            "USUBJID",
            lambda x: x[x.str.strip().ne("")].nunique(),
        ),
        unique_visits=(
            "VISIT",
            lambda x: x[x.str.strip().ne("")].nunique(),
        ),
    )
    .reset_index()
    .rename(columns={"_study_normalized": "study"})
)

print("\nStudy distribution:")
print(study_summary.to_string(index=False))

study_summary.to_csv(
    OUTPUT_DIR / "01_study_summary.csv",
    index=False,
)


# ============================================================
# REMOVE TECHNICAL COLUMNS
# ============================================================

removed_columns = [
    column
    for column in TECHNICAL_COLUMNS
    if column in df.columns
]

clinical_df = df.drop(columns=removed_columns).copy()

print(f"\nTechnical columns removed: {len(removed_columns)}")


# ============================================================
# EXTRACT SEAVUE
# ============================================================

seavue = clinical_df.loc[
    clinical_df["_study_normalized"].eq(TARGET_STUDY)
].copy()

if seavue.empty:
    raise ValueError(
        f"No records found for {TARGET_STUDY}. "
        "Check the study distribution."
    )

seavue = seavue.drop(columns=["_study_normalized"])

clinical_all = clinical_df.drop(
    columns=["_study_normalized"]
)

clinical_all.to_csv(
    OUTPUT_DIR / "02_seavue_trident_clinical_raw.csv",
    index=False,
)

seavue.to_csv(
    OUTPUT_DIR / "03_seavue_clinical_raw.csv",
    index=False,
)

print(f"\nSEAVUE records: {len(seavue):,}")
print(f"SEAVUE columns: {len(seavue.columns):,}")


# ============================================================
# SEAVUE VISIT DISTRIBUTION
# ============================================================

visit_summary = (
    seavue.groupby("VISIT", dropna=False)
    .agg(
        records=("bag_id", "size"),
        unique_bags=("bag_id", "nunique"),
        unique_subjects=(
            "USUBJID",
            lambda x: x[x.str.strip().ne("")].nunique(),
        ),
    )
    .reset_index()
)

visit_summary.to_csv(
    OUTPUT_DIR / "04_seavue_visit_summary.csv",
    index=False,
)

print("\nSEAVUE visit distribution:")
print(visit_summary.to_string(index=False))


# ============================================================
# PATIENT-VISIT GRANULARITY CHECK
# ============================================================

key_columns = ["USUBJID", "VISIT"]

valid_keys = (
    seavue["USUBJID"].str.strip().ne("")
    & seavue["VISIT"].str.strip().ne("")
)

key_summary = (
    seavue.loc[valid_keys]
    .groupby(key_columns, dropna=False)
    .agg(
        records=("bag_id", "size"),
        unique_bags=("bag_id", "nunique"),
    )
    .reset_index()
)

key_summary.to_csv(
    OUTPUT_DIR / "05_seavue_patient_visit_summary.csv",
    index=False,
)

duplicate_keys = key_summary.loc[
    key_summary["records"].gt(1)
]

print("\nPatient-visit granularity:")
print(f"Records with missing keys: {(~valid_keys).sum():,}")
print(f"Unique patient-visit keys: {len(key_summary):,}")
print(f"Repeated patient-visit keys: {len(duplicate_keys):,}")


# ============================================================
# CLINICAL VARIABLE COVERAGE
# ============================================================

coverage_records = []

for column in seavue.columns:

    values = seavue[column].str.strip()
    populated = values.ne("")

    coverage_records.append(
        {
            "variable": column,
            "total_records": len(seavue),
            "non_missing": int(populated.sum()),
            "missing": int((~populated).sum()),
            "coverage_pct": round(
                populated.mean() * 100,
                2,
            ),
            "unique_non_missing": (
                values[populated].nunique()
            ),
        }
    )

coverage = pd.DataFrame(coverage_records)

coverage.to_csv(
    OUTPUT_DIR / "06_seavue_variable_coverage.csv",
    index=False,
)


# ============================================================
# IDENTIFIER RELATIONSHIP SUMMARY
# ============================================================

identifier_columns = [
    "subject_id",
    "patient",
    "USUBJID",
    "USUBJID_raw",
    "USUBJID_deid",
]

identifier_records = []

for column in identifier_columns:

    if column not in seavue.columns:
        continue

    pairs = seavue[["USUBJID"]].copy()
    pairs["identifier"] = seavue[column]

    pairs = pairs.loc[
        pairs["USUBJID"].str.strip().ne("")
        & pairs["identifier"].str.strip().ne("")
    ].drop_duplicates()

    forward = pairs.groupby("USUBJID")[
        "identifier"
    ].nunique()

    reverse = pairs.groupby("identifier")[
        "USUBJID"
    ].nunique()

    identifier_records.append(
        {
            "identifier": column,
            "unique_pairs": len(pairs),
            "unique_usubjid": len(forward),
            "unique_identifier": len(reverse),
            "usubjid_to_multiple_identifiers": int(
                forward.gt(1).sum()
            ),
            "identifier_to_multiple_usubjid": int(
                reverse.gt(1).sum()
            ),
        }
    )

identifier_summary = pd.DataFrame(identifier_records)

identifier_summary.to_csv(
    OUTPUT_DIR / "07_seavue_identifier_summary.csv",
    index=False,
)


# ============================================================
# NARROWING VARIABLE COVERAGE
# ============================================================

narrowing_coverage = coverage.loc[
    coverage["variable"].str.startswith(
        "PNarrow_",
        na=False,
    )
]

print("\nSEAVUE narrowing variable coverage:")
print(narrowing_coverage.to_string(index=False))

narrowing_coverage.to_csv(
    OUTPUT_DIR / "08_seavue_narrowing_coverage.csv",
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

original_size = INPUT_FILE.stat().st_size

output_file = (
    OUTPUT_DIR / "03_seavue_clinical_raw.csv"
)

output_size = output_file.stat().st_size

reduction = (
    1 - output_size / original_size
) * 100

print("\n" + "=" * 60)
print("CLINICAL EXTRACTION COMPLETED")
print("=" * 60)

print(f"Original file: {original_size / 1024**2:.2f} MiB")
print(f"SEAVUE file: {output_size / 1024**2:.4f} MiB")
print(f"Size reduction: {reduction:.2f}%")
print(f"Output directory: {OUTPUT_DIR}")
