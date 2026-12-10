# example9


from pathlib import Path

import pandas as pd


# ============================================================
# 01 - CONFIGURATION
# ============================================================

INPUT_FILE = (
    Path.home()
    / "Downloads"
    / "sample_seavue_trident_360_train_val_samples.csv"
)

OUTPUT_DIR = (
    Path.home()
    / "Downloads"
    / "seavue_mapped_gt"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "Mapped_GT_SEAVUE_provisional.csv"
)

DICTIONARY_FILE = (
    OUTPUT_DIR
    / "SEAVUE_GT_variable_dictionary.csv"
)

TARGET_STUDY = "SEAVUE"


# ============================================================
# 02 - IDENTIFIER AND TRACEABILITY COLUMNS
# ============================================================

KEY_COLUMNS = [
    "data_name",
    "USUBJID",
    "USUBJID_raw",
    "USUBJID_deid",
    "subject_id",
    "patient",
    "VISIT",
    "VISIT_raw",
    "VISIT_deid",
    "event_id",
    "bag_id",
    "bag_id_raw",
    "bag_id_deid",
    "FileName",
    "FileName_raw",
    "Site_raw",
]


# ============================================================
# 03 - ENDOSCOPIC VARIABLE MAPPING
# ============================================================

VARIABLE_MAP = {

    # --------------------------------------------------------
    # Presence of Narrowing
    # --------------------------------------------------------

    "PNarrow_ileum": "PNARRI",
    "PNarrow_lcolon": "PNARRLC",
    "PNarrow_rcolon": "PNARRRC",
    "PNarrow_rectum": "PNARRRE",
    "PNarrow_tcolon": "PNARRTC",
    "PNarrow_total": "PNARRTOT",

    # --------------------------------------------------------
    # Affected Surface
    # --------------------------------------------------------

    "PAffsurfarea_ileum": "PAFSURI",
    "PAffsurfarea_lcolon": "PAFSURLC",
    "PAffsurfarea_rcolon": "PAFSURRC",
    "PAffsurfarea_rectum": "PAFSURRE",
    "PAffsurfarea_tcolon": "PAFSURTC",
    "PAffsurfarea_total": "PAFSURTOT",

    # --------------------------------------------------------
    # Size of Ulcers
    # --------------------------------------------------------

    "PSUlcer_ileum": "PULCERI",
    "PSUlcer_lcolon": "PULCERLC",
    "PSUlcer_rcolon": "PULCERRC",
    "PSUlcer_rectum": "PULCERRE",
    "PSUlcer_tcolon": "PULCERTC",
    "PSUlcer_total": "PULCERTOT",

    # --------------------------------------------------------
    # Ulcerated Surface
    # --------------------------------------------------------

    "PUlcersurf_ileum": "PULSURI",
    "PUlcersurf_lcolon": "PULSURLC",
    "PUlcersurf_rcolon": "PULSURRC",
    "PUlcersurf_rectum": "PULSURRE",
    "PUlcersurf_tcolon": "PULSURTC",
    "PUlcersurf_total": "PULSURTOT",

    # --------------------------------------------------------
    # SES-CD Scores
    # --------------------------------------------------------

    "SESCD_ileum": "SESILEUM",
    "SESCD_lcolon": "SESLCOL",
    "SESCD_rcolon": "SESRCOL",
    "SESCD_rectum": "SESRECT",
    "SESCD_tcolon": "SESTCOL",
    "SESCD_total": "SESTOT",
}


# ============================================================
# 04 - ADDITIONAL CLINICAL VARIABLES
# ============================================================

CLINICAL_COLUMNS = [

    # --------------------------------------------------------
    # Biomarkers
    # --------------------------------------------------------

    "CALPRO",
    "CRP",

    # --------------------------------------------------------
    # CDAI Scores
    # --------------------------------------------------------

    "CDAIRAW",
    "CDAIM",
    "CDAIMI",
    "CDAIML",
    "CDAIMNTF",

    # --------------------------------------------------------
    # CDAI Components
    # --------------------------------------------------------

    "CDA201A",
    "CDA202A",
    "CDA203A",
    "CDA204A",
    "CDA205A",
    "CDA206A",
    "CDA207A",
    "CDA208W",
    "CDA208D",
    "CDA208ST",

    # --------------------------------------------------------
    # Patient-Reported Outcomes
    # --------------------------------------------------------

    "PRO_2",
    "PRO_2O",
    "PRO_2I1",
    "PRO_3",
    "PRO_3O",

    # --------------------------------------------------------
    # Demographics
    # --------------------------------------------------------

    "AGE",
    "SEX",
    "RACE",
    "COUNTRY",
    "ETHNIC",

    # --------------------------------------------------------
    # Treatment
    # --------------------------------------------------------

    "ARM",
    "TRT01P",
    "TRT01A",
    "ACTARM",
    "PRTRT",

    # --------------------------------------------------------
    # Disease Characteristics
    # --------------------------------------------------------

    "DISDUR",
    "NUMOPENF",
    "MHILEUM",
    "MHPCOLON",
    "MHPERANL",

    # --------------------------------------------------------
    # Clinical Remission
    # --------------------------------------------------------

    "REMIS",
    "REMIS_M1",
    "REMIS_M2",

    # --------------------------------------------------------
    # Clinical Response
    # --------------------------------------------------------

    "RESP",
    "RESP_M1",
    "RESP_M2",

    # --------------------------------------------------------
    # Endoscopic Remission
    # --------------------------------------------------------

    "ENDREM",
    "ENDREM2",

    # --------------------------------------------------------
    # Endoscopic Response
    # --------------------------------------------------------

    "ENDRES",
    "ENDRES2",

    # --------------------------------------------------------
    # Analysis Flags
    # --------------------------------------------------------

    "ANL02FL",
    "ANL04FL",
]


# ============================================================
# 05 - HELPER FUNCTIONS
# ============================================================

def normalize(series):
    """Normalize text for validation purposes only."""

    return (
        series.astype(str)
        .str.strip()
        .str.upper()
    )


def populated_mask(series):
    """Identify non-empty values without modifying the data."""

    return series.str.strip().ne("")


def get_variable_category(column):
    """Classify variables according to their clinical category."""

    if column in KEY_COLUMNS:
        return "Identifier / traceability"

    if column.startswith("PNarrow_"):
        return "Presence of narrowing"

    if column.startswith("PAffsurfarea_"):
        return "Affected surface"

    if column.startswith("PSUlcer_"):
        return "Size of ulcers"

    if column.startswith("PUlcersurf_"):
        return "Ulcerated surface"

    if column.startswith("SESCD_"):
        return "SES-CD"

    if column in ["CALPRO", "CRP"]:
        return "Biomarker"

    if column.startswith("CDAI"):
        return "CDAI score"

    if column.startswith("CDA20"):
        return "CDAI component"

    if column.startswith("PRO_"):
        return "Patient-reported outcome"

    if column in [
        "AGE",
        "SEX",
        "RACE",
        "COUNTRY",
        "ETHNIC",
    ]:
        return "Demographics"

    if column in [
        "ARM",
        "TRT01P",
        "TRT01A",
        "ACTARM",
        "PRTRT",
    ]:
        return "Treatment"

    if column in [
        "DISDUR",
        "NUMOPENF",
        "MHILEUM",
        "MHPCOLON",
        "MHPERANL",
    ]:
        return "Disease characteristics"

    if column.startswith("REMIS"):
        return "Clinical remission"

    if column.startswith("RESP"):
        return "Clinical response"

    if column.startswith("ENDREM"):
        return "Endoscopic remission"

    if column.startswith("ENDRES"):
        return "Endoscopic response"

    if column.startswith("ANL"):
        return "Analysis flag"

    return "Additional clinical variable"


# ============================================================
# 06 - CHECK INPUT FILE
# ============================================================

if not INPUT_FILE.is_file():
    raise FileNotFoundError(
        f"Input file not found:\n{INPUT_FILE}"
    )

print("=" * 70)
print("SEAVUE MAPPED GT EXTRACTION")
print("=" * 70)

print(f"\nInput file: {INPUT_FILE}")
print(f"Output directory: {OUTPUT_DIR}")

original_size = INPUT_FILE.stat().st_size

print(
    f"Original file size: "
    f"{original_size / 1024**2:.2f} MiB"
)


# ============================================================
# 07 - READ COLUMN INVENTORY
# ============================================================

header = pd.read_csv(
    INPUT_FILE,
    nrows=0,
    encoding="utf-8-sig",
)

available_columns = set(header.columns)

requested_columns = list(
    dict.fromkeys(
        KEY_COLUMNS
        + list(VARIABLE_MAP.keys())
        + CLINICAL_COLUMNS
    )
)

required_columns = [
    "data_name",
    "USUBJID",
    "VISIT",
    *VARIABLE_MAP.keys(),
]

missing_required = [
    column
    for column in required_columns
    if column not in available_columns
]

if missing_required:
    raise ValueError(
        "Required columns not found:\n"
        + "\n".join(missing_required)
    )

selected_columns = [
    column
    for column in requested_columns
    if column in available_columns
]

missing_optional = [
    column
    for column in requested_columns
    if column not in available_columns
]

print("\nCOLUMN SELECTION")

print(f"Original columns: {len(header.columns)}")
print(f"Requested columns: {len(requested_columns)}")
print(f"Selected columns: {len(selected_columns)}")
print(f"Missing optional columns: {len(missing_optional)}")

if missing_optional:

    print("\nOptional columns not available:")

    for column in missing_optional:
        print(f"  - {column}")


# ============================================================
# 08 - LOAD SELECTED COLUMNS ONLY
# ============================================================

print("\nLoading selected clinical columns...")

df = pd.read_csv(
    INPUT_FILE,
    usecols=selected_columns,
    dtype=str,
    keep_default_na=False,
    low_memory=False,
    encoding="utf-8-sig",
)

print(f"Original records: {len(df):,}")


# ============================================================
# 09 - STUDY DISTRIBUTION
# ============================================================

study_normalized = normalize(df["data_name"])

study_distribution = (
    study_normalized
    .value_counts(dropna=False)
)

print("\nSTUDY DISTRIBUTION")
print(study_distribution.to_string())


# ============================================================
# 10 - EXTRACT SEAVUE
# ============================================================

seavue = df.loc[
    study_normalized.eq(TARGET_STUDY),
    selected_columns,
].copy()

if seavue.empty:
    raise ValueError(
        f"No records found for study {TARGET_STUDY}."
    )

print("\nSEAVUE EXTRACTION")

print(f"SEAVUE records: {len(seavue):,}")
print(f"SEAVUE columns: {len(seavue.columns):,}")

unique_subjects = (
    normalize(seavue["USUBJID"])
    .replace("", pd.NA)
    .nunique()
)

print(f"Unique subjects: {unique_subjects:,}")


# ============================================================
# 11 - STANDARDIZE ENDOSCOPIC VARIABLE NAMES
# ============================================================

mapped_gt = seavue.rename(
    columns=VARIABLE_MAP
).copy()

if mapped_gt.columns.duplicated().any():

    duplicated_columns = (
        mapped_gt.columns[
            mapped_gt.columns.duplicated()
        ].tolist()
    )

    raise ValueError(
        "Duplicate column names after mapping: "
        f"{duplicated_columns}"
    )


# ============================================================
# 12 - VALIDATE PATIENT-VISIT GRANULARITY
# ============================================================

keys = pd.DataFrame({
    "USUBJID": normalize(mapped_gt["USUBJID"]),
    "VISIT": normalize(mapped_gt["VISIT"]),
})

complete_keys = keys.ne("").all(axis=1)

valid_keys = keys.loc[complete_keys]

duplicate_rows = int(
    valid_keys.duplicated(
        keep=False
    ).sum()
)

excess_duplicates = int(
    valid_keys.duplicated().sum()
)

unique_patient_visit_keys = len(
    valid_keys.drop_duplicates()
)

missing_key_rows = int(
    (~complete_keys).sum()
)

print("\nPATIENT-VISIT VALIDATION")

print(
    f"Complete keys: "
    f"{int(complete_keys.sum()):,}"
)

print(
    f"Missing keys: "
    f"{missing_key_rows:,}"
)

print(
    f"Unique patient-visit keys: "
    f"{unique_patient_visit_keys:,}"
)

print(
    f"Rows involved in repeated keys: "
    f"{duplicate_rows:,}"
)

print(
    f"Excess duplicate rows: "
    f"{excess_duplicates:,}"
)

if duplicate_rows > 0:
    print(
        "WARNING: Repeated patient-visit keys detected. "
        "All records will be preserved."
    )

if missing_key_rows > 0:
    print(
        "WARNING: Incomplete patient-visit keys detected. "
        "All records will be preserved."
    )


# ============================================================
# 13 - VISIT DISTRIBUTION
# ============================================================

visit_summary = (
    mapped_gt
    .groupby("VISIT", dropna=False)
    .agg(
        records=("USUBJID", "size"),
        unique_subjects=(
            "USUBJID",
            lambda values: (
                normalize(values)
                .replace("", pd.NA)
                .nunique()
            ),
        ),
    )
    .reset_index()
)

print("\nSEAVUE VISIT DISTRIBUTION")

print(
    visit_summary.to_string(index=False)
)


# ============================================================
# 14 - VALIDATE ORIGINAL VALUE PRESERVATION
# ============================================================

for source_column in selected_columns:

    target_column = VARIABLE_MAP.get(
        source_column,
        source_column,
    )

    source_values = (
        seavue[source_column]
        .reset_index(drop=True)
    )

    target_values = (
        mapped_gt[target_column]
        .reset_index(drop=True)
    )

    if not source_values.equals(target_values):

        raise ValueError(
            "Unexpected value modification detected: "
            f"{source_column} -> {target_column}"
        )

if len(mapped_gt) != len(seavue):
    raise ValueError(
        "Unexpected change in the number of records."
    )

print("\nVALUE PRESERVATION CHECK")
print("All selected original values preserved.")


# ============================================================
# 15 - CREATE VARIABLE MAPPING DICTIONARY
# ============================================================

mapping_records = []

for original_column in requested_columns:

    mapped_column = VARIABLE_MAP.get(
        original_column,
        original_column,
    )

    category = get_variable_category(
        original_column
    )

    if original_column not in available_columns:

        mapping_records.append({
            "source_variable": original_column,
            "mapped_variable": mapped_column,
            "category": category,
            "total_records": len(mapped_gt),
            "non_missing": None,
            "missing": None,
            "coverage_pct": None,
            "unique_non_missing": None,
            "source_file": INPUT_FILE.name,
            "mapping_status": "SOURCE_COLUMN_NOT_FOUND",
        })

        continue

    values = mapped_gt[mapped_column]

    populated = populated_mask(values)

    non_missing = int(populated.sum())
    missing = int((~populated).sum())

    coverage_pct = round(
        non_missing / len(mapped_gt) * 100,
        2,
    )

    if original_column in VARIABLE_MAP:

        mapping_status = "PROVISIONAL_NAME_MAPPING"

    else:

        mapping_status = "ORIGINAL_NAME"

    mapping_records.append({
        "source_variable": original_column,
        "mapped_variable": mapped_column,
        "category": category,
        "total_records": len(mapped_gt),
        "non_missing": non_missing,
        "missing": missing,
        "coverage_pct": coverage_pct,
        "unique_non_missing": (
            values.loc[populated].nunique()
        ),
        "source_file": INPUT_FILE.name,
        "mapping_status": mapping_status,
    })

mapping_dictionary = pd.DataFrame(
    mapping_records
)


# ============================================================
# 16 - NARROWING COVERAGE SUMMARY
# ============================================================

narrowing = mapping_dictionary.loc[
    mapping_dictionary["category"].eq(
        "Presence of narrowing"
    )
].copy()

print("\nPRESENCE OF NARROWING COVERAGE")

print(
    narrowing[
        [
            "source_variable",
            "mapped_variable",
            "non_missing",
            "missing",
            "coverage_pct",
        ]
    ].to_string(index=False)
)


# ============================================================
# 17 - ENDOSCOPIC VARIABLE COVERAGE SUMMARY
# ============================================================

endoscopic_categories = [
    "Presence of narrowing",
    "Affected surface",
    "Size of ulcers",
    "Ulcerated surface",
    "SES-CD",
]

endoscopic_dictionary = mapping_dictionary.loc[
    mapping_dictionary["category"].isin(
        endoscopic_categories
    )
].copy()

endoscopic_summary = (
    endoscopic_dictionary
    .groupby("category", sort=False)
    .agg(
        variables=("mapped_variable", "size"),
        variables_with_data=(
            "non_missing",
            lambda values: int(
                values.fillna(0).gt(0).sum()
            ),
        ),
        total_non_missing_values=(
            "non_missing",
            "sum",
        ),
        mean_coverage_pct=(
            "coverage_pct",
            "mean",
        ),
    )
    .reset_index()
)

endoscopic_summary["mean_coverage_pct"] = (
    endoscopic_summary["mean_coverage_pct"]
    .round(2)
)

print("\nENDOSCOPIC VARIABLE SUMMARY")

print(
    endoscopic_summary.to_string(index=False)
)


# ============================================================
# 18 - EXPORT MAPPED GT
# ============================================================

mapped_gt.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig",
)

mapping_dictionary.to_csv(
    DICTIONARY_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 19 - VALIDATE EXPORTED DATASET
# ============================================================

exported = pd.read_csv(
    OUTPUT_FILE,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig",
    low_memory=False,
)

if not exported.equals(
    mapped_gt.reset_index(drop=True)
):
    raise ValueError(
        "Export validation failed. "
        "Exported values differ from the source extraction."
    )

print("\nEXPORT VALIDATION")
print("Exported dataset successfully validated.")


# ============================================================
# 20 - FINAL SUMMARY
# ============================================================

output_size = OUTPUT_FILE.stat().st_size

reduction_pct = (
    1 - output_size / original_size
) * 100

clinical_variables = [
    column
    for column in mapped_gt.columns
    if column not in KEY_COLUMNS
]

print("\n" + "=" * 70)
print("SEAVUE MAPPED GT CREATED SUCCESSFULLY")
print("=" * 70)

print(f"\nRecords: {len(mapped_gt):,}")

print(
    f"Unique subjects: "
    f"{unique_subjects:,}"
)

print(
    f"Unique patient-visit keys: "
    f"{unique_patient_visit_keys:,}"
)

print(f"Total columns: {len(mapped_gt.columns):,}")

print(
    f"Clinical variables: "
    f"{len(clinical_variables):,}"
)

print(
    f"Endoscopic variables: "
    f"{len(VARIABLE_MAP):,}"
)

print(
    f"Narrowing variables: "
    f"{len(narrowing):,}"
)

print(
    f"\nOriginal file size: "
    f"{original_size / 1024**2:.2f} MiB"
)

print(
    f"Output file size: "
    f"{output_size / 1024:.2f} KiB"
)

print(
    f"File size reduction: "
    f"{reduction_pct:.2f}%"
)

print("\nOUTPUT FILES")

print(f"1. {OUTPUT_FILE}")
print(f"2. {DICTIONARY_FILE}")

print("\nDATA INTEGRITY RULES")

print("Original clinical values preserved.")
print("Original identifiers preserved.")
print("Original visit labels preserved.")
print("No missing values imputed.")
print("No duplicate records removed.")
print("No subject identifier crosswalk applied.")
print("No ARD merge performed.")
print("Clinical source provenance remains unconfirmed.")

print("\nExtraction completed.")
