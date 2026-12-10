# example9


from pathlib import Path
import os

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ARD_FILENAME = (
    "CNTO1275CRD3007_seavue_wk56_ard_merged_slim_20261209.csv"
)

CV_FILE = (
    Path.home()
    / "Downloads"
    / "seavue_clinical_extraction"
    / "03_seavue_clinical_raw.csv"
)

OUTPUT_DIR = (
    Path.home()
    / "Downloads"
    / "seavue_clinical_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEGMENTS = [
    "ileum",
    "rcolon",
    "tcolon",
    "lcolon",
    "rectum",
]

ID_CANDIDATES = [
    "USUBJID",
    "subject_id",
    "patient",
    "USUBJID_raw",
    "USUBJID_deid",
]

# Only literal visit equivalences are applied.
# Additional mappings must be reviewed manually.

VISIT_MAP = {
    "SCREENING": "SCREENING",
    "WEEK 52": "WEEK 52",
    "EARLY TERMINATION": "EARLY TERMINATION",
}

TOLERANCE = 1e-8


# ============================================================
# LOCATE ARD FILE
# ============================================================

candidate_roots = [
    Path.home(),
    Path.home() / "OneDrive",
    Path.home() / "OneDrive - JNJ",
]

for env_name in [
    "OneDrive",
    "OneDriveCommercial",
    "OneDriveConsumer",
]:
    env_value = os.environ.get(env_name)

    if env_value:
        candidate_roots.append(Path(env_value))

candidate_roots.extend(
    Path.home().glob("OneDrive*")
)

candidate_paths = [
    root
    / "Desktop"
    / "ard_data"
    / "csv"
    / "slim"
    / ARD_FILENAME
    for root in candidate_roots
]

ARD_FILE = next(
    (path for path in candidate_paths if path.is_file()),
    None,
)

if ARD_FILE is None:
    raise FileNotFoundError(
        "SEAVUE ARD not found. "
        "Please configure ARD_FILE manually."
    )

if not CV_FILE.is_file():
    raise FileNotFoundError(CV_FILE)

print(f"ARD file: {ARD_FILE}")
print(f"CV file:  {CV_FILE}")


# ============================================================
# LOAD DATASETS
# ============================================================

def load_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
        encoding="utf-8-sig",
    )


ard = load_csv(ARD_FILE)
cv = load_csv(CV_FILE)

for name, df, required in [
    ("ARD", ard, ["USUBJID", "AVISIT"]),
    ("CV", cv, ["USUBJID", "VISIT"]),
]:
    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name}: missing columns {missing}"
        )


def normalize(series):
    return (
        series.astype(str)
        .str.strip()
        .str.upper()
    )


def unique_nonempty(series):
    values = normalize(series)
    return set(values[values.ne("")])


def save_report(df, filename):
    df.to_csv(
        OUTPUT_DIR / filename,
        index=False,
    )


# ============================================================
# 01 - DATASET SUMMARY
# ============================================================

dataset_summary = pd.DataFrame([
    {
        "dataset": "SEAVUE_ARD",
        "records": len(ard),
        "columns": len(ard.columns),
        "unique_subjects": len(
            unique_nonempty(ard["USUBJID"])
        ),
        "unique_visits": len(
            unique_nonempty(ard["AVISIT"])
        ),
    },
    {
        "dataset": "SEAVUE_CV",
        "records": len(cv),
        "columns": len(cv.columns),
        "unique_subjects": len(
            unique_nonempty(cv["USUBJID"])
        ),
        "unique_visits": len(
            unique_nonempty(cv["VISIT"])
        ),
    },
])

save_report(
    dataset_summary,
    "01_dataset_summary.csv",
)

print("\nDATASET SUMMARY")
print(dataset_summary.to_string(index=False))


# ============================================================
# 02 - SUBJECT IDENTIFIER MATCHING
# ============================================================

ard_ids = unique_nonempty(ard["USUBJID"])

id_results = []

for column in ID_CANDIDATES:

    if column not in cv.columns:
        continue

    cv_ids = unique_nonempty(cv[column])

    matched = ard_ids & cv_ids

    id_results.append({
        "cv_identifier": column,
        "ard_unique_subjects": len(ard_ids),
        "cv_unique_subjects": len(cv_ids),
        "matched_subjects": len(matched),
        "cv_only_subjects": len(cv_ids - ard_ids),
        "ard_only_subjects": len(ard_ids - cv_ids),
        "cv_match_pct": round(
            len(matched) / max(len(cv_ids), 1) * 100,
            2,
        ),
    })

id_summary = (
    pd.DataFrame(id_results)
    .sort_values(
        "matched_subjects",
        ascending=False,
    )
)

save_report(
    id_summary,
    "02_subject_identifier_matching.csv",
)

print("\nSUBJECT IDENTIFIER MATCHING")
print(id_summary.to_string(index=False))


# ============================================================
# 03 - VISIT INVENTORY
# ============================================================

visit_reports = []

for dataset_name, df, visit_col in [
    ("ARD", ard, "AVISIT"),
    ("CV", cv, "VISIT"),
]:

    columns = [visit_col]

    if dataset_name == "ARD" and "AVISITN" in df.columns:
        columns.append("AVISITN")

    summary = (
        df.groupby(columns, dropna=False)
        .agg(
            records=("USUBJID", "size"),
            unique_subjects=(
                "USUBJID",
                lambda x: len(unique_nonempty(x)),
            ),
        )
        .reset_index()
        .rename(columns={visit_col: "visit"})
    )

    summary.insert(0, "dataset", dataset_name)

    visit_reports.append(summary)

visit_inventory = pd.concat(
    visit_reports,
    ignore_index=True,
)

save_report(
    visit_inventory,
    "03_visit_inventory.csv",
)

print("\nVISIT INVENTORY")
print(visit_inventory.to_string(index=False))


# ============================================================
# 04 - PROVISIONAL VISIT MATCHING
# ============================================================

ard_visits = unique_nonempty(ard["AVISIT"])

visit_results = []

for visit in sorted(unique_nonempty(cv["VISIT"])):

    mapped_visit = VISIT_MAP.get(visit, visit)

    visit_results.append({
        "cv_visit": visit,
        "proposed_ard_visit": mapped_visit,
        "exact_normalized_match": (
            mapped_visit in ard_visits
        ),
        "status": (
            "EXACT_LABEL_MATCH"
            if mapped_visit in ard_visits
            else "REVIEW_REQUIRED"
        ),
    })

visit_matching = pd.DataFrame(visit_results)

save_report(
    visit_matching,
    "04_visit_matching.csv",
)

print("\nVISIT MATCHING")
print(visit_matching.to_string(index=False))


# ============================================================
# 05 - PATIENT-VISIT MATCHING
# ============================================================

# Evaluate all identifier candidates.
# Do not automatically select an identifier.

ard_keys = pd.DataFrame({
    "subject": normalize(ard["USUBJID"]),
    "visit": normalize(ard["AVISIT"]),
})

ard_keys = ard_keys.loc[
    ard_keys["subject"].ne("")
    & ard_keys["visit"].ne("")
]

ard_duplicate_rows = int(
    ard_keys.duplicated(
        ["subject", "visit"],
        keep=False,
    ).sum()
)

ard_key_set = set(
    ard_keys.itertuples(
        index=False,
        name=None,
    )
)

matching_results = []

for column in ID_CANDIDATES:

    if column not in cv.columns:
        continue

    cv_keys = pd.DataFrame({
        "subject": normalize(cv[column]),
        "visit": normalize(cv["VISIT"]).replace(
            VISIT_MAP
        ),
    })

    cv_keys = cv_keys.loc[
        cv_keys["subject"].ne("")
        & cv_keys["visit"].ne("")
    ]

    cv_duplicate_rows = int(
        cv_keys.duplicated(
            ["subject", "visit"],
            keep=False,
        ).sum()
    )

    cv_key_set = set(
        cv_keys.itertuples(
            index=False,
            name=None,
        )
    )

    matched = ard_key_set & cv_key_set

    matching_results.append({
        "cv_identifier": column,
        "ard_patient_visit_keys": len(ard_key_set),
        "cv_patient_visit_keys": len(cv_key_set),
        "matched_keys": len(matched),
        "cv_only_keys": len(cv_key_set - ard_key_set),
        "ard_only_keys": len(ard_key_set - cv_key_set),
        "ard_duplicate_key_rows": ard_duplicate_rows,
        "cv_duplicate_key_rows": cv_duplicate_rows,
        "cv_match_pct": round(
            len(matched) / max(len(cv_key_set), 1) * 100,
            2,
        ),
    })

key_matching = pd.DataFrame(matching_results)

save_report(
    key_matching,
    "05_patient_visit_matching.csv",
)

print("\nPATIENT-VISIT MATCHING")
print(key_matching.to_string(index=False))


# ============================================================
# NUMERIC VALIDATION HELPERS
# ============================================================

def numeric(column):
    return pd.to_numeric(
        cv[column],
        errors="coerce",
    )


def compare_numeric(check_name, observed, expected):

    eligible = (
        observed.notna()
        & expected.notna()
    )

    agreement = (
        (observed - expected).abs()
        <= TOLERANCE
    ) & eligible

    n_eligible = int(eligible.sum())
    n_agree = int(agreement.sum())

    return {
        "validation": check_name,
        "total_records": len(cv),
        "evaluable_records": n_eligible,
        "agreement": n_agree,
        "disagreement": n_eligible - n_agree,
        "not_evaluable": len(cv) - n_eligible,
        "agreement_pct": (
            round(n_agree / n_eligible * 100, 2)
            if n_eligible
            else None
        ),
    }


# ============================================================
# 06 - AFFECTED SURFACE AGREEMENT
# ============================================================

affected_results = []

for segment in SEGMENTS + ["total"]:

    col_a = f"PAffsurf_{segment}"
    col_b = f"PAffsurfarea_{segment}"

    if not {col_a, col_b}.issubset(cv.columns):
        continue

    affected_results.append(
        compare_numeric(
            segment,
            numeric(col_a),
            numeric(col_b),
        )
    )

affected_summary = pd.DataFrame(
    affected_results
)

save_report(
    affected_summary,
    "06_affected_surface_agreement.csv",
)


# ============================================================
# 07 - SES-CD COMPONENT CONSISTENCY
# ============================================================

sescd_results = []

for segment in SEGMENTS + ["total"]:

    observed_col = f"SESCD_{segment}"

    for affected_prefix in [
        "PAffsurf",
        "PAffsurfarea",
    ]:

        component_cols = [
            f"PSUlcer_{segment}",
            f"PUlcersurf_{segment}",
            f"{affected_prefix}_{segment}",
            f"PNarrow_{segment}",
        ]

        required = [
            observed_col,
            *component_cols,
        ]

        if not set(required).issubset(cv.columns):
            continue

        components = cv[component_cols].apply(
            pd.to_numeric,
            errors="coerce",
        )

        # Require all four components.
        # Missing values are not replaced by zero.

        expected = components.sum(
            axis=1,
            min_count=4,
        )

        sescd_results.append(
            compare_numeric(
                f"{segment} | {affected_prefix}",
                numeric(observed_col),
                expected,
            )
        )

sescd_summary = pd.DataFrame(sescd_results)

save_report(
    sescd_summary,
    "07_sescd_component_consistency.csv",
)


# ============================================================
# 08 - NARROWING SCORE RANGE VALIDATION
# ============================================================

narrowing_results = []

for segment in SEGMENTS + ["total"]:

    column = f"PNarrow_{segment}"

    if column not in cv.columns:
        continue

    raw = cv[column].str.strip()
    values = numeric(column)

    populated = raw.ne("")
    non_numeric = populated & values.isna()

    maximum = 15 if segment == "total" else 3

    valid = (
        values.between(0, maximum)
        & values.mod(1).eq(0)
    )

    invalid = values.notna() & ~valid

    narrowing_results.append({
        "variable": column,
        "expected_min": 0,
        "expected_max": maximum,
        "non_missing": int(populated.sum()),
        "missing": int((~populated).sum()),
        "non_numeric": int(non_numeric.sum()),
        "valid_numeric": int(valid.sum()),
        "invalid_numeric": int(invalid.sum()),
        "observed_min": values.min(),
        "observed_max": values.max(),
    })

narrowing_summary = pd.DataFrame(
    narrowing_results
)

save_report(
    narrowing_summary,
    "08_narrowing_range_validation.csv",
)


# ============================================================
# 09 - TOTAL VS SEGMENT CONSISTENCY
# ============================================================

total_results = []

for prefix in [
    "SESCD",
    "PSUlcer",
    "PUlcersurf",
    "PAffsurf",
    "PAffsurfarea",
    "PNarrow",
]:

    total_col = f"{prefix}_total"

    segment_cols = [
        f"{prefix}_{segment}"
        for segment in SEGMENTS
    ]

    required = [
        total_col,
        *segment_cols,
    ]

    if not set(required).issubset(cv.columns):
        continue

    components = cv[segment_cols].apply(
        pd.to_numeric,
        errors="coerce",
    )

    # Strict check: all five segments available.

    expected = components.sum(
        axis=1,
        min_count=5,
    )

    total_results.append(
        compare_numeric(
            f"{prefix} | complete segments",
            numeric(total_col),
            expected,
        )
    )

total_summary = pd.DataFrame(total_results)

save_report(
    total_summary,
    "09_total_segment_consistency.csv",
)


# ============================================================
# 10 - SEGMENT MISSINGNESS CONSISTENCY
# ============================================================

missingness_results = []

for segment in SEGMENTS:

    columns = [
        f"{prefix}_{segment}"
        for prefix in [
            "SESCD",
            "PSUlcer",
            "PUlcersurf",
            "PAffsurf",
            "PAffsurfarea",
            "PNarrow",
        ]
    ]

    columns = [
        col for col in columns
        if col in cv.columns
    ]

    if len(columns) < 2:
        continue

    missing_matrix = cv[columns].apply(
        lambda x: x.str.strip().eq("")
    )

    all_missing = missing_matrix.all(axis=1)
    all_present = ~missing_matrix.any(axis=1)

    mixed = ~(all_missing | all_present)

    missingness_results.append({
        "segment": segment,
        "variables_evaluated": len(columns),
        "all_present": int(all_present.sum()),
        "all_missing": int(all_missing.sum()),
        "mixed_missingness": int(mixed.sum()),
    })

missingness_summary = pd.DataFrame(
    missingness_results
)

save_report(
    missingness_summary,
    "10_segment_missingness_consistency.csv",
)


# ============================================================
# 11 - VARIABLE INVENTORY
# ============================================================

variable_inventory = []

for dataset_name, df in [
    ("ARD", ard),
    ("CV", cv),
]:

    for column in df.columns:

        populated = df[column].str.strip().ne("")

        variable_inventory.append({
            "dataset": dataset_name,
            "variable": column,
            "records": len(df),
            "non_missing": int(populated.sum()),
            "missing": int((~populated).sum()),
            "coverage_pct": round(
                populated.mean() * 100,
                2,
            ),
        })

save_report(
    pd.DataFrame(variable_inventory),
    "11_variable_inventory.csv",
)


# ============================================================
# FINAL SUMMARY
# ============================================================

for title, report in [
    ("AFFECTED SURFACE AGREEMENT", affected_summary),
    ("SES-CD CONSISTENCY", sescd_summary),
    ("NARROWING RANGE VALIDATION", narrowing_summary),
    ("TOTAL SEGMENT CONSISTENCY", total_summary),
    ("SEGMENT MISSINGNESS", missingness_summary),
]:

    print(f"\n{title}")
    print(report.to_string(index=False))

print("\n" + "=" * 60)
print("SEAVUE CLINICAL VALIDATION COMPLETED")
print("=" * 60)

print(f"Reports saved to: {OUTPUT_DIR}")
print("Original datasets were not modified.")

