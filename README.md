# example9



from pathlib import Path
import os
import re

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
    / "seavue_identifier_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOCATE ARD
# ============================================================

roots = [Path.home()]
roots.extend(Path.home().glob("OneDrive*"))

for name in ["OneDrive", "OneDriveCommercial"]:
    if os.environ.get(name):
        roots.append(Path(os.environ[name]))

paths = [
    root / "Desktop" / "ard_data" / "csv" / "slim"
    / ARD_FILENAME
    for root in roots
]

ARD_FILE = next(
    (p for p in paths if p.is_file()),
    None,
)

if ARD_FILE is None:
    raise FileNotFoundError(ARD_FILENAME)


# ============================================================
# LOAD DATASETS
# ============================================================

def load_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
        low_memory=False,
    )


ard = load_csv(ARD_FILE)
cv = load_csv(CV_FILE)


# ============================================================
# IDENTIFIER HELPERS
# ============================================================

def normalize(value):
    return str(value).strip().upper()


def mask_pattern(value):
    """
    Preserve identifier structure without exposing
    actual letters or digits.
    """
    value = normalize(value)
    value = re.sub(r"[A-Z]", "A", value)
    value = re.sub(r"[0-9]", "9", value)
    return value


def unique_values(series):
    return {
        normalize(value)
        for value in series
        if normalize(value)
    }


def alphanumeric_only(value):
    return re.sub(
        r"[^A-Z0-9]",
        "",
        normalize(value),
    )


def digits_only(value):
    return re.sub(r"\D", "", value)


def last_numeric_token(value):
    tokens = re.findall(r"\d+", value)
    return tokens[-1] if tokens else ""


def last_two_numeric_tokens(value):
    tokens = re.findall(r"\d+", value)

    if len(tokens) < 2:
        return ""

    return "-".join(tokens[-2:])


def remove_protocol_prefix(value):
    return re.sub(
        r"^CNTO1275CRD3007[-_:\s]*",
        "",
        normalize(value),
    )


# ============================================================
# 01 - IDENTIFIER FORMAT PROFILING
# ============================================================

cv_candidates = [
    "USUBJID",
    "subject_id",
    "patient",
    "USUBJID_deid",
    "USUBJID_raw",
    "bag_id",
    "bag_id_raw",
    "FileName_raw",
    "Site_raw",
]

format_results = []

for dataset_name, df, columns in [
    ("ARD", ard, ["USUBJID"]),
    ("CV", cv, cv_candidates),
]:

    for column in columns:

        if column not in df.columns:
            continue

        values = unique_values(df[column])

        patterns = pd.Series(
            [mask_pattern(v) for v in values],
            dtype=str,
        ).value_counts()

        for pattern, count in patterns.items():

            format_results.append({
                "dataset": dataset_name,
                "column": column,
                "masked_pattern": pattern,
                "unique_values": count,
                "pattern_length": len(pattern),
            })

format_summary = pd.DataFrame(format_results)

format_summary.to_csv(
    OUTPUT_DIR / "01_identifier_format_patterns.csv",
    index=False,
)


# ============================================================
# 02 - CANDIDATE IDENTIFIER TRANSFORMATIONS
# ============================================================

transformations = {
    "exact_normalized": normalize,
    "alphanumeric_only": alphanumeric_only,
    "digits_only": digits_only,
    "last_numeric_token": last_numeric_token,
    "last_two_numeric_tokens": last_two_numeric_tokens,
    "remove_protocol_prefix": remove_protocol_prefix,
}

for length in [4, 5, 6, 7, 8, 9, 10]:

    transformations[f"last_{length}_digits"] = (
        lambda value, n=length:
        digits_only(value)[-n:]
        if len(digits_only(value)) >= n
        else ""
    )


def build_index(values, transform):

    index = {}

    for original in values:

        transformed = transform(original)

        if not transformed:
            continue

        index.setdefault(
            transformed,
            set(),
        ).add(original)

    return index


ard_ids = unique_values(ard["USUBJID"])

results = []

for column in cv_candidates:

    if column not in cv.columns:
        continue

    cv_ids = unique_values(cv[column])

    if not cv_ids:
        continue

    for ard_method, ard_transform in transformations.items():

        ard_index = build_index(
            ard_ids,
            ard_transform,
        )

        for cv_method, cv_transform in transformations.items():

            cv_index = build_index(
                cv_ids,
                cv_transform,
            )

            shared_keys = (
                set(ard_index) & set(cv_index)
            )

            unique_matches = {
                key
                for key in shared_keys
                if len(ard_index[key]) == 1
                and len(cv_index[key]) == 1
            }

            ambiguous_matches = (
                shared_keys - unique_matches
            )

            results.append({
                "cv_column": column,
                "ard_transformation": ard_method,
                "cv_transformation": cv_method,
                "ard_original_ids": len(ard_ids),
                "cv_original_ids": len(cv_ids),
                "shared_transformed_keys": len(shared_keys),
                "one_to_one_matches": len(unique_matches),
                "ambiguous_matches": len(ambiguous_matches),
                "ard_collision_keys": sum(
                    len(v) > 1
                    for v in ard_index.values()
                ),
                "cv_collision_keys": sum(
                    len(v) > 1
                    for v in cv_index.values()
                ),
                "cv_one_to_one_match_pct": round(
                    len(unique_matches)
                    / len(cv_ids) * 100,
                    2,
                ),
            })

matching_summary = pd.DataFrame(results)

matching_summary = matching_summary.sort_values(
    [
        "cv_one_to_one_match_pct",
        "ambiguous_matches",
    ],
    ascending=[False, True],
)

matching_summary.to_csv(
    OUTPUT_DIR / "02_identifier_candidate_matching.csv",
    index=False,
)

matching_summary.head(30).to_csv(
    OUTPUT_DIR / "03_top_identifier_candidates.csv",
    index=False,
)


# ============================================================
# 03 - ARD DEMOGRAPHIC POPULATION CHECK
# ============================================================

adsl_columns = [
    col for col in ard.columns
    if col.startswith("ADSL_")
]

adsl_results = []

for column in adsl_columns:

    populated = ard[column].str.strip().ne("")

    subjects = unique_values(
        ard.loc[populated, "USUBJID"]
    )

    adsl_results.append({
        "variable": column,
        "populated_records": int(populated.sum()),
        "unique_subjects_with_value": len(subjects),
        "ard_total_unique_subjects": len(ard_ids),
        "subjects_without_value": (
            len(ard_ids) - len(subjects)
        ),
    })

pd.DataFrame(adsl_results).to_csv(
    OUTPUT_DIR / "04_ard_adsl_population_check.csv",
    index=False,
)


# ============================================================
# 04 - FULL ARD GRAIN VALIDATION
# ============================================================

grain_results = []

for columns in [
    ["USUBJID"],
    ["USUBJID", "AVISIT"],
    ["USUBJID", "AVISIT", "AVISITN"],
]:

    if not set(columns).issubset(ard.columns):
        continue

    keys = ard[columns].apply(
        lambda col: col.str.strip().str.upper()
    )

    complete = keys.ne("").all(axis=1)
    valid = keys.loc[complete]

    grain_results.append({
        "key": " + ".join(columns),
        "total_records": len(ard),
        "complete_key_records": len(valid),
        "incomplete_key_records": int(
            (~complete).sum()
        ),
        "unique_complete_keys": len(
            valid.drop_duplicates()
        ),
        "rows_in_repeated_keys": int(
            valid.duplicated(
                keep=False
            ).sum()
        ),
        "excess_duplicate_rows": int(
            valid.duplicated().sum()
        ),
    })

pd.DataFrame(grain_results).to_csv(
    OUTPUT_DIR / "05_ard_grain_validation.csv",
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\nTOP IDENTIFIER MATCHING CANDIDATES")

print(
    matching_summary.head(20).to_string(
        index=False
    )
)

print("\nInvestigation completed.")
print(f"Reports saved to: {OUTPUT_DIR}")

print(
    "Candidate matches are exploratory "
    "and must not be used as a validated crosswalk."
)

