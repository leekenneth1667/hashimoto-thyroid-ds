
from pathlib import Path

import pandas as pd


project_root = Path(__file__).resolve().parents[1]
raw_file = project_root / "data" / "raw" / "allhypo.data"
report_file = project_root / "docs" / "dataset_profile.txt"

feature_columns = [
    "age",
    "sex",
    "on_thyroxine",
    "query_on_thyroxine",
    "on_antithyroid_medication",
    "sick",
    "pregnant",
    "thyroid_surgery",
    "i131_treatment",
    "query_hypothyroid",
    "query_hyperthyroid",
    "lithium",
    "goitre",
    "tumor",
    "hypopituitary",
    "psych",
    "tsh_measured",
    "tsh",
    "t3_measured",
    "t3",
    "tt4_measured",
    "tt4",
    "t4u_measured",
    "t4u",
    "fti_measured",
    "fti",
    "tbg_measured",
    "tbg",
    "referral_source",
]

binary_columns = [
    "on_thyroxine",
    "query_on_thyroxine",
    "on_antithyroid_medication",
    "sick",
    "pregnant",
    "thyroid_surgery",
    "i131_treatment",
    "query_hypothyroid",
    "query_hyperthyroid",
    "lithium",
    "goitre",
    "tumor",
    "hypopituitary",
    "psych",
    "tsh_measured",
    "t3_measured",
    "tt4_measured",
    "t4u_measured",
    "fti_measured",
    "tbg_measured",
]

numeric_columns = [
    "age",
    "tsh",
    "t3",
    "tt4",
    "t4u",
    "fti",
    "tbg",
]

categorical_columns = [
    "sex",
    *binary_columns,
    "referral_source",
    "diagnosis",
]

measurement_pairs = [
    ("tsh_measured", "tsh"),
    ("t3_measured", "t3"),
    ("tt4_measured", "tt4"),
    ("t4u_measured", "t4u"),
    ("fti_measured", "fti"),
    ("tbg_measured", "tbg"),
]

expected_categories = {
    "sex": {"M", "F"},
    "referral_source": {"WEST", "STMW", "SVHC", "SVI", "SVHD", "other"},
    "diagnosis": {
        "negative",
        "compensated hypothyroid",
        "primary hypothyroid",
        "secondary hypothyroid",
    },
    **{column: {"f", "t"} for column in binary_columns},
}

thyroid_records = pd.read_csv(
    raw_file,
    header=None,
    dtype="string",
    na_values="?",
)

raw_field_count = thyroid_records.shape[1]

if raw_field_count != len(feature_columns) + 1:
    raise ValueError(
        f"Expected 30 original fields, found {raw_field_count}."
    )

thyroid_records.columns = [*feature_columns, "class_record"]

class_record = thyroid_records.pop("class_record").str.strip()

class_fields = class_record.str.extract(
    r"^(?P<diagnosis>.+?)\.\|(?P<source_record_id>\d+)$"
)

if class_fields.isna().any().any():
    raise ValueError(
        "Could not parse every diagnosis and source record identifier."
    )

thyroid_records = pd.concat(
    [thyroid_records, class_fields],
    axis=1,
)

numeric_records = thyroid_records[numeric_columns].apply(
    pd.to_numeric,
    errors="coerce",
)

invalid_numeric_mask = (
    thyroid_records[numeric_columns].notna()
    & numeric_records.isna()
)

missing_summary = pd.DataFrame({
    "missing_count": thyroid_records.isna().sum(),
    "missing_percent": (
        thyroid_records.isna().mean() * 100
    ).round(1),
}).sort_values("missing_count", ascending=False)

unexpected_categories = {}

for column, allowed_values in expected_categories.items():
    observed_values = set(
        thyroid_records[column].dropna().unique()
    )
    unexpected_values = sorted(observed_values - allowed_values)

    if unexpected_values:
        unexpected_categories[column] = unexpected_values

measurement_checks = []

for flag, measurement in measurement_pairs:
    flag_true_missing = (
        (thyroid_records[flag] == "t")
        & thyroid_records[measurement].isna()
    ).sum()

    flag_false_present = (
        (thyroid_records[flag] == "f")
        & thyroid_records[measurement].notna()
    ).sum()

    flag_missing = thyroid_records[flag].isna().sum()

    measurement_checks.append(
        f"{flag} / {measurement}: "
        f"measured but missing value = {flag_true_missing}, "
        f"not measured but value present = {flag_false_present}, "
        f"missing indicator = {flag_missing}"
    )

diagnosis_counts = thyroid_records["diagnosis"].value_counts(
    dropna=False
)

category_report = []

for column in categorical_columns:
    category_counts = thyroid_records[column].value_counts(
        dropna=False
    )

    category_report.extend([
        f"\n{column}:",
        category_counts.to_string(),
    ])

report = [
    "THYROID DATASET PROFILE",
    "",
    f"Observations: {len(thyroid_records):,}",
    f"Original fields: {raw_field_count}",
    f"Fields after parsing: {thyroid_records.shape[1]}",
    f"Total missing values: {thyroid_records.isna().sum().sum():,}",
    "",
    "DIAGNOSTIC CLASS DISTRIBUTION",
    diagnosis_counts.to_string(),
    "",
    "MISSING VALUES BY FIELD",
    missing_summary.to_string(),
    "",
    "NUMERICAL VARIABLE SUMMARY",
    numeric_records.describe().round(3).T.to_string(),
    "",
    "INVALID NUMERICAL VALUES",
    invalid_numeric_mask.sum().to_string(),
    "",
    "UNEXPECTED CATEGORICAL VALUES",
    (
        str(unexpected_categories)
        if unexpected_categories
        else "None found"
    ),
    "",
    "MEASUREMENT INDICATOR CHECKS",
    *measurement_checks,
    "",
    "CATEGORICAL VARIABLE DISTRIBUTIONS",
    *category_report,
    "",
    "DATASET COLUMNS",
    ", ".join(thyroid_records.columns),
]

report_file.parent.mkdir(parents=True, exist_ok=True)

report_file.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8",
)

print("DATASET PROFILE")
print(f"Observations: {len(thyroid_records):,}")
print(f"Original fields: {raw_field_count}")
print(f"Fields after parsing: {thyroid_records.shape[1]}")
print(f"Total missing values: {thyroid_records.isna().sum().sum():,}")

print("\nDiagnostic class counts:")
print(diagnosis_counts.to_string())

print("\nMissing values by field:")
print(missing_summary.to_string())

print("\nInvalid numerical values:")
print(invalid_numeric_mask.sum().to_string())

print("\nUnexpected categorical values:")
print(unexpected_categories or "None found")

print("\nMeasurement indicator checks:")
print("\n".join(measurement_checks))

print(f"\nFull profile saved to: {report_file}")
