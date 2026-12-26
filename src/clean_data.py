
from pathlib import Path

import pandas as pd


project_root = Path(__file__).resolve().parents[1]
raw_file = project_root / "data" / "raw" / "allhypo.data"
processed_file = (
    project_root / "data" / "processed" / "thyroid_cleaned.csv"
)
report_file = project_root / "docs" / "cleaning_report.txt"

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

numeric_columns = [
    "age",
    "tsh",
    "t3",
    "tt4",
    "t4u",
    "fti",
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

allowed_categories = {
    "sex": {"F", "M"},
    "referral_source": {"WEST", "STMW", "SVHC", "SVI", "SVHD", "other"},
    "diagnosis": {
        "negative",
        "compensated hypothyroid",
        "primary hypothyroid",
        "secondary hypothyroid",
    },
}

thyroid_records = pd.read_csv(
    raw_file,
    header=None,
    dtype="string",
    na_values="?",
)

original_observations = len(thyroid_records)

if thyroid_records.shape[1] != len(feature_columns) + 1:
    raise ValueError(
        f"Expected 30 original fields, found {thyroid_records.shape[1]}."
    )

thyroid_records.columns = [*feature_columns, "class_record"]

class_fields = (
    thyroid_records.pop("class_record")
    .str.strip()
    .str.extract(
        r"^(?P<diagnosis>.+?)\.\|(?P<source_record_id>\d+)$"
    )
)

if class_fields.isna().any().any():
    raise ValueError(
        "Could not parse every diagnosis and source record identifier."
    )

thyroid_records = pd.concat(
    [thyroid_records, class_fields],
    axis=1,
)

if thyroid_records["diagnosis"].isna().any():
    raise ValueError("Missing diagnostic classifications were found.")

for column, allowed_values in allowed_categories.items():
    unexpected_values = (
        set(thyroid_records[column].dropna().unique())
        - allowed_values
    )

    if unexpected_values:
        raise ValueError(
            f"Unexpected values in {column}: {unexpected_values}"
        )

for column in numeric_columns:
    thyroid_records[column] = pd.to_numeric(
        thyroid_records[column],
        errors="raise",
    )

for column in binary_columns:
    unexpected_values = (
        set(thyroid_records[column].dropna().unique())
        - {"f", "t"}
    )

    if unexpected_values:
        raise ValueError(
            f"Unexpected binary values in {column}: {unexpected_values}"
        )

    thyroid_records[column] = (
        thyroid_records[column]
        .map({"f": False, "t": True})
        .astype("boolean")
    )

max_plausible_age = 120

invalid_age_mask = (
    thyroid_records["age"].lt(0)
    | thyroid_records["age"].gt(max_plausible_age)
)

invalid_age_records = thyroid_records.loc[
    invalid_age_mask,
    ["source_record_id", "age", "diagnosis"],
].copy()

thyroid_records.loc[invalid_age_mask, "age"] = pd.NA

if (
    thyroid_records["tbg"].notna().any()
    or thyroid_records["tbg_measured"].isna().any()
    or not thyroid_records["tbg_measured"].eq(False).all()
):
    raise ValueError(
        "TBG data does not match the documented exclusion criteria."
    )

thyroid_records = thyroid_records.drop(
    columns=["tbg_measured", "tbg"]
)

for column in ["sex", "referral_source", "diagnosis"]:
    thyroid_records[column] = thyroid_records[column].astype("category")

if len(thyroid_records) != original_observations:
    raise ValueError("The number of observations changed during cleaning.")

if thyroid_records["source_record_id"].isna().any():
    raise ValueError("Missing source record identifiers were found.")

processed_file.parent.mkdir(parents=True, exist_ok=True)
report_file.parent.mkdir(parents=True, exist_ok=True)

thyroid_records.to_csv(processed_file, index=False)

missing_summary = pd.DataFrame({
    "missing_count": thyroid_records.isna().sum(),
    "missing_percent": (
        thyroid_records.isna().mean() * 100
    ).round(1),
})

diagnosis_counts = thyroid_records["diagnosis"].value_counts()

report = [
    "THYROID DATA CLEANING REPORT",
    "",
    f"Original observations: {original_observations:,}",
    f"Processed observations: {len(thyroid_records):,}",
    f"Processed columns: {thyroid_records.shape[1]}",
    f"Invalid ages flagged: {len(invalid_age_records)}",
    f"Missing values after cleaning: "
    f"{thyroid_records.isna().sum().sum():,}",
    "",
    "REMOVED COLUMNS",
    "tbg_measured",
    "tbg",
    "",
    "FLAGGED AGE OBSERVATIONS",
    (
        invalid_age_records.to_string(index=False)
        if not invalid_age_records.empty
        else "None"
    ),
    "",
    "DIAGNOSTIC CLASS COUNTS",
    diagnosis_counts.to_string(),
    "",
    "MISSING VALUES BY FIELD",
    missing_summary.to_string(),
    "",
    "OUTPUT COLUMNS",
    ", ".join(thyroid_records.columns),
]

report_file.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8",
)

print("DATA CLEANING COMPLETE")
print(f"Original observations: {original_observations:,}")
print(f"Processed observations: {len(thyroid_records):,}")
print(f"Processed columns: {thyroid_records.shape[1]}")
print(f"Invalid ages flagged: {len(invalid_age_records)}")
print(
    f"Missing values: {thyroid_records.isna().sum().sum():,}"
)

print("\nDiagnostic class counts:")
print(diagnosis_counts.to_string())

print(f"\nProcessed dataset saved to: {processed_file}")
print(f"Cleaning report saved to: {report_file}")
