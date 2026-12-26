
from pathlib import Path

import pandas as pd
from scipy import stats


project_root = Path(__file__).resolve().parents[1]
processed_file = (
    project_root / "data" / "processed" / "thyroid_cleaned.csv"
)
report_file = project_root / "docs" / "tsh_comparison.txt"

diagnosis_groups = {
    "negative": "Negative",
    "compensated hypothyroid": "Hypothyroidism-related",
    "primary hypothyroid": "Hypothyroidism-related",
    "secondary hypothyroid": "Hypothyroidism-related",
}

thyroid_records = pd.read_csv(processed_file)

required_columns = {"diagnosis", "tsh"}

if not required_columns.issubset(thyroid_records.columns):
    raise ValueError("The processed dataset is missing required columns.")

if thyroid_records["diagnosis"].isna().any():
    raise ValueError("Missing diagnostic classifications were found.")

unexpected_diagnoses = (
    set(thyroid_records["diagnosis"].unique())
    - set(diagnosis_groups)
)

if unexpected_diagnoses:
    raise ValueError(
        f"Unexpected diagnostic classifications: {unexpected_diagnoses}"
    )

thyroid_records["tsh"] = pd.to_numeric(
    thyroid_records["tsh"],
    errors="raise",
)

if (thyroid_records["tsh"].dropna() <= 0).any():
    raise ValueError("TSH measurements must be positive.")

thyroid_records["diagnostic_group"] = (
    thyroid_records["diagnosis"].map(diagnosis_groups)
)

analysis_records = thyroid_records.dropna(
    subset=["tsh"]
)

negative_tsh = analysis_records.loc[
    analysis_records["diagnostic_group"] == "Negative",
    "tsh",
]

hypothyroid_tsh = analysis_records.loc[
    analysis_records["diagnostic_group"] == "Hypothyroidism-related",
    "tsh",
]

if negative_tsh.empty or hypothyroid_tsh.empty:
    raise ValueError(
        "Both diagnostic groups must contain TSH measurements."
    )

group_summaries = []

for group_name, measurements in [
    ("Negative", negative_tsh),
    ("Hypothyroidism-related", hypothyroid_tsh),
]:
    first_quartile = measurements.quantile(0.25)
    third_quartile = measurements.quantile(0.75)

    group_summaries.append({
        "group": group_name,
        "n": measurements.count(),
        "median": measurements.median(),
        "q1": first_quartile,
        "q3": third_quartile,
        "iqr": third_quartile - first_quartile,
    })

group_summary = pd.DataFrame(group_summaries).set_index("group")

test = stats.mannwhitneyu(
    hypothyroid_tsh,
    negative_tsh,
    alternative="two-sided",
    method="auto",
)

cliffs_delta = (
    2 * test.statistic
    / (len(hypothyroid_tsh) * len(negative_tsh))
) - 1

significance = (
    "Statistically significant difference at alpha = 0.05."
    if test.pvalue < 0.05
    else "No statistically significant difference at alpha = 0.05."
)

report = [
    "TSH COMPARISON: HYPOTHYROID-RELATED VS NEGATIVE",
    "",
    "GROUP SUMMARIES",
    group_summary.round(3).to_string(),
    "",
    "MANN-WHITNEY U TEST",
    "Test: Two-sided Mann-Whitney U",
    f"U statistic: {test.statistic:.3f}",
    f"P-value: {test.pvalue:.6g}",
    f"Cliff's delta: {cliffs_delta:.4f}",
    f"Significance threshold: 0.05",
    significance,
    "",
    "INTERPRETATION NOTES",
    "The test compares the distributions of two independent groups.",
    "Cliff's delta measures the direction and magnitude of their difference.",
    "Positive Cliff's delta indicates higher TSH values in the",
    "hypothyroidism-related group relative to the negative group.",
    "The test does not necessarily represent a test of medians alone.",
    "This is an exploratory association, not evidence of causation.",
    "Diagnostic classifications may incorporate thyroid laboratory results.",
]

report_file.parent.mkdir(parents=True, exist_ok=True)
report_file.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8",
)

print("TSH COMPARISON")
print("\nGroup summaries:")
print(group_summary.round(3).to_string())

print("\nMann-Whitney U test:")
print(f"U statistic: {test.statistic:.3f}")
print(f"P-value: {test.pvalue:.6g}")
print(f"Cliff's delta: {cliffs_delta:.4f}")
print(significance)

print(f"\nFull analysis saved to: {report_file}")
