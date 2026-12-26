
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter
from scipy import stats


project_root = Path(__file__).resolve().parents[1]

processed_file = (
    project_root / "data" / "processed" / "thyroid_cleaned.csv"
)
figure_file = (
    project_root / "figures" / "fig3_diagnosis_by_sex.png"
)
report_file = (
    project_root / "docs" / "sex_diagnosis_analysis.txt"
)

diagnosis_groups = {
    "negative": "Negative",
    "compensated hypothyroid": "Hypothyroidism-related",
    "primary hypothyroid": "Hypothyroidism-related",
    "secondary hypothyroid": "Hypothyroidism-related",
}

sex_order = ["F", "M"]
group_order = ["Negative", "Hypothyroidism-related"]

thyroid_records = pd.read_csv(processed_file)

required_columns = {"sex", "diagnosis"}

if not required_columns.issubset(thyroid_records.columns):
    raise ValueError("The processed dataset is missing required columns.")

if thyroid_records["diagnosis"].isna().any():
    raise ValueError("Missing diagnostic classifications were found.")

unknown_diagnoses = (
    set(thyroid_records["diagnosis"].unique())
    - set(diagnosis_groups)
)

if unknown_diagnoses:
    raise ValueError(
        f"Unexpected diagnoses: {unknown_diagnoses}"
    )

missing_sex_count = thyroid_records["sex"].isna().sum()

analysis_records = thyroid_records.dropna(
    subset=["sex"]
).copy()

if not set(analysis_records["sex"].unique()).issubset(set(sex_order)):
    raise ValueError("Unexpected recorded sex categories.")

analysis_records["diagnostic_group"] = (
    analysis_records["diagnosis"].map(diagnosis_groups)
)

contingency = pd.crosstab(
    analysis_records["sex"],
    analysis_records["diagnostic_group"],
).reindex(
    index=sex_order,
    columns=group_order,
    fill_value=0,
)

if (contingency.sum(axis=1) == 0).any():
    raise ValueError("Both recorded sex groups must contain observations.")

if (contingency.sum(axis=0) == 0).any():
    raise ValueError("Both diagnostic groups must contain observations.")

chi2, chi2_pvalue, degrees_of_freedom, expected = (
    stats.chi2_contingency(contingency, correction=False)
)

if expected.min() < 5:
    _, pvalue = stats.fisher_exact(contingency.to_numpy())
    test_name = "Fisher's exact test"
    statistic_name = "Chi-square statistic (descriptive)"
else:
    pvalue = chi2_pvalue
    test_name = "Pearson chi-square test"
    statistic_name = "Chi-square statistic"

sample_size = contingency.to_numpy().sum()
cramers_v = (chi2 / sample_size) ** 0.5

group_percentages = (
    contingency.div(contingency.sum(axis=1), axis=0) * 100
)

sex_counts = contingency.sum(axis=1)

sex_labels = [
    f"{sex} (n={sex_counts[sex]:,})"
    for sex in sex_order
]

fig, ax = plt.subplots(figsize=(9, 6))

x_positions = range(len(sex_order))
bar_width = 0.36

for index, group in enumerate(group_order):
    offset = (index - 0.5) * bar_width

    percentages = group_percentages[group].to_numpy()

    bars = ax.bar(
        [position + offset for position in x_positions],
        percentages,
        bar_width,
        label=group,
    )

    ax.bar_label(
        bars,
        labels=[f"{value:.1f}%" for value in percentages],
        padding=3,
    )

ax.set_xticks(list(x_positions), sex_labels)
ax.set_ylim(0, 105)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

ax.set_title(
    "Diagnostic Classification Distribution by Recorded Sex",
    pad=15,
)
ax.set_xlabel("Recorded sex")
ax.set_ylabel("Proportion within sex category")
ax.legend(title="Diagnostic classification")
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

figure_file.parent.mkdir(parents=True, exist_ok=True)
report_file.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(figure_file, dpi=300, bbox_inches="tight")
plt.close(fig)

expected_counts = pd.DataFrame(
    expected,
    index=sex_order,
    columns=group_order,
)

report = [
    "SEX AND DIAGNOSTIC CLASSIFICATION ANALYSIS",
    "",
    f"Observations included: {sample_size:,}",
    f"Observations excluded due to missing sex: {missing_sex_count:,}",
    "",
    "CONTINGENCY TABLE",
    contingency.to_string(),
    "",
    "WITHIN-SEX PERCENTAGES",
    group_percentages.round(2).to_string(),
    "",
    "EXPECTED COUNTS",
    expected_counts.round(2).to_string(),
    "",
    "STATISTICAL TEST",
    f"Test: {test_name}",
    f"{statistic_name}: {chi2:.4f}",
    f"P-value: {pvalue:.6g}",
    f"Chi-square reference degrees of freedom: {degrees_of_freedom}",
    f"Cramer's V: {cramers_v:.4f}",
    f"Minimum expected count: {expected.min():.2f}",
    f"Significance threshold: 0.05",
    "",
    "INTERPRETATION NOTES",
    "The analysis examines association within this clinical dataset.",
    "It does not estimate general-population disease prevalence.",
    "Missing sex observations were excluded from this analysis only.",
    "Original diagnostic classifications remain unchanged in the CSV.",
    "Cramer's V describes the association strength using the",
    "Pearson chi-square statistic.",
]

report_file.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8",
)

print("SEX AND DIAGNOSTIC CLASSIFICATION ANALYSIS")

print("\nContingency table:")
print(contingency.to_string())

print("\nWithin-sex percentages:")
print(group_percentages.round(2).to_string())

print(f"\nStatistical test: {test_name}")
print(f"{statistic_name}: {chi2:.4f}")
print(f"P-value: {pvalue:.6g}")
print(f"Cramer's V: {cramers_v:.4f}")

print(f"\nObservations included: {sample_size:,}")
print(f"Missing sex observations excluded: {missing_sex_count:,}")

print(f"\nFigure saved to: {figure_file}")
print(f"Report saved to: {report_file}")
