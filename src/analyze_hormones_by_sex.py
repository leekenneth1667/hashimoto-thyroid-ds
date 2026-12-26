from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu


project_root = Path(__file__).resolve().parents[1]

processed_file = (
    project_root / "data" / "processed" / "thyroid_cleaned.csv"
)
figure_file = (
    project_root / "figures" / "fig4_hormones_by_sex.png"
)
report_file = (
    project_root / "docs" / "hormones_by_sex.txt"
)

hormone_columns = ["tsh", "tt4"]
sex_order = ["F", "M"]
hypothyroid_labels = [
    "compensated hypothyroid",
    "primary hypothyroid",
    "secondary hypothyroid",
]

if not processed_file.exists():
    raise FileNotFoundError(
        f"Processed dataset not found: {processed_file}"
    )

thyroid_records = pd.read_csv(processed_file)

required_columns = {
    "diagnosis",
    "sex",
    *hormone_columns,
}

missing_columns = required_columns - set(thyroid_records.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {sorted(missing_columns)}"
    )

unexpected_diagnoses = (
    set(thyroid_records["diagnosis"].dropna().unique())
    - {"negative", *hypothyroid_labels}
)

if unexpected_diagnoses:
    raise ValueError(
        f"Unexpected diagnosis categories: {unexpected_diagnoses}"
    )

unexpected_sexes = (
    set(thyroid_records["sex"].dropna().unique())
    - set(sex_order)
)

if unexpected_sexes:
    raise ValueError(
        f"Unexpected recorded sex categories: {unexpected_sexes}"
    )

for column in hormone_columns:
    numeric_values = pd.to_numeric(
        thyroid_records[column],
        errors="coerce",
    )

    invalid_values = (
        thyroid_records[column].notna()
        & numeric_values.isna()
    )

    if invalid_values.any():
        raise ValueError(
            f"Non-numeric values found in {column}."
        )

    if (numeric_values.dropna() <= 0).any():
        raise ValueError(
            f"Non-positive measurements found in {column}."
        )

    thyroid_records[column] = numeric_values

hypothyroid_mask = thyroid_records["diagnosis"].isin(
    hypothyroid_labels
)

hypothyroid_records = thyroid_records.loc[
    hypothyroid_mask
].copy()

missing_sex_count = int(
    hypothyroid_records["sex"].isna().sum()
)

total_missing_sex_count = int(
    thyroid_records["sex"].isna().sum()
)

analysis_records = hypothyroid_records.loc[
    hypothyroid_records["sex"].isin(sex_order)
].copy()

if analysis_records.empty:
    raise ValueError("No eligible observations were found.")

summary_rows = []
test_rows = []

for hormone in hormone_columns:
    hormone_records = analysis_records.dropna(
        subset=[hormone]
    )

    female_values = hormone_records.loc[
        hormone_records["sex"] == "F",
        hormone,
    ]

    male_values = hormone_records.loc[
        hormone_records["sex"] == "M",
        hormone,
    ]

    if female_values.empty or male_values.empty:
        raise ValueError(
            f"Both sex categories need measurements for {hormone}."
        )

    for sex, measurements in [
        ("F", female_values),
        ("M", male_values),
    ]:
        summary_rows.append({
            "hormone": hormone,
            "sex": sex,
            "n": measurements.count(),
            "median": measurements.median(),
            "q1": measurements.quantile(0.25),
            "q3": measurements.quantile(0.75),
            "iqr": (
                measurements.quantile(0.75)
                - measurements.quantile(0.25)
            ),
        })

    test = mannwhitneyu(
        female_values,
        male_values,
        alternative="two-sided",
        method="auto",
    )

    cliffs_delta = (
        2 * test.statistic
        / (len(female_values) * len(male_values))
        - 1
    )

    test_rows.append({
        "hormone": hormone,
        "female_n": len(female_values),
        "male_n": len(male_values),
        "u_statistic": test.statistic,
        "raw_pvalue": test.pvalue,
        "cliffs_delta": cliffs_delta,
    })

group_summary = pd.DataFrame(summary_rows).set_index(
    ["hormone", "sex"]
)

test_summary = pd.DataFrame(test_rows).set_index("hormone")

# Apply the Holm correction across the two hormone comparisons.
p_values = test_summary["raw_pvalue"].to_numpy()
order = np.argsort(p_values)
adjusted_pvalues = np.empty(len(p_values))

running_max = 0.0
number_of_tests = len(p_values)

for rank, index in enumerate(order):
    adjusted_value = (
        number_of_tests - rank
    ) * p_values[index]

    running_max = max(running_max, adjusted_value)
    adjusted_pvalues[index] = min(running_max, 1.0)

test_summary["holm_adjusted_pvalue"] = adjusted_pvalues

# Create the two-panel figure.
sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(
    1,
    len(hormone_columns),
    figsize=(12, 5),
)

for ax, hormone in zip(axes, hormone_columns):
    plot_records = analysis_records.dropna(
        subset=[hormone]
    ).copy()

    counts = plot_records["sex"].value_counts()

    plot_records["sex_label"] = plot_records["sex"].map(
        lambda sex: f"{sex} (n={counts[sex]:,})"
    )

    plot_order = [
        f"{sex} (n={counts[sex]:,})"
        for sex in sex_order
        if counts.get(sex, 0) > 0
    ]

    sns.boxplot(
        data=plot_records,
        x="sex_label",
        y=hormone,
        order=plot_order,
        ax=ax,
    )

    if hormone == "tsh":
        ax.set_yscale("log")

    ax.set_title(f"{hormone.upper()} by Recorded Sex")
    ax.set_xlabel("Recorded sex")
    ax.set_ylabel(
        f"{hormone.upper()} "
        "(recorded measurement units; unspecified)"
    )

fig.suptitle(
    "Thyroid Measurements by Recorded Sex Within the "
    "Hypothyroidism-Related Group",
    y=1.03,
)

fig.tight_layout()
figure_file.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(figure_file, dpi=300, bbox_inches="tight")
plt.close(fig)

# Create the analysis report.
report = [
    "THYROID HORMONE COMPARISON BY RECORDED SEX",
    "",
    f"Hypothyroidism-related observations: "
    f"{len(hypothyroid_records):,}",
    f"Eligible observations with recorded sex: "
    f"{len(analysis_records):,}",
    f"Hypothyroidism-related observations excluded "
    f"due to missing sex: {missing_sex_count:,}",
    f"Observations missing sex across the full dataset: "
    f"{total_missing_sex_count:,}",
    "",
    "GROUP SUMMARIES",
    group_summary.round(4).to_string(),
    "",
    "MANN-WHITNEY U TESTS",
    test_summary.round(6).to_string(),
    "",
    "METHOD",
    "Female and male measurements were compared using two-sided",
    "Mann-Whitney U tests.",
    "Cliff's delta describes the direction and magnitude of differences.",
    "Holm adjustment was applied across the two hormone comparisons.",
    "",
    "INTERPRETATION NOTES",
    "Positive Cliff's delta means female measurements tend to be higher.",
    "Negative Cliff's delta means male measurements tend to be higher.",
    "The tests compare distributions, not necessarily medians alone.",
    "Observations with missing recorded sex were excluded.",
    "The analysis is observational and does not establish causation.",
]

report_file.parent.mkdir(parents=True, exist_ok=True)
report_file.write_text("\n".join(report), encoding="utf-8")

print("THYROID HORMONE COMPARISON BY RECORDED SEX")

print("\nGroup summaries:")
print(group_summary.round(4).to_string())

print("\nMann-Whitney U tests:")
print(test_summary.round(6).to_string())

print(f"\nEligible observations: {len(analysis_records):,}")
print(
    "Hypothyroidism-related observations excluded "
    f"for missing sex: {missing_sex_count:,}"
)
print(
    "Observations missing sex across the full dataset: "
    f"{total_missing_sex_count:,}"
)

print(f"\nFigure saved to: {figure_file}")
print(f"Report saved to: {report_file}")