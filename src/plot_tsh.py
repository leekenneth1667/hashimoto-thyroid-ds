
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


project_root = Path(__file__).resolve().parents[1]

processed_file = (
    project_root / "data" / "processed" / "thyroid_cleaned.csv"
)
figure_file = project_root / "figures" / "fig1_tsh_by_diagnosis.png"

diagnosis_groups = {
    "negative": "Negative",
    "compensated hypothyroid": "Hypothyroidism-related",
    "primary hypothyroid": "Hypothyroidism-related",
    "secondary hypothyroid": "Hypothyroidism-related",
}

group_order = ["Negative", "Hypothyroidism-related"]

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

thyroid_records["diagnostic_group"] = (
    thyroid_records["diagnosis"].map(diagnosis_groups)
)

plot_records = thyroid_records.dropna(
    subset=["tsh"]
).copy()

if plot_records.empty:
    raise ValueError("No TSH measurements are available.")

if (
    (plot_records["tsh"] <= 0).any()
    or not np.isfinite(plot_records["tsh"]).all()
):
    raise ValueError("TSH measurements must be positive and finite.")

group_counts = (
    plot_records["diagnostic_group"]
    .value_counts()
    .reindex(group_order, fill_value=0)
)

if group_counts.eq(0).any():
    raise ValueError("Both diagnostic groups must contain TSH measurements.")

group_labels = {
    group: f"{group}\n(n={group_counts[group]:,})"
    for group in group_order
}

plot_records["diagnostic_group"] = (
    plot_records["diagnostic_group"].map(group_labels)
)

plot_order = [group_labels[group] for group in group_order]

sns.set_theme(style="whitegrid", context="notebook")

fig, ax = plt.subplots(figsize=(9, 6))

sns.boxplot(
    data=plot_records,
    x="diagnostic_group",
    y="tsh",
    order=plot_order,
    ax=ax,
)

ax.set_yscale("log")
ax.set_title("TSH Distributions by Diagnostic Group", pad=15)
ax.set_xlabel("Diagnostic classification")
ax.set_ylabel("TSH (recorded measurement units; unspecified)")
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

figure_file.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(
    figure_file,
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

print(f"Observations plotted: {len(plot_records):,}")
print("\nObservations per group:")
print(group_counts.to_string())
print(f"\nFigure saved to: {figure_file}")
