
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


project_root = Path(__file__).resolve().parents[1]

processed_file = (
    project_root / "data" / "processed" / "thyroid_cleaned.csv"
)
figure_file = (
    project_root / "figures" / "fig2_hormone_correlations.png"
)
report_file = (
    project_root / "docs" / "hormone_correlations.txt"
)

hormone_columns = ["tsh", "t3", "tt4", "t4u", "fti"]

thyroid_records = pd.read_csv(processed_file)

if not set(hormone_columns).issubset(thyroid_records.columns):
    raise ValueError("The processed dataset is missing hormone columns.")

hormone_records = thyroid_records[hormone_columns].apply(
    pd.to_numeric,
    errors="raise",
)

correlations = hormone_records.corr(
    method="spearman",
    min_periods=2,
)

available_measurements = hormone_records.notna().astype("int64")
pairwise_counts = available_measurements.T.dot(available_measurements)

if correlations.isna().any().any():
    raise ValueError(
        "Undefined correlations found. Check for constant variables "
        "or insufficient paired observations."
    )

sns.set_theme(style="white", context="notebook")

fig, ax = plt.subplots(figsize=(9, 7))

sns.heatmap(
    correlations,
    annot=True,
    fmt=".2f",
    cmap="vlag",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5,
    cbar_kws={"label": "Spearman correlation (ρ)"},
    ax=ax,
)

ax.set_title(
    "Spearman Correlations Among Thyroid Measurements",
    pad=16,
)
ax.set_xlabel("Thyroid measurement")
ax.set_ylabel("Thyroid measurement")

fig.tight_layout()

figure_file.parent.mkdir(parents=True, exist_ok=True)
report_file.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(figure_file, dpi=300, bbox_inches="tight")
plt.close(fig)

report = [
    "THYROID HORMONE CORRELATION ANALYSIS",
    "",
    "SPEARMAN CORRELATION COEFFICIENTS",
    correlations.round(3).to_string(),
    "",
    "PAIRWISE COMPLETE OBSERVATION COUNTS",
    pairwise_counts.to_string(),
    "",
    "METHOD",
    "Spearman rank correlation was used to examine monotonic associations.",
    "Each variable pair uses observations with both measurements available.",
    "Sample sizes therefore vary between variable pairs.",
    "Missing measurements were not imputed.",
    "",
    "INTERPRETATION NOTES",
    "Positive coefficients indicate positive associations.",
    "Negative coefficients indicate inverse associations.",
    "Correlation does not establish causation.",
    "FTI and other thyroid measurements may be mathematically related.",
    "Correlation coefficients are descriptive; individual significance",
    "tests were not performed.",
    "The analysis is exploratory and does not establish Hashimoto's disease.",
]

report_file.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8",
)

print("HORMONE CORRELATION ANALYSIS")

print("\nSpearman correlations:")
print(correlations.round(3).to_string())

print("\nPairwise observation counts:")
print(pairwise_counts.to_string())

print(f"\nFigure saved to: {figure_file}")
print(f"Report saved to: {report_file}")
