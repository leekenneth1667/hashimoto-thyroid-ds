# Exploring Hypothyroidism Patterns in Public Clinical Data

### A statistical study with biological context from Hashimoto's thyroiditis

## Table of Contents

1. [Project Overview](#project-overview)
2. [Research Questions](#research-questions)
3. [Dataset](#dataset)
4. [Methods](#methods)
5. [Key Findings](#key-findings)
   - [TSH Distributions](#1-tsh-distributions)
   - [Hormone Correlations](#2-hormone-correlations)
   - [Recorded Sex and Diagnostic Classification](#3-recorded-sex-and-diagnostic-classification)
   - [Hormone Measurements by Recorded Sex](#4-hormone-measurements-by-recorded-sex)
6. [Figures](#figures)
7. [Project Structure](#project-structure)
8. [Installation and Reproducibility](#installation-and-reproducibility)
9. [Limitations](#limitations)
10. [Dataset Citation and License](#dataset-citation-and-license)
11. [Project Status](#project-status)
12. [Full Research Documentation](#full-research-documentation)

## Project Overview

This project analyzes a publicly available dataset from the UCI Machine Learning Repository to investigate associations between thyroid function and hypothyroidism. Thyroid-stimulating hormone (TSH), thyroid hormone measurements, and recorded sex are analyzed using statistical methods learned from Columbia Science Honors Program's Introduction to Quantitative Biotechnology course to examine differences between diagnostic groups, relationships among hormone measurements, and patterns within the hypothyroidism-related group.

Information relating to Hashimoto’s thyroiditis may also assist in understanding this analysis. However, information regarding whether or not individuals have Hashimoto’s and information regarding thyroid autoantibodies are not included in the dataset. Consequently, individuals with autoimmune related thyroid disorders are not recognized or identified, and instead this project investigates patterns associated with hypothyroidism.

## Research Questions

1. Do TSH levels differ between those labelled as negative and those labelled as having hypothyroidism?
2. Are there links between TSH, T3, total T4 (TT4), T4U and free thyroxine index (FTI)?
3. Is recorded sex associated with diagnostic classification?
4. Do TSH and TT4 also differ by sex for those labelled as having hypothyroidism?

## Dataset

**Source:** [UCI Machine Learning Repository – Thyroid Disease](https://archive.ics.uci.edu/dataset/102/thyroid+disease)

**Selected files:** `allhypo.data` and `allhypo.names`

The selected dataset contains 2,800 observations from the thyroid disease collection in Garavan Institute originally documented by Ross Quinlan.

There are four diagnostic labels:

| Diagnostic classification | Observations |
|---|---:|
| Negative | 2,580 |
| Compensated hypothyroid | 154 |
| Primary hypothyroid | 64 |
| Secondary hypothyroid | 2 |
| **Total** | **2,800** |

For group comparisons the three classifications related to hypothyroidism were combined into one group that had 220 observations.

## Methods

The project uses Python for data inspection, cleaning, statistical analysis, and visualization.

| Research focus | Methods |
|---|---|
| TSH comparison | Mann–Whitney U test and Cliff's delta |
| Hormone relationships | Pairwise Spearman rank correlations |
| Recorded sex and diagnosis | Pearson chi-square test and Cramér's V |
| Hormones by recorded sex | Mann–Whitney U tests, Cliff's delta, and Holm adjustment |

Missing data is processed depending on the analysis. Both the TBG measurement field and its indicator are removed during processing since they are not measured within the file. An unrealistic age value is recognized as ‘missing’ and maintained.

## Key Findings

### 1. TSH distributions

The group related to hypothyroidism had a higher TSH distribution than the negative one.

| Group | Observations | Median TSH |
|---|---:|---:|
| Negative | 2,296 | 1.2 |
| Hypothyroidism-related | 220 | 12.0 |

A significant difference in distributions was identified (p=2.1039×10⁻¹²⁵) using the Mann-Whitney U test and Cliff’s delta was 0.9706, which showed there to be a very large difference with greater TSH levels observed in the group relating to hypothyroidism.

### 2. Hormone correlations

Spearman analysis identified several relationships among the hormone measurements. The strongest positive correlation was between TT4 and FTI (ρ = 0.746). TSH had negative correlations with TT4 (ρ = −0.343) and FTI (ρ = −0.399).

These are descriptive associations and do not establish causal relationships.

### 3. Recorded sex and diagnostic classification

The proportion classified as hypothyroidism-related was 8.63% among observations with recorded female sex and 6.16% among observations with recorded male sex.

The chi-square test indicated a statistically significant association (p = 0.0262), but Cramér's V was 0.0429, indicating a very small association in this sample.

### 4. Hormone measurements by recorded sex

Within the hypothyroidism-related group, the analyses did not detect statistically significant differences in TSH or TT4 distributions between the recorded sex groups after Holm adjustment. Both adjusted p-values were 1.0.

These results should not be interpreted as proof that the groups are equivalent.

## Figures

The analysis scripts generate four figures:

### Figure 1. TSH Distributions by Diagnostic Group

![TSH distributions by diagnosis](figures/fig1_tsh_by_diagnosis.png)

### Figure 2. Spearman Hormone Correlation Heatmap

![Hormone correlation heatmap](figures/fig2_hormone_correlations.png)

### Figure 3. Diagnostic Classification by Recorded Sex

![Diagnostic classification by recorded sex](figures/fig3_diagnosis_by_sex.png)

### Figure 4. Thyroid Hormone Measurements by Recorded Sex

![TSH and TT4 comparisons by recorded sex](figures/fig4_hormones_by_sex.png)

The figures are saved in the `figures/` directory.

## Project Structure

```text
hashimoto-thyroid-ds/
│
├── data/
│   ├── raw/
│   │   ├── allhypo.data
│   │   └── allhypo.names
│   └── processed/
│       └── thyroid_cleaned.csv
│
├── docs/
│   ├── cleaning_report.txt
│   ├── dataset_inspection.txt
│   ├── dataset_profile.txt
│   ├── hormone_correlations.txt
│   ├── hormones_by_sex.txt
│   ├── sex_diagnosis_analysis.txt
│   └── tsh_comparison.txt
│
├── figures/
│   ├── fig1_tsh_by_diagnosis.png
│   ├── fig2_hormone_correlations.png
│   ├── fig3_diagnosis_by_sex.png
│   └── fig4_hormones_by_sex.png
│
├── src/
│   ├── inspect_raw.py
│   ├── clean_data.py
│   ├── analyze_tsh.py
│   ├── analyze_hormone_correlations.py
│   ├── analyze_sex_diagnosis.py
│   ├── analyze_hormones_by_sex.py
│   └── plot_tsh.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Reproducibility

### Requirements

- Python 3.13
- pip

### 1. Clone the repository

```powershell
git clone https://github.com/leekenneth1667/hashimoto-thyroid-ds.git
cd hashimoto-thyroid-ds
```


### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Run the analysis

Run the scripts from the repository root in the following order:

```powershell
python src/inspect_raw.py
python src/clean_data.py
python src/analyze_tsh.py
python src/analyze_hormone_correlations.py
python src/analyze_sex_diagnosis.py
python src/analyze_hormones_by_sex.py
python src/plot_tsh.py
```

The scripts read the raw data from `data/raw/`, create the processed dataset in `data/processed/`, save reports in `docs/`, and generate figures in `figures/`.

## Limitations

- The dataset may not represent current populations due to the fact that it is historical.
- Hashimoto's thyroiditis cannot be confirmed using the diagnostic labels.
- The dataset does not include anti-TPO or anti-thyroglobulin antibody measurements.
- TT4 does not represent free T4, but rather total thyroxine.
- Clinical measurement units and reference intervals are not specified in the included dataset documentation.
- Sample size available for individual analyses is reduced due to missing measurements.
- The diagnostic groups are imbalanced, particularly the secondary hypothyroid group.
- The hormone correlations are descriptive, and may be influenced by differences between diagnostic groups.
- Causation cannot be established from the observational data.
- Comparisons should not be interpreted as diagnostic confirmations because diagnostic classifications may be related to the clinical measurements being analyzed.

## Dataset Citation and License

Quinlan, R. (1986). *Thyroid Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5D010

The UCI dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license. Users should retain appropriate attribution when redistributing or adapting the dataset.

## Project Status

The data inspection, cleaning, statistical analyses, and figure generation have all been completed and tested locally using Python 3.13.15.

This project is intended for educational and exploratory data science purposes. Its findings are not clinical recommendations or diagnostic guidance.

## Full Research Documentation

The complete research log includes the scientific background, detailed methodology, data-cleaning decisions, full statistical results, biological interpretation, limitations, references, and project development notes.

[View the Full Research Documentation (Google Docs)](https://docs.google.com/document/d/1uCgmvi0yJ8nQMYyREqbve_u81VmmAGmWwDkftexOKRQ/edit?usp=sharing)
**^ This will be temporarily unavailable**
