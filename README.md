# Adult Census Income Classification — SWYNEX Tech Final Project

**Author:** Farhan Baksh  
**Internship:** Data Science, SWYNEX Tech  
**Final task:** End-to-end documented data science project

**[Open the complete executed notebook](notebooks/final_income_classification.ipynb)** · [Data notes](data/README.md) · [Charts](visualizations/)

## Problem statement
Can demographic, educational, employment and financial attributes in the historical Adult Census Income dataset help predict whether recorded annual income exceeds $50,000? This educational binary classification project brings together data preparation (Task 1), exploratory analysis (Task 2), and evaluation of a baseline machine learning model (Task 3). It is not intended for real-world eligibility, lending or hiring decisions.

## Workflow

1. **Data preparation:** validate the cleaned CSV, inspect missing values and data types, standardize target labels and handle duplicates.
2. **EDA:** calculate descriptive statistics and explore income imbalance, education, age, hours worked, occupation, numerical correlation, capital gain and observed demographic differences.
3. **Model:** remove exact duplicates, split grouped records into train and test sets, scale numerical features and one-hot encode categorical features within a training-only pipeline.
4. **Evaluation:** compare a majority-class dummy classifier and logistic regression on the held-out set using accuracy, balanced accuracy, precision, recall, F1, ROC AUC and average precision. Inspect the confusion matrix, ROC curve and a limited subgroup diagnostic.
5. **Conclusions:** interpret results, limitations and next steps.

## Dataset and data preparation

- Source: [UCI Adult Census Income dataset](https://archive.ics.uci.edu/dataset/2/adult), Becker & Kohavi (1996), DOI `10.24432/C5XW20`.
- The included CSV is the unchanged Task 1 cleaned file: 48,842 records and 15 columns with no null values or `?` placeholders detected.
- Task 1 reported median/mode imputation and data-type correction. The original raw data is not included, so that original preprocessing is not independently reproduced here.
- Standardize four income-label spellings to two (`<=50K`, `>50K`); EDA retains all rows for continuity. Remove 53 exact duplicates before modeling, leaving 48,789 records.
- Exclude `fnlwgt` (survey weight), `education` (redundant with `education-num`), `race` and `sex` from predictor features. Excluding sensitive variables does not eliminate proxies or establish fairness.

## EDA: findings and implications

| Finding | Modeling or decision implication |
|---|---|
| 23.93% of records earn above $50K. | An accuracy-only benchmark is misleading; use a grouped stratified split and class-sensitive metrics. |
| Median age is 34 versus 43 in the lower- and higher-income classes. | Age may contain signal, but the distributions overlap and demographic fairness must be assessed. |
| Higher-income rates are 15.86% for HS-grad, 41.28% for Bachelors and 54.91% for Masters. | Education is a candidate feature; avoid redundant education representations. |
| Mean weekly hours are 38.84 versus 45.45, while both medians are 40. | Hours add possible signal but cannot distinguish classes by themselves. |
| Executive-managerial workers have a 47.78% higher-income rate versus 4.14% in other-service. | Encode occupations and avoid overinterpreting categories with low sample counts. |
| Education-num has the strongest linear target correlation among numerical features shown (r = 0.333). | Consider it as a predictor; correlation does not measure model feature importance. |
| 91.74% have zero capital gains. | Consider nonlinear transformations and validate whether capital-gain data is available at prediction time. |
| Historical higher-income rates differ by recorded sex. | Audit subgroup error rates and proxy effects; do not treat observed disparities as justification for discrimination. |

![Income distribution](visualizations/01_income_distribution.png)
![Income by education](visualizations/03_education_income.png)

## Baseline modeling and evaluation

The first fold of a stratified group split (seed 42) produces **39,031 training** and **9,758 test** cases. Identical predictor vectors remain together. Numerical standardization and one-hot encoding are fitted only on training records. Logistic regression is compared with a most-frequent-class baseline without hyperparameter tuning, oversampling or threshold tuning.

| Metric | Majority classifier | Logistic regression |
|---|---:|---:|
| Accuracy | 76.06% | 84.88% |
| Balanced accuracy | 50.00% | 75.76% |
| Precision | 0.00% | 73.13% |
| Recall | 0.00% | 58.26% |
| F1 | 0.000 | 0.649 |
| ROC AUC | 0.500 | 0.901 |
| Average precision | 0.239 | 0.754 |

Precision is undefined for the majority model (no positive predictions) and recorded as zero. All metrics are unweighted and come from a single held-out split.

![Baseline comparison](visualizations/09_model_comparison.png)
![Confusion matrix](visualizations/10_confusion_matrix.png)
![ROC curve](visualizations/11_roc_curve.png)

**Interpretation:** Logistic regression improves accuracy by 8.82 percentage points and reaches ROC AUC 0.901. But it misses 975 of 2,336 actual high-income test cases (41.74%), showing why accuracy alone is insufficient.

### Exploratory subgroup audit

| Recorded sex | Test records | Actual positives | Recall | False-positive rate |
|---|---:|---:|---:|---:|
| Female | 3,217 | 348 | 50.29% | 2.20% |
| Male | 6,541 | 1,988 | 59.66% | 9.60% |

This is a limited descriptive evaluation. Differences may reflect sample composition, class prevalence, proxies and other confounding factors; it does not establish fairness.

## Conclusions, limitations and next steps

The baseline demonstrates useful classification signal in this historical sample. The combined workflow shows how data preparation and EDA inform feature choices and evaluation. The model is a starting point, not a validated real-world decision system.

- **Historical and observational data:** relationships are not causal or representative of current populations.
- **Class imbalance:** recall remains modest. Compare class weighting, PR-AUC and threshold selection using validation data.
- **Model simplicity:** test nonlinear/tree-based models and interactions using training-set cross-validation.
- **Fairness:** expand audit to race and intersectional groups, and investigate proxy variables.
- **Inherited preprocessing:** full-dataset imputation in Task 1 may have leaked information; restart from raw data and fit imputation inside the training pipeline for a stricter benchmark.
- **Evaluation:** one grouped split, no external validation or population reweighting; assess uncertainty and generalization on independent data.
- **Feature availability:** determine whether capital gains and losses are known at prediction time; test a model without them to assess possible leakage.

## Project structure

```text
SWYNEX_Final_Income_Classification/
├── data/
│   ├── cleaned_adult.csv
│   └── README.md
├── notebooks/
│   └── final_income_classification.ipynb
├── visualizations/          # 11 exported EDA and evaluation charts
├── README.md
├── requirements.txt
└── .gitignore
```

## Run locally

Use Python 3.11 or later. From the repository root:

```bash
python -m pip install -r requirements.txt
jupyter notebook notebooks/final_income_classification.ipynb
```

Select **Run All**. All notebook results are embedded, and running the notebook regenerates the figures. Tested with Python 3.12.16, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0, Matplotlib 3.10.8. Results may vary slightly across environments.
