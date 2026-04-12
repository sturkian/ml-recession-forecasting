# Predicting U.S. Recessions with Machine Learning
### A 65-Year Rolling Out-of-Sample Study using FRED-MD

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Seven machine learning classifiers are trained on the full **FRED-MD** database of 127 monthly macroeconomic time series (January 1959 – February 2026) and evaluated in a strict **rolling out-of-sample framework** covering **637 months (January 1973 – January 2026)**. Tree-based ensemble methods substantially outperform classical benchmarks, with XGBoost and LightGBM achieving Brier Skill Scores of **~0.71** — reducing forecast error by 71% relative to the naive climatological baseline.

---

## Key Results

### Out-of-Sample Performance (Jan 1973 – Jan 2026)

| Model | AUC | Brier Score | Brier Skill Score | Accuracy | MCC |
|---|---|---|---|---|---|
| **XGBoost** | **0.9804** | 0.0317 | **0.715** | 96.1% | 0.824 |
| **LightGBM** | 0.9770 | 0.0323 | **0.709** | 95.8% | 0.804 |
| **Random Forest** | 0.9799 | 0.0390 | 0.649 | 94.8% | 0.759 |
| Logistic Reg. | 0.8965 | 0.0739 | 0.334 | 90.6% | 0.571 |
| Logistic Reg. (L2) | 0.8961 | 0.0741 | 0.333 | 90.6% | 0.571 |
| Logistic Reg. (L1) | 0.8904 | 0.0757 | 0.318 | 89.0% | 0.495 |
| Decision Tree | 0.8418 | 0.0839 | 0.244 | 91.4% | 0.638 |
| *Yield Curve Logit* | *0.763* | *0.0891* | *~0.197* | — | — |
| *BAA–AAA Spread* | *0.762* | *0.0836* | *~0.247* | — | — |
| *Sahm Rule* | *0.882* | *0.1060* | *~0.045* | — | — |

> Climatological base rate: **12.7%** (81 recession months across 7 episodes in the OOS period). BS_ref = 0.1110.
> Full metrics in [`model_performance_summary.csv`](model_performance_summary.csv).

### Multi-Horizon Forecasting (Random Forest)

| Horizon | AUC |
|---|---|
| h = 0 (nowcast) | **0.979** |
| h = 3 months | 0.963 |
| h = 6 months | 0.947 |
| h = 12 months | **0.909** |

The 12-month-ahead AUC of **0.909** substantially exceeds the yield curve's contemporaneous AUC of 0.763 — demonstrating genuine leading-indicator content rather than coincident measurement.

### Top Consensus Predictors (SHAP)

| Feature | Description | Models (of 7) |
|---|---|---|
| AAAFFM | AAA bond rate – Fed Funds spread | 6/7 |
| T1YFFM | 1-year Treasury – Fed Funds spread | 6/7 |
| T10YFFM | 10-year Treasury – Fed Funds spread | 5/7 |
| BAAFFM | BAA bond rate – Fed Funds spread | 5/7 |
| AWHMAN | Avg. weekly hours, manufacturing | 4/7 |
| MANEMP | Manufacturing employment | 4/7 |

---

## Methodology

### Data
- **FRED-MD** (McCracken & Ng, 2015) — March 2026 vintage, 127 series, Jan 1959 – Feb 2026
- Stationarity transformations per FRED-MD appendix (codes 1–7)
- **1-, 3-, 6-, 9-, 12-month lags** applied to each transformed series → **696 features**
- **NBER recession labels** sourced live from nber.org (10 recession episodes total; 7 in OOS period)

### Rolling Out-of-Sample Design
- **Training window**: 150 months (rolling)
- **OOS period**: January 1973 – January 2026 (637 months)
- **No look-ahead bias**: at each month *t*, model fitted on *t–149* through *t–1* only
- **Hyperparameter tuning**: 3-fold TimeSeriesSplit CV on 1960–1972 initial training period

### Models
1. Logistic Regression (unpenalised, L1, L2)
2. Decision Tree (CART)
3. Random Forest (Breiman, 2001)
4. XGBoost (Chen & Guestrin, 2016)
5. LightGBM (Ke et al., 2017)

### Classical Benchmarks
1. **Yield curve logit** — 10yr Treasury minus Fed Funds (Estrella & Mishkin, 1998)
2. **BAA–AAA credit spread logit** — investment-grade corporate spread
3. **Sahm Rule** — calibrated via logistic regression (Sahm, 2019)

### Interpretability
SHAP `TreeExplainer` values computed for RF, XGB, LGBM:
- Global feature importance over the full OOS period
- Episode-level waterfall charts (e.g., COVID-19 onset, Feb 2020)

---

## Notebooks

| Notebook | Description |
|---|---|
| [`Part1.ipynb`](Part1.ipynb) | **Data & Problem Setup** — recession forecasting literature, FRED-MD dataset overview, NBER chronology, benchmark indicator analysis |
| [`Part2.ipynb`](Part2.ipynb) | **Feature Engineering Pipeline** — FRED-MD stationarity transformations (codes 1–7), 5-lag panel construction, 696-feature output |
| [`Part3.ipynb`](Part3.ipynb) | **Models, Evaluation & Interpretation** — 7 classifiers, rolling OOS evaluation, multi-horizon forecasting, SHAP, calibration, advance-warning analysis |

## Repository Structure

```
.
├── Part1.ipynb                     # Data & Problem Setup
├── Part2.ipynb                     # Feature Engineering Pipeline
├── Part3.ipynb                     # Models, Evaluation & Interpretation
├── dashboard.py                    # Streamlit recession probability dashboard
├── regimeplot.py                   # Custom plotting utility with NBER recession shading
├── SSRN_draft.md / .docx           # Working paper draft
├── requirements.txt                # Python dependencies
├── advance_warning.png             # Advance-warning figure (2001, 2008, 2020)
├── model_performance_summary.csv   # Full AUC/BS/BSS/MCC table
└── data/
    ├── macro_raw.csv               # FRED-MD March 2026 vintage (127 series)
    ├── macro_processed.csv         # Transformed + lagged features (696 cols)
    ├── recession_dates.csv         # NBER binary recession labels (Jan 1959–Feb 2026)
    └── sp500.csv                   # S&P 500 monthly closing prices
```

**Output files** (generated by running notebooks):
```
├── feature_importance_*.png        # Top-20 feature importance per model
├── feature_importance_aggregated.png  # Cross-model consensus importance
├── calibration_bss.png             # Brier Skill Score bar chart
├── calibration_reliability.png     # Reliability diagram
├── horizon_forecasting.png         # AUC vs forecast horizon (h=0,3,6,12)
├── shap_summary_RF/XGB/LGBM.png    # SHAP beeswarm summary plots
└── shap_waterfall_RF/XGB/LGBM.png  # SHAP waterfall for Feb 2020 (COVID onset)
```

---

## Setup and Reproduction

### Requirements
```bash
pip install -r requirements.txt
```

### Running the Analysis
Execute the notebooks in order:
```bash
# Part 1: Data & Problem Setup (optional — no outputs required downstream)
jupyter nbconvert --to notebook --execute --inplace Part1.ipynb

# Part 2: Feature Engineering Pipeline (~2 min)
jupyter nbconvert --to notebook --execute --inplace Part2.ipynb

# Part 3: Models, Evaluation & Interpretation (~20–40 min)
jupyter nbconvert --to notebook --execute --inplace Part3.ipynb
```

### Launching the Dashboard
```bash
streamlit run dashboard.py
```
Opens at `http://localhost:8501` — shows live recession probability gauges for h=0, 3, 6, 12 months ahead with ensemble confidence intervals.

Or open any notebook interactively in JupyterLab / Jupyter Notebook.

---

## References

Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.

Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD 2016*.

Estrella, A. & Mishkin, F. S. (1998). Predicting U.S. Recessions: Financial Variables as Leading Indicators. *Review of Economics and Statistics*, 80(1), 45–61.

Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS 2017*.

Lundberg, S. M. & Lee, S. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS 2017*.

McCracken, M. & Ng, S. (2015). FRED-MD: A Monthly Database for Macroeconomic Research. *Federal Reserve Bank of St. Louis Working Paper*.

Ng, S. (2014). Viewpoint: Boosting Recessions. *Canadian Journal of Economics*, 47(1), 1–34.

Sahm, C. (2019). Direct Stimulus Payments to Individuals. *Brookings Institution*.

Stock, J. H. & Watson, M. W. (1989). New Indexes of Coincident and Leading Economic Indicators. *NBER Macroeconomics Annual*, 4, 351–394.

---

## Working Paper

A full write-up is available in [`SSRN_draft.md`](SSRN_draft.md) and [`SSRN_draft.docx`](SSRN_draft.docx).

**JEL codes:** C53, E32, E37, G17  
**Keywords:** recession forecasting, business cycles, machine learning, FRED-MD, yield curve, SHAP, Brier score, random forest, XGBoost, LightGBM

---

## Author

**Shahpour Turkian** — Independent Researcher  
shahpour.turkian@alumni.utoronto.ca

## Acknowledgement

This project was developed as an extension of Module 5 from  
*"Python and Machine Learning for Asset Management"* by **Prof. John Mulvey**  
(Princeton University / Coursera). The original course framework provided the  
foundation; all enhancements, data updates, and analytical extensions are the  
author's own work.
