# SSRN Working Paper Draft
## Predicting U.S. Recessions with Machine Learning: A 65-Year Out-of-Sample Study

---

### Title (options — pick one)
1. **"Predicting U.S. Recessions with Machine Learning: A 65-Year Out-of-Sample Study"**
2. "Machine Learning vs. the Yield Curve: Recession Forecasting with 127 Macro Indicators"
3. "Beyond the Yield Curve: Ensemble Methods for U.S. Business Cycle Prediction"

---

### Abstract (~250 words)

We evaluate seven machine learning classifiers for predicting U.S. recessions
using the FRED-MD database of 127 monthly macroeconomic time series spanning
January 1959 to February 2026. After applying the FRED-MD stationarity
transformations and constructing 1-, 3-, 6-, 9-, and 12-month lag features,
models are trained and evaluated in a strict rolling out-of-sample framework
covering 637 months (January 1973 – January 2026) with no look-ahead bias.
The out-of-sample period encompasses seven complete NBER recession cycles,
including the 2001 dot-com bust, 2008 Global Financial Crisis, and brief
2020 COVID-19 recession.

Tree-based ensemble methods substantially outperform classical benchmarks.
XGBoost achieves an AUC of 0.980 and a Brier Skill Score of 0.715 against the
climatological baseline; LightGBM achieves AUC 0.977 and BSS 0.709 — compared
to BSS 0.197 for a yield curve logit and 0.045 for the Sahm Rule. Random Forest
attains an AUC of 0.980 at the nowcast horizon (h = 0) and retains an AUC of
0.909 at a 12-month forecast horizon — well above the yield curve's
contemporaneous AUC of 0.763. All seven ML models are rated well-calibrated
(positive Brier Skill Score), with ensemble methods producing probability
forecasts that are actionable for portfolio construction and risk management.

SHAP value analysis reveals that yield curve spreads (AAA–Fed Funds,
10-year Treasury–Fed Funds) and manufacturing labour market variables
(average weekly hours, manufacturing employment) are the dominant recession
signals — consistent with the theoretical frameworks of Estrella and Mishkin
(1998) and Stock and Watson (1989), but generalised across a much richer
feature set. Multi-horizon results show that predictive power degrades
gracefully with horizon, falling from AUC 0.979 at h = 0 to 0.909 at
h = 12, suggesting genuine leading-indicator content rather than
coincident measurement.

**Keywords:** recession forecasting, business cycles, machine learning,
FRED-MD, yield curve, SHAP, Brier score, random forest, XGBoost, LightGBM

**JEL codes:** C53, E32, E37, G17

---

### 1. Introduction

Forecasting business cycle turning points — particularly the onset of
recessions — is one of the most consequential and contested problems in
applied macroeconomics. Accurate advance warning benefits monetary
policymakers, corporate strategists, and portfolio managers alike.
The seminal work of Estrella and Mishkin (1998) established that the
slope of the Treasury yield curve carries significant predictive power
for U.S. recessions, a finding replicated extensively in the subsequent
literature. Yet the yield curve failed to signal three of the last four
U.S. recessions (2001, 2008, 2020) with meaningful advance warning,
motivating the search for richer information sets and more flexible
estimation methods.

Recent advances in machine learning offer tools well-suited to this task:
they can extract non-linear interactions from high-dimensional feature
sets, are robust to irrelevant predictors through regularisation or
ensemble averaging, and produce calibrated probability forecasts. Ng (2014)
demonstrated that boosting methods with interest rate and employment
features outperform classical probit models. We build on this literature
by (i) using the full FRED-MD database of 127 macro series, (ii) extending
the sample to 2026 using the March 2026 data vintage, (iii) comparing
seven ML architectures in a unified rolling OOS framework, and
(iv) applying SHAP values to interpret model decisions at both the
aggregate and individual-observation level.

---

### 2. Data

#### 2.1 FRED-MD
The primary dataset is the FRED-MD monthly database (McCracken and Ng,
2015), March 2026 vintage. It contains 127 macroeconomic time series
organised in eight categories: output and income, labour market, housing,
consumption/orders/inventories, money and credit, interest and exchange
rates, prices, and stock market. The sample covers January 1959 to
February 2026 (806 months).

Following the FRED-MD appendix, each series is transformed to approximate
stationarity: levels (code 1), first differences (2), second differences (3),
log levels (4), first differences of logs (5), second differences of logs (6),
and first differences of percentage changes (7). After applying 1-, 3-,
6-, 9-, and 12-month lags to each of the 127 transformed series and
dropping the initial observations required for lag construction, the
effective sample is March 1960 – January 2026 with **696 features**.

#### 2.2 Recession Labels
Binary recession labels (1 = recession, 0 = expansion) are derived from
the NBER Business Cycle Dating Committee's chronology of U.S. business
cycle peaks and troughs, sourced directly from the NBER website. The
out-of-sample period (1973–2026) contains 81 recession months across
seven episodes, representing a base rate of approximately 12.7%.

---

### 3. Methodology

#### 3.1 Models
We evaluate seven classifiers:

- **Logistic Regression** (unpenalised, L1, L2 regularisation)
- **Decision Tree** (CART)
- **Random Forest** (Breiman, 2001)
- **XGBoost** (Chen and Guestrin, 2016)
- **LightGBM** (Ke et al., 2017)

#### 3.2 Cross-Validation and Out-of-Sample Design
Hyperparameters are tuned via 3-fold time-series cross-validation on the
1960–1972 training period (153 months). Out-of-sample evaluation covers
January 1973 – January 2026 (637 months) using a rolling window of 150
months: at each month *t*, the model is fitted on months *t–149* through
*t–1* and produces a probability forecast for month *t*. This design
eliminates any look-ahead bias and mimics real-time forecasting.

#### 3.3 Evaluation Metrics
- **AUC** (Area Under the ROC Curve): discriminatory ability
- **Brier Score**: mean squared error of probability forecasts
- **Brier Skill Score (BSS)** = 1 − BS/BS_ref: improvement over the
  climatological baseline (always forecasting the 12.7% base rate)
- **MCC** (Matthews Correlation Coefficient): robust to class imbalance

#### 3.4 Benchmarks
Three classical benchmarks are constructed:
1. **Yield curve logit**: probit model using the 10-year Treasury minus
   Fed Funds rate spread at a 3-month lag (Estrella and Mishkin, 1998)
2. **BAA–AAA credit spread logit**: logistic regression on the investment-
   grade corporate credit spread
3. **Sahm Rule**: indicator triggered when the 3-month average unemployment
   rate rises ≥ 0.5 pp above its 12-month low (Sahm, 2019), calibrated
   via logistic regression

#### 3.5 Interpretability (SHAP)
SHAP TreeExplainer values are computed for the three tree-based models
(RF, XGB, LGBM) to identify (i) the global leading indicators across the
full OOS period and (ii) the feature contributions for the onset of
specific recession episodes.

---

### 4. Results

#### 4.1 Out-of-Sample Performance

**Table 1: Out-of-Sample Performance (January 1973 – January 2026, N = 637)**

| Model | AUC | Brier Score | BSS | Accuracy | MCC |
|---|---|---|---|---|---|
| XGBoost | **0.9804** | 0.0317 | **0.715** | 96.1% | 0.824 |
| LightGBM | 0.9770 | 0.0323 | 0.709 | 95.8% | 0.804 |
| Random Forest | 0.9799 | 0.0390 | 0.649 | 94.8% | 0.759 |
| Logistic Reg. | 0.8965 | 0.0739 | 0.334 | 90.6% | 0.571 |
| Logistic Reg. (L2) | 0.8961 | 0.0741 | 0.333 | 90.6% | 0.571 |
| Logistic Reg. (L1) | 0.8904 | 0.0757 | 0.318 | 89.0% | 0.495 |
| Decision Tree | 0.8418 | 0.0839 | 0.244 | 91.4% | 0.638 |
| *Yield Curve Logit* | *0.763* | *0.0891* | *0.197* | — | — |
| *BAA–AAA Spread* | *0.762* | *0.0836* | *0.247* | — | — |
| *Sahm Rule* | *0.882* | *0.1060* | *0.045* | — | — |

*Note: BSS = 1 − BS/BS_ref where BS_ref = 0.1110 (climatological base rate 12.7%).
MCC computed at 0.5 probability threshold.*

XGBoost and LightGBM achieve Brier Skill Scores of 0.715 and 0.709
respectively, reducing mean squared forecast error by over 71% relative to the
naive climatological benchmark. All seven ML models are rated well-calibrated
(BSS > 0), with ensemble methods producing substantially better probability
forecasts than linear models. The yield curve logit achieves BSS = 0.197;
the Sahm Rule (a coincident rather than leading indicator) achieves
BSS = 0.045 despite its high raw AUC of 0.882 — consistent with its design
as a recession *detector* rather than an advance *predictor*.

#### 4.2 Multi-Horizon Forecasting

Random Forest AUC declines gracefully from 0.979 at h = 0 to 0.963 (h = 3),
0.947 (h = 6), and 0.909 (h = 12). The 12-month-ahead AUC of 0.909
remains substantially above the yield curve's contemporaneous AUC of 0.763,
suggesting that the 696-feature model contains genuine advance information
not captured by the yield curve alone.

#### 4.3 Leading Indicators (SHAP)

The top consensus features across all seven models are yield spread
variables: the AAA–Fed Funds spread (6/7 models), the 1-year Treasury–
Fed Funds spread (6/7), the 10-year Treasury–Fed Funds spread (5/7), and
the BAA–Fed Funds spread (5/7). Manufacturing labour market indicators
(average weekly hours: 4/7 models; manufacturing employment: 4/7) and
total nonfarm payrolls (3/7) round out the consensus list.

This result — that yield curve and employment dynamics are the dominant
recession signals even in a 696-feature space — provides strong external
validation of both the models and the broader literature.

---

### 5. Conclusion

We show that tree-based ensemble methods applied to the full FRED-MD
feature set substantially outperform classical single-indicator benchmarks
for U.S. recession forecasting across a 53-year rolling out-of-sample
period. XGBoost and LightGBM reduce mean squared forecast error by 71%
relative to the naïve baseline and maintain strong discriminatory ability
12 months ahead of recession onset. SHAP analysis confirms that the
models have learned economically interpretable signals — yield spreads and
labour market dynamics — consistent with decades of prior research, while
integrating them more effectively through non-linear ensemble aggregation.

The code, data pipeline, and all results are available in the accompanying
GitHub repository, fully reproducible from a single command with automatic
FRED-MD and NBER data updates.

---

### References

Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.

Chen, T. and C. Guestrin (2016). XGBoost: A Scalable Tree Boosting System.
*KDD 2016*.

Estrella, A. and F. S. Mishkin (1998). Predicting U.S. Recessions: Financial
Variables as Leading Indicators. *Review of Economics and Statistics*, 80(1),
45–61.

Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision
Tree. *NeurIPS 2017*.

Lundberg, S. M. and S. Lee (2017). A Unified Approach to Interpreting Model
Predictions. *NeurIPS 2017*.

McCracken, M. and S. Ng (2015). FRED-MD: A Monthly Database for Macroeconomic
Research. *Working Paper*, Federal Reserve Bank of St. Louis.

Ng, S. (2014). Viewpoint: Boosting Recessions. *Canadian Journal of Economics*,
47(1), 1–34.

Sahm, C. (2019). Direct Stimulus Payments to Individuals. *Brookings*.

Stock, J. H. and M. W. Watson (1989). New Indexes of Coincident and Leading
Economic Indicators. *NBER Macroeconomics Annual*, 4, 351–394.
