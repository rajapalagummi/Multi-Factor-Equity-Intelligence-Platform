# Multi-Factor Equity Intelligence Platform

> Factor research on 100 large-cap US stocks: Value, Momentum and Quality scores, HMM market regimes, and a 10-year walk-forward momentum backtest with A/B testing, IC analysis and multiple-comparison-corrected hypothesis tests. Served through FastAPI and scheduled with an Airflow DAG.

---

## Problem

Factor investing promises that simple, explainable signals (cheapness, recent winners, profitable companies) earn returns beyond the market. Most retail and portfolio-project versions of that claim never survive contact with a proper test: scores computed with today's fundamentals are applied to past prices, performance is shown without a benchmark or transaction costs, and dozens of p-values are reported without correcting for how many were tried.

## Approach

**Why common approaches fall short.** A backtest that uses information not available at the time (look-ahead), ignores costs, or compares a strategy against nothing will almost always look good. Testing whether the top quartile of a factor differs from the bottom quartile *of the same factor* is circular. And with enough tests, some will cross p < 0.05 by chance.

**What this project set out to find.** Whether a 12-1 month momentum signal, built only from prices available at each rebalance date, adds value over an equal-weight portfolio of the same stocks from 2016 to 2025 after costs — measured three ways (returns and Sharpe, rank IC, quintile spread) and judged with corrected significance tests and an explicit power check. Value and Quality are computed from current fundamentals only, so they are reported as a live snapshot and are not backtested.

## Solution

- **Universe and data** — 100 large-cap US stocks across 10 sectors, daily prices from Yahoo Finance (yfinance) 2015-01-01 to 2025-12-31; 95 returned data (ATVI and PXD are delisted; AVB, EA and EQR failed to download). Today's constituents only, so results carry survivorship bias.
- **Factors** — Value: P/B, P/E, P/S, EV/EBITDA (lower is cheaper). Momentum: 12-month return skipping the latest month (Jegadeesh–Titman 12-1). Quality: ROE, gross and operating margins, low debt-to-equity, and earnings stability (negative coefficient of variation of annual net income). Each is winsorized and cross-sectionally z-scored.
- **Regimes** — 3-state Gaussian HMM on SPY daily return, volume and 21-day realized volatility, labelled bull/bear/neutral by mean return.
- **Walk-forward backtest** — 119 monthly rebalances from January 2016. At each month end, stocks are ranked on momentum using prices up to that date only; the top quintile (equal weight) is the treatment, all stocks equal-weighted is the control, and top minus bottom quintile is the long-short. 10 bps cost per unit of turnover. Metrics: annualized return and volatility, Sharpe (2% risk-free), max drawdown, Calmar.
- **A/B test** — Welch t-test on 40 quarterly Sharpe ratios per arm, with a power analysis (effect size 0.3 needs 175 quarters per arm), plus a paired t-test on monthly excess returns.
- **Signal diagnostics** — monthly Spearman IC between momentum and next-month return, IC decay from 1 to 63 trading days, month-over-month rank autocorrelation and half-life, top-quintile turnover.
- **Hypothesis tests** — Welch t, Mann-Whitney U and KS for three comparisons (Q5 vs Q1 next-month return, top quintile vs equal weight, momentum IC in bull vs bear regimes), bootstrap 95% CIs, Bonferroni and Benjamini-Hochberg FDR corrections.
- **Tracking and serving** — MLflow logs each backtest run; FastAPI serves health, regime, factor scores, backtest metrics and the A/B result; an Airflow DAG runs ingest → regime and factors → data quality check → API cache refresh.

## Outcome

### Backtest, January 2016 – December 2025 (95 stocks, 119 monthly rebalances)

| Strategy | Annual return | Volatility | Sharpe | Max drawdown | Calmar |
|---|---|---|---|---|---|
| Momentum top quintile | 22.8% | 20.9% | 0.99 | −29.3% | 0.78 |
| Equal-weight universe | 17.4% | 17.6% | 0.89 | −36.7% | 0.47 |
| Momentum long-short (Q5 − Q1) | 0.1% | 23.1% | 0.03 | −40.8% | 0.00 |

### Is the difference real?

| Test | Result |
|---|---|
| Paired monthly excess return (top quintile − equal weight) | +0.40% per month, t = 1.55, p = 0.124 |
| Welch t-test on quarterly Sharpe (40 vs 40) | t = −0.39, p = 0.695; underpowered (175 per arm needed) |
| Mean monthly IC | −0.005, t = −0.21, positive in 51% of months |
| Q5 − Q1 next-month return spread | +0.21% per month, t = 0.38, p = 0.707 |
| 9 two-sample tests after Bonferroni and FDR | 0 significant |

- The top-momentum portfolio beat equal weight by about 5 percentage points a year with a higher Sharpe and a shallower drawdown, but none of the tests can distinguish that from chance.
- The signal itself has no predictive ranking power in this universe and period: IC is indistinguishable from zero and quintile returns are not monotonic (Q1 1.65%, Q2 1.33%, Q3 1.21%, Q4 1.02%, Q5 1.86% per month). The outperformance is consistent with concentration in a few large winners rather than a reliable factor premium.
- The bull-vs-bear IC comparison has only 4 bear-regime months, so it is uninformative.
- Momentum scores are persistent: month-over-month rank autocorrelation 0.89, half-life 3.75 months, and about 22% of the top quintile changes each month.

### Pipeline

The Airflow DAG was run once end to end with `airflow dags test` inside the `apache/airflow:2.8.0-python3.11` image: all 5 tasks succeeded on 50 tickers (log in `results/airflow_dags_test.log`). S3 and Snowflake loaders run only when credentials are configured; they were not part of this run's results (the Snowflake trial used during development has expired).

## Visualizations

### Growth of $1
![Cumulative returns](images/backtest_cumulative_returns.png)

### Drawdown
![Drawdown](images/backtest_drawdown.png)

### Monthly IC
![IC series](images/backtest_ic_series.png)

### Quarterly Sharpe A/B
![Quarterly Sharpe](images/backtest_quarterly_sharpe.png)

### Momentum Quintile Returns
![Quintile returns](images/eda_quantile_return_analysis.png)

### IC Decay
![IC decay](images/factor_ic_decay.png)

### Rank Autocorrelation and Half-Life
![Autocorrelation](images/factor_autocorrelation.png)
![Half-life](images/factor_half_life.png)

### Hypothesis Tests
![p-values](images/hypothesis_test_pvalues.png)
![Bootstrap CIs](images/bootstrap_confidence_intervals.png)

### Live Snapshot (demo mode, 10 stocks)
![Regime probabilities](images/regime_probability_timeseries.png)
![Factor distributions](images/factor_distributions.png)
![Factor correlation](images/factor_correlation_heatmap.png)

## Architecture

```mermaid
flowchart TD
    Y([Yahoo Finance<br/>prices · fundamentals · income statements]) --> I[Ingestion<br/>pipelines/ingest.py]
    I --> R[(data/raw CSV)]
    I -. credentials only .-> C[(S3 · Snowflake)]
    R --> F[Factors<br/>Value · Momentum · Quality]
    S([SPY]) --> H[HMM regimes]
    R --> B[Walk-forward backtest<br/>monthly · 10 bps]
    B --> T[A/B tests · IC · quintiles<br/>decay · corrected hypothesis tests]
    H --> T
    B --> M[MLflow]
    T --> O[(results/backtest_results.json)]
    F --> L[(latest_results.json)]
    O --> L
    L --> A[FastAPI]
    D[Airflow DAG<br/>weekdays 11:30 UTC] --> I
```

## Stack

| Component | Technology |
|---|---|
| Data | yfinance, pandas, NumPy |
| Factors and regimes | SciPy, hmmlearn |
| Backtest and statistics | pandas, SciPy |
| Tracking | MLflow (SQLite) |
| Serving | FastAPI, Uvicorn |
| Orchestration | Airflow 2.8 (Docker) |
| Visualization | Plotly, Kaleido |
| Testing | pytest (21 tests) |

## Setup

```bash
python3 -m venv ~/.venvs/quantedge
source ~/.venvs/quantedge/bin/activate
pip install -r requirements.txt
python -m pytest tests -q
export MLFLOW_TRACKING_URI=sqlite:///mlruns.db
python main.py --mode backtest
python main.py --mode demo
python main.py --mode api
```

`--mode backtest` downloads about 11 years of prices on first run (cached to `data/raw/`) and writes `results/backtest_results.json` and the charts. `--mode demo` scores 10 stocks on current data. Cloud loaders need `pip install -r requirements-cloud.txt` and credentials in `.env`.

Airflow check:

```bash
docker run --rm -v "$PWD":/opt/quantedge -v "$PWD/dags":/opt/airflow/dags apache/airflow:2.8.0-python3.11 \
  bash -c "pip install -q yfinance hmmlearn python-dotenv scipy && airflow db migrate && airflow dags test quantedge_daily_pipeline 2026-12-08"
```

On macOS, avoid `http://localhost:5000` for MLflow: AirPlay Receiver uses that port.

## License

MIT — see [LICENSE](LICENSE).
