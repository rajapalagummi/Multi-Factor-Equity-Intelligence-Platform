import logging
import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass, field
import mlflow

logger = logging.getLogger(__name__)

LOOKBACK_DAYS = 252
SKIP_DAYS = 21
TOP_QUANTILE = 0.2
TRANSACTION_COST = 0.001
DECAY_HORIZONS = [1, 5, 10, 21, 63]
RISK_FREE_RATE_ANNUAL = 0.02


@dataclass
class BacktestResult:
    strategy: str
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    calmar_ratio: float
    win_rate: float
    quarterly_sharpes: list = field(default_factory=list)
    ic_series: list = field(default_factory=list)
    factor_decay: dict = field(default_factory=dict)
    n_periods: int = 0


def power_analysis(effect_size: float = 0.3, alpha: float = 0.05,
                   power: float = 0.8) -> int:
    """
    Compute minimum sample size for t-test.
    Effect size of 0.3 (small-medium) is conservative for Sharpe comparison.
    """
    from scipy.stats import norm
    z_alpha = norm.ppf(1 - alpha / 2)
    z_beta = norm.ppf(power)
    n = int(np.ceil(2 * ((z_alpha + z_beta) / effect_size) ** 2))
    return n


def compute_sharpe(returns: pd.Series, rf_daily: float = None) -> float:
    if rf_daily is None:
        rf_daily = RISK_FREE_RATE_ANNUAL / 252
    excess = returns - rf_daily
    if excess.std() < 1e-8:
        mean = excess.mean()
        if mean > 1e-12:
            return float(np.sqrt(252) * mean / 1e-8)
        elif mean < -1e-12:
            return float(np.sqrt(252) * mean / 1e-8)
        return 0.0
    return float(np.sqrt(252) * excess.mean() / excess.std())


def compute_max_drawdown(returns: pd.Series) -> float:
    cumulative = (1 + returns).cumprod()
    rolling_max = cumulative.cummax()
    drawdown = (cumulative - rolling_max) / rolling_max
    return float(drawdown.min())


def momentum_scores(prices: pd.DataFrame, loc: int) -> pd.Series:
    if loc < LOOKBACK_DAYS:
        return pd.Series(dtype=float)
    now = prices.iloc[loc]
    past = prices.iloc[loc - LOOKBACK_DAYS]
    skip = prices.iloc[loc - SKIP_DAYS]
    scores = skip / past - 1
    return scores[now.notna()].dropna()


def month_end_locs(prices: pd.DataFrame, start: str) -> list:
    dates = prices.index[prices.index >= pd.Timestamp(start)]
    month_ends = dates.to_series().groupby(dates.to_period("M")).max()
    return [prices.index.get_loc(d) for d in month_ends]


def turnover(prev: pd.Series, new: pd.Series) -> float:
    if prev is None:
        return float(new.abs().sum())
    return float(new.sub(prev, fill_value=0).abs().sum())


def quarterly_sharpe_series(daily: pd.Series) -> list:
    return [compute_sharpe(q) for _, q in daily.groupby(daily.index.to_period("Q")) if len(q) > 20]


def summarize(name: str, daily: pd.Series, ic_values: list = None) -> BacktestResult:
    total = float((1 + daily).prod() - 1)
    n_years = len(daily) / 252
    ann = float((1 + total) ** (1 / n_years) - 1)
    max_dd = compute_max_drawdown(daily)
    return BacktestResult(
        strategy=name,
        total_return=total,
        annualized_return=ann,
        annualized_volatility=float(daily.std() * np.sqrt(252)),
        sharpe_ratio=compute_sharpe(daily),
        max_drawdown=max_dd,
        calmar_ratio=ann / abs(max_dd) if abs(max_dd) > 1e-8 else 0.0,
        win_rate=float((daily > 0).mean()),
        quarterly_sharpes=quarterly_sharpe_series(daily),
        ic_series=ic_values or [],
        n_periods=len(daily),
    )


def run_walkforward_backtest(prices: pd.DataFrame, start: str, end: str,
                              experiment_name: str = "quantedge_backtest") -> dict:
    prices = prices.loc[:pd.Timestamp(end)]
    returns = prices.pct_change(fill_method=None)
    locs = month_end_locs(prices, start)

    legs = {"momentum_top": [], "equal_weight": [], "momentum_bottom": []}
    prev = {"momentum_top": None, "equal_weight": None}
    ic_rows, quintile_rows, decay_rows, turnovers = [], [], [], []

    for loc, next_loc in zip(locs[:-1], locs[1:]):
        scores = momentum_scores(prices, loc)
        if len(scores) < 20:
            continue
        k = max(1, int(round(len(scores) * TOP_QUANTILE)))
        ranked = scores.sort_values()
        members = {
            "momentum_top": ranked.index[-k:],
            "equal_weight": ranked.index,
            "momentum_bottom": ranked.index[:k],
        }
        window = returns.iloc[loc + 1:next_loc + 1]
        for leg, tickers in members.items():
            daily = window[tickers].mean(axis=1).fillna(0.0)
            if leg in prev:
                weights = pd.Series(1 / len(tickers), index=tickers)
                cost = TRANSACTION_COST * turnover(prev[leg], weights)
                daily.iloc[0] -= cost
                if leg == "momentum_top" and prev[leg] is not None:
                    turnovers.append(turnover(prev[leg], weights) / 2)
                prev[leg] = weights
            legs[leg].append(daily)

        date = prices.index[loc]
        fwd = prices.iloc[next_loc][scores.index] / prices.iloc[loc][scores.index] - 1
        valid = fwd.dropna()
        ic, _ = stats.spearmanr(scores[valid.index], valid)
        ic_rows.append({"date": date, "ic": float(ic)})
        quint = pd.qcut(scores[valid.index], 5, labels=[f"Q{i}" for i in range(1, 6)])
        for q, r in valid.groupby(quint, observed=True).mean().items():
            quintile_rows.append({"date": date, "quintile": q, "fwd_return": float(r)})
        for h in DECAY_HORIZONS:
            if loc + h < len(prices):
                fwd_h = (prices.iloc[loc + h][scores.index] / prices.iloc[loc][scores.index] - 1).dropna()
                ic_h, _ = stats.spearmanr(scores[fwd_h.index], fwd_h)
                decay_rows.append({"date": date, "horizon": h, "ic": float(ic_h)})

    daily = {leg: pd.concat(parts) for leg, parts in legs.items()}
    daily["long_short"] = daily["momentum_top"] - daily["momentum_bottom"]
    ic = pd.DataFrame(ic_rows).set_index("date")["ic"]
    quintiles = pd.DataFrame(quintile_rows).pivot(index="date", columns="quintile", values="fwd_return")
    decay = pd.DataFrame(decay_rows).groupby("horizon")["ic"].agg(["mean", "std", "count"])

    treatment = summarize("momentum_top_quintile", daily["momentum_top"], ic.tolist())
    control = summarize("equal_weight_universe", daily["equal_weight"])
    long_short = summarize("momentum_long_short", daily["long_short"])
    ab = ab_test_strategies(treatment, control)

    monthly = {k: (1 + v).groupby(v.index.to_period("M")).prod() - 1 for k, v in daily.items()}
    diff = monthly["momentum_top"] - monthly["equal_weight"]
    t_diff, p_diff = stats.ttest_1samp(diff, 0.0)
    spread = quintiles["Q5"] - quintiles["Q1"]
    t_spread, p_spread = stats.ttest_1samp(spread.dropna(), 0.0)

    mlflow.set_experiment(experiment_name)
    for result in (treatment, control, long_short):
        with mlflow.start_run(run_name=result.strategy):
            mlflow.log_params({"start": start, "end": end, "lookback_days": LOOKBACK_DAYS,
                               "skip_days": SKIP_DAYS, "top_quantile": TOP_QUANTILE,
                               "transaction_cost": TRANSACTION_COST, "rebalance": "monthly"})
            mlflow.log_metrics({"sharpe_ratio": result.sharpe_ratio,
                                "annualized_return": result.annualized_return,
                                "annualized_volatility": result.annualized_volatility,
                                "max_drawdown": result.max_drawdown,
                                "calmar_ratio": result.calmar_ratio})

    logger.info(f"Backtest {start} to {end}: momentum Sharpe={treatment.sharpe_ratio:.3f}, "
                f"equal-weight Sharpe={control.sharpe_ratio:.3f}, mean IC={ic.mean():.4f}")

    return {
        "treatment": treatment,
        "control": control,
        "long_short": long_short,
        "ab_test": ab,
        "paired_monthly": {"mean_excess": float(diff.mean()), "t_stat": float(t_diff),
                           "p_value": float(p_diff), "n_months": int(len(diff))},
        "ic": {"mean": float(ic.mean()), "std": float(ic.std()),
               "t_stat": float(ic.mean() / ic.std() * np.sqrt(len(ic))),
               "hit_rate": float((ic > 0).mean()), "n_months": int(len(ic))},
        "ic_series": ic,
        "ic_decay": decay,
        "quintiles": quintiles,
        "quintile_spread": {"mean": float(spread.mean()), "t_stat": float(t_spread),
                            "p_value": float(p_spread), "n_months": int(spread.notna().sum())},
        "turnover": float(np.mean(turnovers)) if turnovers else None,
        "daily": daily,
        "monthly": monthly,
    }


def ab_test_strategies(treatment_result: BacktestResult,
                        control_result: BacktestResult) -> dict:
    """
    Welch t-test on quarterly Sharpe ratios: treatment (factor) vs control (equal-weight).
    Conducts power analysis first to confirm test is adequately powered.
    """
    min_n = power_analysis(effect_size=0.3, alpha=0.05, power=0.8)

    treatment_sharpes = np.array(treatment_result.quarterly_sharpes)
    control_sharpes = np.array(control_result.quarterly_sharpes)

    n_treatment = len(treatment_sharpes)
    n_control = len(control_sharpes)

    result = {
        "min_required_n": min_n,
        "treatment_n": n_treatment,
        "control_n": n_control,
        "adequately_powered": n_treatment >= min_n and n_control >= min_n,
        "treatment_mean_sharpe": float(np.mean(treatment_sharpes)) if n_treatment > 0 else None,
        "control_mean_sharpe": float(np.mean(control_sharpes)) if n_control > 0 else None,
    }

    if n_treatment >= 2 and n_control >= 2:
        t_stat, p_value = stats.ttest_ind(treatment_sharpes, control_sharpes, equal_var=False)
        cohens_d = ((np.mean(treatment_sharpes) - np.mean(control_sharpes)) /
                    np.sqrt((np.std(treatment_sharpes)**2 + np.std(control_sharpes)**2) / 2))
        result.update({
            "t_stat": round(float(t_stat), 4),
            "p_value": round(float(p_value), 4),
            "significant": bool(p_value < 0.05),
            "cohens_d": round(float(cohens_d), 4),
            "direction": "treatment_superior" if np.mean(treatment_sharpes) > np.mean(control_sharpes) else "control_superior",
        })
    else:
        result["error"] = "Insufficient quarterly periods for A/B test"

    return result
