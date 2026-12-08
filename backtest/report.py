import os
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dataclasses import asdict


def save_fig(fig, name):
    os.makedirs("images", exist_ok=True)
    fig.write_image(f"images/{name}.png", width=1200, height=600)


def plot_backtest(bt):
    daily = bt["daily"]
    names = {"momentum_top": "Momentum top quintile", "equal_weight": "Equal-weight universe",
             "long_short": "Momentum long-short (Q5 - Q1)"}
    fig = go.Figure()
    for key, label in names.items():
        fig.add_trace(go.Scatter(x=daily[key].index, y=(1 + daily[key]).cumprod(), mode="lines", name=label))
    fig.update_layout(title="Walk-Forward Backtest — Growth of $1 (monthly rebalance, 10 bps costs)",
                      xaxis_title="Date", yaxis_title="Growth of $1")
    save_fig(fig, "backtest_cumulative_returns")

    fig = go.Figure()
    for key in ("momentum_top", "equal_weight"):
        wealth = (1 + daily[key]).cumprod()
        fig.add_trace(go.Scatter(x=wealth.index, y=wealth / wealth.cummax() - 1, mode="lines", name=names[key]))
    fig.update_layout(title="Backtest Drawdown", xaxis_title="Date", yaxis_title="Drawdown")
    save_fig(fig, "backtest_drawdown")

    ic = bt["ic_series"]
    fig = go.Figure(go.Bar(x=ic.index, y=ic.values, marker_color=np.where(ic.values > 0, "#2ecc71", "#e74c3c")))
    fig.add_hline(y=ic.mean(), line_dash="dash", annotation_text=f"mean IC {ic.mean():.3f}")
    fig.update_layout(title="Monthly Momentum IC — Spearman(score, next-month return)", xaxis_title="Rebalance date", yaxis_title="IC")
    save_fig(fig, "backtest_ic_series")

    fig = go.Figure()
    for key, result in (("Momentum top quintile", bt["treatment"]), ("Equal-weight universe", bt["control"])):
        fig.add_trace(go.Box(y=result.quarterly_sharpes, name=key, boxmean=True))
    fig.update_layout(title="Quarterly Sharpe Ratios — A/B Comparison", yaxis_title="Annualized Sharpe within quarter")
    save_fig(fig, "backtest_quarterly_sharpe")


def result_row(result):
    row = asdict(result)
    row.pop("ic_series")
    row["quarterly_sharpes"] = [round(x, 4) for x in row["quarterly_sharpes"]]
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}


def write_results(bt, meta, path="results/backtest_results.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {
        **meta,
        "strategies": {r.strategy: result_row(r) for r in (bt["treatment"], bt["control"], bt["long_short"])},
        "ab_test_quarterly_sharpe": bt["ab_test"],
        "paired_monthly_excess": bt["paired_monthly"],
        "ic": bt["ic"],
        "ic_decay": bt["ic_decay"].round(4).reset_index().to_dict(orient="records"),
        "quintile_mean_monthly_return": {k: round(float(v), 6) for k, v in bt["quintiles"].mean().items()},
        "quintile_spread_q5_minus_q1": bt["quintile_spread"],
        "top_quintile_monthly_turnover": bt["turnover"],
    }
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    return out
