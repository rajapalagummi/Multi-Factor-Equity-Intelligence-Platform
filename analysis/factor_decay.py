import os
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.optimize import curve_fit
from pathlib import Path

OUTPUT_DIR = Path("data/analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig, name):
    fig.write_html(str(OUTPUT_DIR / f"{name}.html"))
    try:
        os.makedirs("images", exist_ok=True)
        fig.write_image(f"images/{name}.png", width=1200, height=600)
        print(f"    Saved images/{name}.png")
    except Exception as e:
        print(f"    Could not save {name}.png: {e}")


def compute_factor_autocorrelation(factor_panel, label, max_lag=12):
    monthly = factor_panel.groupby(factor_panel.index.to_period("M")).tail(1)
    results = []
    for lag in range(1, max_lag + 1):
        rhos = []
        for i in range(len(monthly) - lag):
            a = monthly.iloc[i].dropna()
            b = monthly.iloc[i + lag].dropna()
            common = a.index.intersection(b.index)
            if len(common) >= 10:
                rhos.append(stats.spearmanr(a[common], b[common])[0])
        if rhos:
            t, p = stats.ttest_1samp(rhos, 0.0)
            results.append({
                "label": label,
                "lag": lag,
                "autocorr": round(float(np.mean(rhos)), 4),
                "p_value": round(float(p), 4),
                "significant": bool(p < 0.05),
                "n": len(rhos),
            })
    return results


def compute_factor_turnover(factor_series, label, top_pct=0.3):
    """Factor turnover — how much top portfolio changes over time."""
    if not isinstance(factor_series, pd.DataFrame) or factor_series.empty:
        return {}
    factor_series = factor_series.groupby(factor_series.index.to_period("M")).tail(1)

    n_top = max(1, int(len(factor_series.columns) * top_pct))
    turnovers = []

    for i in range(1, len(factor_series)):
        prev = set(factor_series.iloc[i-1].nlargest(n_top).index)
        curr = set(factor_series.iloc[i].nlargest(n_top).index)
        if len(prev) > 0:
            turnover = len(prev.symmetric_difference(curr)) / (2 * len(prev))
            turnovers.append(turnover)

    if not turnovers:
        return {}

    return {
        "label": label,
        "mean_turnover": round(float(np.mean(turnovers)), 4),
        "std_turnover": round(float(np.std(turnovers)), 4),
        "n_periods": len(turnovers),
    }


def estimate_half_life(autocorr_results):
    """Fit exponential decay to autocorrelation to estimate half-life."""
    if not autocorr_results:
        return {}

    lags = np.array([r["lag"] for r in autocorr_results])
    autocorrs = np.array([r["autocorr"] for r in autocorr_results])
    positive = autocorrs > 0

    if positive.sum() < 3:
        return {"half_life_periods": None}

    try:
        def exp_decay(x, a, b):
            return a * np.exp(-b * x)

        popt, _ = curve_fit(
            exp_decay, lags[positive], autocorrs[positive],
            p0=[1.0, 0.1], maxfev=5000
        )
        a, b = popt
        half_life = np.log(2) / b if b > 0 else None
        return {
            "half_life_periods": round(float(half_life), 2) if half_life else None,
            "decay_rate": round(float(b), 4),
        }
    except Exception:
        return {"half_life_periods": None}


def run_factor_decay_analysis(momentum_panel, ic_decay):
    print("\n=== Factor Decay Analysis Module ===")
    all_results = {}

    print("  Computing month-over-month rank autocorrelation...")
    autocorr = compute_factor_autocorrelation(momentum_panel, "Momentum")
    fig = go.Figure(go.Scatter(x=[r["lag"] for r in autocorr], y=[r["autocorr"] for r in autocorr],
                               mode="lines+markers", name="Momentum", line=dict(color="#2ecc71", width=2)))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(title="Momentum Score Rank Autocorrelation by Lag (Months)",
                      xaxis_title="Lag (months)", yaxis_title="Mean Spearman autocorrelation", height=450)
    save_fig(fig, "factor_autocorrelation")
    all_results["autocorrelation"] = autocorr

    print("  Estimating factor half-life...")
    half_life = estimate_half_life(autocorr)
    all_results["half_life_months"] = half_life
    hl = half_life.get("half_life_periods") or 0
    fig = go.Figure(go.Bar(x=["Momentum"], y=[hl], marker_color="#2ecc71",
                           text=[f"{hl:.1f}" if hl else "N/A"], textposition="outside"))
    fig.update_layout(title="Momentum Signal Half-Life (months)", yaxis_title="Half-life (months)", height=400)
    save_fig(fig, "factor_half_life")

    print("  Plotting IC decay across horizons...")
    fig = go.Figure(go.Scatter(x=ic_decay.index, y=ic_decay["mean"], mode="lines+markers",
                               name="Momentum", line=dict(color="#2ecc71", width=2),
                               error_y=dict(type="data", array=(ic_decay["std"] / np.sqrt(ic_decay["count"])).values)))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(title="Momentum IC Decay — Mean Spearman IC vs Forward Horizon (±1 s.e.)",
                      xaxis_title="Forward horizon (trading days)", yaxis_title="Mean IC", height=450)
    save_fig(fig, "factor_ic_decay")
    all_results["ic_decay"] = ic_decay.reset_index().to_dict(orient="records")

    print("  Computing factor turnover...")
    turnover = compute_factor_turnover(momentum_panel, "Momentum")
    all_results["turnover_top30_monthly"] = turnover
    fig = go.Figure(go.Bar(x=["Momentum"], y=[turnover.get("mean_turnover", 0)], marker_color="#2ecc71",
                           text=[f"{turnover.get('mean_turnover', 0):.2%}"], textposition="outside"))
    fig.update_layout(title="Momentum Top-30% Membership Turnover per Month", yaxis_title="Mean turnover", height=400)
    save_fig(fig, "factor_turnover")

    for r in autocorr[:3]:
        print(f"    Lag {r['lag']} month autocorr: {r['autocorr']}")
    print(f"    Half-life: {half_life.get('half_life_periods')} months | turnover: {turnover.get('mean_turnover')}")

    output_path = OUTPUT_DIR / "factor_decay.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  Results saved: {output_path}")
    return all_results
