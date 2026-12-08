import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from pathlib import Path

OUTPUT_DIR = Path("data/analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig, name):
    fig.write_html(str(OUTPUT_DIR / f"{name}.html"))
    try:
        os.makedirs("images", exist_ok=True)
        fig.write_image(f"images/{name}.png", width=1200, height=600)
    except Exception:
        pass


def independent_ttest(group_a, group_b, label_a, label_b):
    a = np.array(group_a.dropna())
    b = np.array(group_b.dropna())
    if len(a) < 3 or len(b) < 3:
        return None
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    cohens_d = (a.mean() - b.mean()) / np.sqrt((a.std()**2 + b.std()**2) / 2)
    return {
        "test": "Welch t-test",
        "group_a": label_a,
        "group_b": label_b,
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "t_statistic": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4),
        "cohens_d": round(float(cohens_d), 4),
        "significant": bool(p_val < 0.05),
        "effect_size": "large" if abs(cohens_d) > 0.8 else "medium" if abs(cohens_d) > 0.5 else "small",
    }


def mann_whitney_test(group_a, group_b, label_a, label_b):
    a = np.array(group_a.dropna())
    b = np.array(group_b.dropna())
    if len(a) < 3 or len(b) < 3:
        return None
    u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
    n = len(a) * len(b)
    rank_biserial = 1 - (2 * u_stat) / n
    return {
        "test": "Mann-Whitney U",
        "group_a": label_a,
        "group_b": label_b,
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "u_statistic": round(float(u_stat), 4),
        "p_value": round(float(p_val), 4),
        "rank_biserial_correlation": round(float(rank_biserial), 4),
        "significant": bool(p_val < 0.05),
    }


def ks_test_two_sample(group_a, group_b, label_a, label_b):
    a = np.array(group_a.dropna())
    b = np.array(group_b.dropna())
    if len(a) < 3 or len(b) < 3:
        return None
    ks_stat, p_val = stats.ks_2samp(a, b)
    return {
        "test": "KS Two-Sample",
        "group_a": label_a,
        "group_b": label_b,
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "ks_statistic": round(float(ks_stat), 4),
        "p_value": round(float(p_val), 4),
        "significant": bool(p_val < 0.05),
        "interpretation": "distributions differ" if p_val < 0.05 else "distributions similar",
    }


def bootstrap_ci(series, statistic=np.mean, n_bootstrap=1000, ci=0.95):
    s = series.dropna().values
    if len(s) < 5:
        return None
    bootstrap_stats = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(s, size=len(s), replace=True)
        bootstrap_stats.append(statistic(sample))
    alpha = 1 - ci
    lower = np.percentile(bootstrap_stats, alpha / 2 * 100)
    upper = np.percentile(bootstrap_stats, (1 - alpha / 2) * 100)
    return {
        "statistic": statistic.__name__ if hasattr(statistic, "__name__") else "custom",
        "observed": round(float(statistic(s)), 4),
        "ci_lower": round(float(lower), 4),
        "ci_upper": round(float(upper), 4),
        "ci_level": ci,
        "n_bootstrap": n_bootstrap,
        "n_obs": int(len(s)),
    }


def bonferroni_correction(p_values, alpha=0.05):
    n = len(p_values)
    corrected_alpha = alpha / n
    return {
        "method": "Bonferroni",
        "n_tests": n,
        "original_alpha": alpha,
        "corrected_alpha": round(corrected_alpha, 6),
        "rejected": [i for i, p in enumerate(p_values) if p < corrected_alpha],
    }


def fdr_correction(p_values, alpha=0.05):
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]
    rejected = []
    for i, p in enumerate(sorted_p):
        if p <= (i + 1) / n * alpha:
            rejected.append(int(sorted_indices[i]))
    return {
        "method": "Benjamini-Hochberg FDR",
        "n_tests": n,
        "alpha": alpha,
        "n_rejected": len(rejected),
        "rejected_indices": rejected,
    }


def compare_groups(name, a, b):
    a = pd.Series(a, dtype=float)
    b = pd.Series(b, dtype=float)
    tests = [t for t in (independent_ttest(a, b, "A", "B"),
                         mann_whitney_test(a, b, "A", "B"),
                         ks_test_two_sample(a, b, "A", "B")) if t]
    ttest = tests[0] if tests else None
    if ttest:
        print(f"    {name}: mean A={ttest['mean_a']}, mean B={ttest['mean_b']}, "
              f"t={ttest['t_statistic']}, p={ttest['p_value']}, n={ttest['n_a']}/{ttest['n_b']}")
    return {
        "quantile_tests": tests,
        "bootstrap_ci_q1": bootstrap_ci(b),
        "bootstrap_ci_q4": bootstrap_ci(a),
        "quantile_means": {"A": round(float(a.mean()), 6), "B": round(float(b.mean()), 6)},
    }


def apply_multiple_comparison_correction(all_p_values, test_labels):
    if not all_p_values:
        return {}

    bonf = bonferroni_correction(all_p_values)
    fdr = fdr_correction(all_p_values)

    results = {
        "n_total_tests": len(all_p_values),
        "bonferroni": bonf,
        "fdr": fdr,
        "rejected_bonferroni_labels": [test_labels[i] for i in bonf["rejected"] if i < len(test_labels)],
        "rejected_fdr_labels": [test_labels[i] for i in fdr["rejected_indices"] if i < len(test_labels)],
    }

    print(f"    Total tests: {len(all_p_values)}")
    print(f"    Bonferroni rejected: {len(bonf['rejected'])}")
    print(f"    FDR rejected: {fdr['n_rejected']}")

    return results


def compute_factor_significance_scores(quantile_results, regime_results):
    scores = {}
    for label, results in quantile_results.items():
        tests = results.get("quantile_tests", [])
        n_significant = sum(1 for t in tests if t.get("significant", False))
        n_total = len(tests)
        effect_sizes = [t.get("cohens_d", 0) for t in tests if "cohens_d" in t]
        avg_effect = float(np.mean(np.abs(effect_sizes))) if effect_sizes else 0.0
        score = (n_significant / max(n_total, 1)) * 0.6 + min(avg_effect / 0.8, 1.0) * 0.4
        scores[label] = {
            "significance_score": round(float(score), 4),
            "n_significant_tests": int(n_significant),
            "n_total_tests": int(n_total),
            "avg_effect_size": round(avg_effect, 4),
            "grade": "A" if score > 0.8 else "B" if score > 0.6 else "C" if score > 0.4 else "D",
        }
    return scores


def plot_hypothesis_results(quantile_results, significance_scores):
    if not quantile_results:
        return

    rows = []
    for label, results in quantile_results.items():
        for test in results.get("quantile_tests", []):
            rows.append({
                "Comparison": label,
                "Test": test["test"],
                "p-value": test["p_value"],
                "Significant": test["significant"],
                "-log10(p)": -np.log10(max(test["p_value"], 1e-10)),
            })

    if rows:
        df = pd.DataFrame(rows)
        fig = px.bar(df, x="Comparison", y="-log10(p)", color="Test",
                     barmode="group",
                     title="Hypothesis Test Results — -log10(p-value) by Comparison and Test",
                     labels={"-log10(p)": "-log10(p-value)"},)
        fig.add_hline(y=-np.log10(0.05), line_dash="dash", line_color="red",
                      annotation_text="p=0.05 threshold")
        save_fig(fig, "hypothesis_test_pvalues")

    if significance_scores:
        score_df = pd.DataFrame([
            {"Comparison": k, "Score": v["significance_score"], "Grade": v["grade"],
             "Avg Effect Size": v["avg_effect_size"]}
            for k, v in significance_scores.items()
        ]).sort_values("Score", ascending=False)

        fig = px.bar(score_df, x="Comparison", y="Score",
                     title="Significance Score (0-1) — Share of Significant Tests and Effect Size",
                     color="Score", color_continuous_scale="RdYlGn",
                     text=score_df["Grade"].values)
        fig.update_traces(textposition="outside")
        fig.add_hline(y=0.6, line_dash="dash", annotation_text="Minimum acceptable threshold")
        save_fig(fig, "factor_significance_scores")

    rows_ci = []
    for label, results in quantile_results.items():
        ci_q1 = results.get("bootstrap_ci_q1")
        ci_q4 = results.get("bootstrap_ci_q4")
        if ci_q1:
            rows_ci.append({"Factor": label, "Quantile": "B",
                            "Mean": ci_q1["observed"],
                            "CI Lower": ci_q1["ci_lower"], "CI Upper": ci_q1["ci_upper"]})
        if ci_q4:
            rows_ci.append({"Factor": label, "Quantile": "A",
                            "Mean": ci_q4["observed"],
                            "CI Lower": ci_q4["ci_lower"], "CI Upper": ci_q4["ci_upper"]})

    if rows_ci:
        df_ci = pd.DataFrame(rows_ci)
        fig = go.Figure()
        colors = {"B": "#e74c3c", "A": "#2ecc71"}
        for quantile in df_ci["Quantile"].unique():
            sub = df_ci[df_ci["Quantile"] == quantile]
            fig.add_trace(go.Scatter(
                x=sub["Factor"], y=sub["Mean"],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=(sub["CI Upper"] - sub["Mean"]).values,
                    arrayminus=(sub["Mean"] - sub["CI Lower"]).values,
                ),
                mode="markers",
                name=quantile,
                marker=dict(size=12, color=colors.get(quantile, "#3498db")),
            ))
        fig.update_layout(
            title="Bootstrap 95% Confidence Intervals of Group Means (A vs B)",
            xaxis_title="Comparison", yaxis_title="Mean",
        )
        save_fig(fig, "bootstrap_confidence_intervals")


def run_hypothesis_testing(backtest, spy_with_regime):
    print("\n=== Hypothesis Testing Module ===")
    np.random.seed(42)
    quintiles = backtest["quintiles"]
    monthly = backtest["monthly"]
    ic = backtest["ic_series"]
    regime = spy_with_regime.set_index(pd.to_datetime(spy_with_regime["date"]))["regime_label"]
    ic_regime = regime.reindex(ic.index, method="ffill")

    comparisons = {
        "Momentum Q5 vs Q1": (quintiles["Q5"], quintiles["Q1"]),
        "Top quintile vs equal weight": (monthly["momentum_top"], monthly["equal_weight"]),
        "Momentum IC bull vs bear": (ic[ic_regime == "bull"], ic[ic_regime == "bear"]),
    }

    print("  Running two-sample tests (Welch t, Mann-Whitney, KS)...")
    groups = {name: compare_groups(name, a, b) for name, (a, b) in comparisons.items()}
    all_results = {"comparisons": groups,
                   "ic_months_by_regime": {str(k): int(v) for k, v in ic_regime.value_counts().items()}}

    print("  Applying multiple comparison corrections...")
    all_p_values, test_labels = [], []
    for name, results in groups.items():
        for test in results["quantile_tests"]:
            all_p_values.append(test["p_value"])
            test_labels.append(f"{name} | {test['test']}")
    all_results["multiple_comparison_correction"] = apply_multiple_comparison_correction(all_p_values, test_labels)

    significance_scores = compute_factor_significance_scores(groups, {})
    all_results["significance_scores"] = significance_scores

    print("  Generating hypothesis test visualizations...")
    plot_hypothesis_results(groups, significance_scores)

    output_path = OUTPUT_DIR / "hypothesis_testing.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  Results saved: {output_path}")
    return all_results
