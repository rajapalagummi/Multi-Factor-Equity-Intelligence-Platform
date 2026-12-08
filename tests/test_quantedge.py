import pytest
import numpy as np
import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from factors.compute import (cross_sectional_zscore, compute_value_factor,
                              compute_quality_factor, compute_information_coefficient)
from backtest.engine import (compute_sharpe, compute_max_drawdown, power_analysis, ab_test_strategies,
                             BacktestResult, run_walkforward_backtest, momentum_scores, turnover)
from factors.regime import fit_regime_model
from analysis.hypothesis_testing import compare_groups
from pipelines import ingest


def planted_momentum_prices(n_tickers=50, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", "2020-12-31")
    drift = np.linspace(-0.0006, 0.0010, n_tickers)
    rets = rng.normal(drift, 0.01, (len(dates), n_tickers))
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=dates,
                        columns=[f"T{i:02d}" for i in range(n_tickers)])


class TestFactorComputation:

    def test_cross_sectional_zscore_mean_zero(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        z = cross_sectional_zscore(s)
        assert abs(z.mean()) < 1e-6

    def test_cross_sectional_zscore_std_one(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        z = cross_sectional_zscore(s)
        assert abs(z.std() - 1.0) < 0.1

    def test_value_factor_direction(self):
        fund_df = pd.DataFrame({
            "pb_ratio": [1.0, 5.0, 10.0],
            "pe_ratio": [10.0, 25.0, 50.0],
            "ps_ratio": [0.5, 2.0, 5.0],
        }, index=["CHEAP", "MID", "EXPENSIVE"])
        value = compute_value_factor(fund_df)
        assert value["CHEAP"] > value["EXPENSIVE"], "Cheap stocks should have higher value scores"

    def test_quality_factor_direction(self):
        fund_df = pd.DataFrame({
            "roe": [0.30, 0.10, 0.05],
            "gross_margins": [0.60, 0.30, 0.10],
            "debt_to_equity": [0.10, 0.50, 2.00],
        }, index=["HIGH_QUALITY", "MID", "LOW_QUALITY"])
        quality = compute_quality_factor(fund_df)
        assert quality["HIGH_QUALITY"] > quality["LOW_QUALITY"], \
            "High quality stocks should have higher quality scores"

    def test_ic_computation(self):
        factor = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        fwd_ret = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10])
        result = compute_information_coefficient(factor, fwd_ret)
        assert result["ic"] > 0.9, "Perfect rank correlation should produce IC near 1.0"
        assert result["significant"] is True


class TestBacktestEngine:

    def test_sharpe_positive_returns(self):
        returns = pd.Series([0.001] * 252)
        sharpe = compute_sharpe(returns)
        assert sharpe > 0

    def test_sharpe_negative_returns(self):
        returns = pd.Series([-0.001] * 252)
        sharpe = compute_sharpe(returns)
        assert sharpe < 0

    def test_max_drawdown_zero_for_always_up(self):
        returns = pd.Series([0.001] * 100)
        mdd = compute_max_drawdown(returns)
        assert mdd == 0.0

    def test_max_drawdown_negative_for_losses(self):
        returns = pd.Series([0.01, 0.01, -0.05, 0.01, 0.01])
        mdd = compute_max_drawdown(returns)
        assert mdd < 0

    def test_power_analysis_reasonable_n(self):
        n = power_analysis(effect_size=0.3, alpha=0.05, power=0.8)
        assert 50 <= n <= 200, f"Expected 50-200 samples, got {n}"

    def test_ab_test_insufficient_data(self):
        treatment = BacktestResult(
            strategy="treatment", total_return=0.1, annualized_return=0.1,
            annualized_volatility=0.15, sharpe_ratio=0.67, max_drawdown=-0.1,
            calmar_ratio=1.0, win_rate=0.55, quarterly_sharpes=[0.5],
        )
        control = BacktestResult(
            strategy="control", total_return=0.05, annualized_return=0.05,
            annualized_volatility=0.12, sharpe_ratio=0.42, max_drawdown=-0.08,
            calmar_ratio=0.6, win_rate=0.52, quarterly_sharpes=[0.2],
        )
        result = ab_test_strategies(treatment, control)
        assert "error" in result, "Should flag insufficient data for A/B test"

    def test_ab_test_with_sufficient_data(self):
        np.random.seed(42)
        treatment = BacktestResult(
            strategy="treatment", total_return=0.5, annualized_return=0.08,
            annualized_volatility=0.15, sharpe_ratio=0.8, max_drawdown=-0.12,
            calmar_ratio=0.67, win_rate=0.58,
            quarterly_sharpes=list(np.random.normal(0.8, 0.3, 40)),
        )
        control = BacktestResult(
            strategy="control", total_return=0.3, annualized_return=0.05,
            annualized_volatility=0.15, sharpe_ratio=0.5, max_drawdown=-0.15,
            calmar_ratio=0.33, win_rate=0.52,
            quarterly_sharpes=list(np.random.normal(0.4, 0.3, 40)),
        )
        result = ab_test_strategies(treatment, control)
        assert "t_stat" in result
        assert "p_value" in result
        assert "cohens_d" in result


class TestWalkForwardBacktest:

    def test_momentum_score_uses_only_past_prices(self):
        prices = planted_momentum_prices()
        loc = 400
        before = momentum_scores(prices, loc)
        changed = prices.copy()
        changed.iloc[loc - 20:] *= 3
        after = momentum_scores(changed, loc)
        pd.testing.assert_series_equal(before, after)

    def test_turnover_counts_full_rebalance(self):
        a = pd.Series(0.5, index=["X", "Y"])
        b = pd.Series(0.5, index=["Y", "Z"])
        assert turnover(None, a) == 1.0
        assert abs(turnover(a, b) - 1.0) < 1e-12

    def test_backtest_recovers_planted_momentum(self, tmp_path):
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/m.db")
        bt = run_walkforward_backtest(planted_momentum_prices(), "2016-01-01", "2020-12-31", "test")
        assert bt["ic"]["mean"] > 0.1
        assert bt["quintiles"]["Q5"].mean() > bt["quintiles"]["Q1"].mean()
        assert bt["treatment"].annualized_return > bt["control"].annualized_return
        assert len(bt["treatment"].quarterly_sharpes) == 20
        assert bt["ab_test"]["treatment_n"] == 20
        assert bt["ab_test"]["adequately_powered"] is False
        assert set(bt["daily"]) == {"momentum_top", "equal_weight", "momentum_bottom", "long_short"}


class TestRegime:

    def test_probabilities_follow_labels(self):
        rng = np.random.default_rng(1)
        blocks = [(0.002, 0.004), (-0.003, 0.025), (0.0, 0.01)] * 4
        rets = np.concatenate([rng.normal(m, v, 150) for m, v in blocks])
        dates = pd.bdate_range("2018-01-01", periods=len(rets))
        spy = pd.DataFrame({"date": dates, "close": 100 * np.exp(np.cumsum(rets)),
                            "volume": rng.normal(1e7, 1e6, len(rets))})
        _, out = fit_regime_model(spy)
        for label, col in (("bull", "bull_prob"), ("bear", "bear_prob")):
            assert out.loc[out["regime_label"] == label, col].mean() > 0.8


class TestFactorInputs:

    def test_value_uses_ev_ebitda(self):
        fund_df = pd.DataFrame({"ev_ebitda": [5.0, 15.0, 40.0]}, index=["CHEAP", "MID", "RICH"])
        value = compute_value_factor(fund_df)
        assert value["CHEAP"] > value["RICH"]

    def test_quality_uses_earnings_stability(self):
        fund_df = pd.DataFrame({"earnings_stability": [-0.05, -0.3, -1.2]}, index=["STEADY", "MID", "VOLATILE"])
        quality = compute_quality_factor(fund_df)
        assert quality["STEADY"] > quality["VOLATILE"]

    def test_cloud_uploads_skip_without_credentials(self, monkeypatch):
        for var in ("AWS_ACCESS_KEY_ID", "SNOWFLAKE_ACCOUNT"):
            monkeypatch.delenv(var, raising=False)
        df = pd.DataFrame({"a": [1]})
        assert ingest.upload_to_s3(df, "k", "b") is False
        assert ingest.upload_to_snowflake(df, "T") is False


class TestHypothesis:

    def test_compare_groups_detects_shift(self):
        rng = np.random.default_rng(2)
        result = compare_groups("x", rng.normal(0.02, 0.01, 60), rng.normal(0.0, 0.01, 60))
        assert {t["test"] for t in result["quantile_tests"]} == {"Welch t-test", "Mann-Whitney U", "KS Two-Sample"}
        assert all(t["p_value"] < 0.001 for t in result["quantile_tests"])


class TestAPI:

    def test_endpoints(self, tmp_path, monkeypatch):
        import json
        from fastapi.testclient import TestClient
        results = {
            "last_updated": "2026-01-01T00:00:00",
            "regime": {"current": 0, "current_label": "bull", "bull_prob": 0.9, "bear_prob": 0.05},
            "factor_scores": {"AAPL": {"value": -1.0, "momentum": 0.5, "quality": 1.2, "composite": 0.3},
                              "XOM": {"value": 0.8, "momentum": -0.2, "quality": 0.1, "composite": 0.4}},
            "backtest_metrics": {"composite": {"sharpe": 0.9, "annualized_return": 0.12, "max_drawdown": -0.3,
                                               "calmar": 0.4, "mean_ic": 0.03, "n_periods": 2500}},
            "ab_test": {"significant": False, "p_value": 0.4, "cohens_d": 0.1, "direction": "treatment_superior",
                        "adequately_powered": False},
        }
        path = tmp_path / "latest.json"
        path.write_text(json.dumps(results))
        monkeypatch.setenv("RESULTS_PATH", str(path))
        from api.main import app
        client = TestClient(app)
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/regime").json()["regime"] == "bull"
        assert client.get("/factors/aapl").json()["quality_score"] == 1.2
        assert client.get("/factors/MSFT").status_code == 404
        top = client.get("/factors/universe/top", params={"factor": "composite", "n": 1}).json()
        assert top["top_n"][0]["ticker"] == "XOM"
        assert client.get("/backtest/composite").json()["sharpe_ratio"] == 0.9
        assert client.get("/ab-test").json()["adequately_powered"] is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
