import numpy as np
import pandas as pd

from src.research.factors import CN_CONTROL_FACTORS, build_factors
from src.research.screening import rank_factors


def _toy_master(n=300):
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2020-01-01", periods=n)
    sp = rng.normal(0, 0.01, n)
    cn = 0.3 * np.r_[0.0, sp[:-1]] + rng.normal(0, 0.012, n)
    return pd.DataFrame({
        "date": dates,
        "cn_ret1": cn,
        "cn_close": 100 * (1 + pd.Series(cn)).cumprod(),
        "sp500_ret1": sp,
        "sp500_close": 100 * (1 + pd.Series(sp)).cumprod(),
        "nasdaq_ret1": sp + rng.normal(0, 0.003, n),
        "dow_ret1": sp + rng.normal(0, 0.003, n),
        "ndx_ret1": sp + rng.normal(0, 0.004, n),
        "vix_ret1": rng.normal(0, 0.04, n),
        "vix_close": 20 + np.cumsum(rng.normal(0, 0.2, n)),
        "gold_ret1": rng.normal(0, 0.008, n),
        "gold_close": 1800 + np.cumsum(rng.normal(0, 2, n)),
        "oil_ret1": rng.normal(0, 0.015, n),
        "oil_close": 70 + np.cumsum(rng.normal(0, 0.4, n)),
        "us10y_close": 3 + np.cumsum(rng.normal(0, 0.02, n)),
        "us10y_ret1": rng.normal(0, 0.01, n),
    })


def test_build_factors_includes_commodities_and_cn_shift():
    data, factors = build_factors(_toy_master())
    assert "F_GOLD_OVERNIGHT" in factors
    assert "F_OIL_OVERNIGHT" in factors
    assert "F_FLIGHT_TO_SAFETY" in factors
    assert "F_SP500_X_VIXZ" in factors
    # 中国控制变量不得使用当日收益
    assert (data["F_CN_LAG1"].iloc[1:] - data["cn_ret1"].shift(1).iloc[1:]).abs().max() < 1e-12
    for c in CN_CONTROL_FACTORS:
        assert c in factors


def test_rank_factors_outputs_fdr_and_score():
    scores = pd.DataFrame([
        {"factor": "A", "method": "spearman", "ic": 0.08, "p": 0.001, "n": 500},
        {"factor": "B", "method": "spearman", "ic": 0.01, "p": 0.4, "n": 500},
    ])
    stability = pd.DataFrame([
        {"factor": "A", "window": 120, "mean": 0.06, "positive_ratio": 0.7, "std": 0.03, "icir": 2.0, "worst": 0.01},
        {"factor": "B", "window": 120, "mean": 0.00, "positive_ratio": 0.4, "std": 0.05, "icir": 0.0, "worst": -0.1},
    ])
    oos = pd.DataFrame([
        {"factor": "A", "model": "Huber", "oos_r2": 0.02, "oos_mae": 0.01},
        {"factor": "B", "model": "Huber", "oos_r2": -0.05, "oos_mae": 0.02},
    ])
    backtest = pd.DataFrame([
        {"factor": "A", "sharpe": 0.8, "cagr": 0.1, "max_drawdown": -0.1, "hit_rate": 0.55, "turnover": 0.4},
        {"factor": "B", "sharpe": -0.2, "cagr": -0.05, "max_drawdown": -0.2, "hit_rate": 0.48, "turnover": 0.5},
    ])
    marginal = pd.DataFrame([
        {"factor": "A", "marginal_coef_scaled": 0.2, "marginal_coef": 0.2},
        {"factor": "B", "marginal_coef_scaled": 0.0, "marginal_coef": 0.0},
    ])
    ranking = rank_factors(
        scores, stability, oos, backtest, marginal,
        {"min_abs_ic": 0.03, "min_rolling_positive_ratio": 0.55, "min_oos_r2": 0.0,
         "min_sharpe_after_cost": 0.0, "max_fdr_q": 0.1},
    )
    assert ranking.iloc[0]["factor"] == "A"
    assert ranking.loc[ranking["factor"] == "A", "stable_candidate"].iloc[0]
    assert "fdr_q" in ranking.columns
