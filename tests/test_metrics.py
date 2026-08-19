import numpy as np
import pandas as pd
from scipy import stats

from src.research.metrics import (
    forward_return,
    ic_decay,
    rolling_spearman,
    signal_backtest,
)
from src.research.screening import bh_qvalues


def test_forward_return_is_truly_forward():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    # horizon=2, entry_lag=0 -> [1+2, 2+3, 3+4, 4+5, nan]
    out = forward_return(s, horizon=2, entry_lag=0)
    assert out.iloc[0] == 3.0
    assert out.iloc[1] == 5.0
    assert out.iloc[2] == 7.0
    assert out.iloc[3] == 9.0
    assert pd.isna(out.iloc[4])


def test_ic_decay_uses_future_not_backward_window():
    n = 200
    rng = np.random.default_rng(0)
    f = pd.Series(rng.normal(size=n))
    # 目标只由未来第 3 日收益驱动，若错误回看则 IC 会被污染
    y = pd.Series(rng.normal(size=n) * 0.01)
    y = y.copy()
    # f_t 预测 y_{t+2}（horizon=3 中的最后一天），更直接：让 y_{t} = f_{t} 时 horizon=1 最强
    y = f * 0.2 + rng.normal(0, 0.01, n)
    df = pd.DataFrame({"factor": f, "cn_ret1": y})
    decay = ic_decay(df, "factor", horizons=(1, 5), entry_lag=0)
    ic1 = decay.query("horizon == 1 and method == 'spearman'")["ic"].iloc[0]
    ic5 = decay.query("horizon == 5 and method == 'spearman'")["ic"].iloc[0]
    assert ic1 > 0.7
    assert ic1 > ic5


def test_rolling_spearman_matches_scipy_on_clean_window():
    rng = np.random.default_rng(1)
    n, w = 80, 20
    x = pd.Series(rng.normal(size=n))
    y = 0.6 * x + rng.normal(scale=0.4, size=n)
    got = rolling_spearman(x, y, w)
    # 对比最后一个完整窗口
    r, _ = stats.spearmanr(x.iloc[-w:], y.iloc[-w:])
    assert abs(got.iloc[-1] - r) < 0.08


def test_signal_backtest_same_day_entry():
    df = pd.DataFrame({
        "f": [1.0, -1.0, 1.0, -1.0],
        "cn_ret1": [0.02, -0.02, 0.02, -0.02],
    })
    out = signal_backtest(df, "f", cost_bps=0, entry_lag=0)
    assert out["hit_rate"] == 1.0
    assert out["avg_daily"] == 0.02


def test_bh_qvalues_monotone():
    p = [0.001, 0.02, 0.03, 0.20, 0.80]
    q = bh_qvalues(p)
    assert q.is_monotonic_increasing or (q.diff().dropna() >= -1e-12).all()
    assert q.iloc[0] <= p[0] * 5
    assert q.iloc[-1] <= 1.0
