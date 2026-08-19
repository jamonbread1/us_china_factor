from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

from .modeling import robust_huber


def corr_ic(x, y, method="spearman"):
    d = pd.concat([pd.Series(x), pd.Series(y)], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 20 or d.iloc[:, 0].nunique() < 2 or d.iloc[:, 1].nunique() < 2:
        return np.nan, np.nan
    if method == "pearson":
        r, p = stats.pearsonr(d.iloc[:, 0], d.iloc[:, 1])
    elif method == "spearman":
        r, p = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
    else:
        r, p = stats.kendalltau(d.iloc[:, 0], d.iloc[:, 1])
    return float(r), float(p)


def forward_return(series: pd.Series, horizon: int = 1, entry_lag: int = 0) -> pd.Series:
    """持有期收益：从 t+entry_lag 起连续 horizon 个交易日收益之和。

    entry_lag=0 表示因子在当日开盘前已知，第一天收益就是当日收益。
    """
    horizon = int(horizon)
    entry_lag = int(entry_lag)
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    shifted = series.shift(-entry_lag)
    # 反转后 rolling 得到 sum(r[t], r[t+1], ..., r[t+h-1])
    return shifted.iloc[::-1].rolling(horizon, min_periods=horizon).sum().iloc[::-1]


def lead_lag_matrix(df, factor, target="cn_ret1", lags=(-5, -3, -2, -1, 0, 1, 2, 3, 5)):
    """lag > 0 表示因子领先未来中国收益；lag < 0 表示中国先动。"""
    rows = []
    f = df[factor]
    for lag in lags:
        y = df[target].shift(-int(lag))
        ic_s, p_s = corr_ic(f, y, "spearman")
        ic_p, p_p = corr_ic(f, y, "pearson")
        rows.append({
            "factor": factor, "lag": lag,
            "spearman_ic": ic_s, "spearman_p": p_s,
            "pearson_ic": ic_p, "pearson_p": p_p,
        })
    return pd.DataFrame(rows)


def ic_decay(df, factor, target="cn_ret1", horizons=(1, 2, 3, 5, 10), entry_lag=0):
    rows = []
    f = df[factor]
    for h in horizons:
        future = forward_return(df[target], horizon=h, entry_lag=entry_lag)
        for method in ["pearson", "spearman"]:
            ic, p = corr_ic(f, future, method)
            rows.append({"factor": factor, "horizon": h, "method": method, "ic": ic, "p": p})
    return pd.DataFrame(rows)


def _rolling_pearson_2d(X: np.ndarray, Y: np.ndarray, min_obs: int = 20) -> np.ndarray:
    invalid = ~np.isfinite(X) | ~np.isfinite(Y)
    X = X.astype(float, copy=True)
    Y = Y.astype(float, copy=True)
    X[invalid] = np.nan
    Y[invalid] = np.nan
    valid = np.isfinite(X) & np.isfinite(Y)
    n = valid.sum(axis=1).astype(float)
    X0 = np.where(valid, X, 0.0)
    Y0 = np.where(valid, Y, 0.0)
    sx = X0.sum(axis=1)
    sy = Y0.sum(axis=1)
    sxx = (X0 * X0).sum(axis=1)
    syy = (Y0 * Y0).sum(axis=1)
    sxy = (X0 * Y0).sum(axis=1)
    num = sxy * n - sx * sy
    den = np.sqrt(np.maximum(sxx * n - sx * sx, 0.0) * np.maximum(syy * n - sy * sy, 0.0))
    out = np.full(X.shape[0], np.nan)
    ok = (n >= min_obs) & (den > 0)
    out[ok] = num[ok] / den[ok]
    return out


def rolling_spearman(x, y, window: int, min_obs: int = 20) -> pd.Series:
    """窗口内秩相关。用滑动窗口向量化，避免逐日调用 scipy。"""
    xs = pd.Series(x)
    ys = pd.Series(y)
    xv = xs.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    yv = ys.reindex(xs.index).replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    n = len(xv)
    out = np.full(n, np.nan)
    window = int(window)
    if n < window or window < 3:
        return pd.Series(out, index=xs.index)
    X = sliding_window_view(xv, window).copy()
    Y = sliding_window_view(yv, window).copy()
    invalid = ~np.isfinite(X) | ~np.isfinite(Y)
    # 将 NaN 推到排序末端，再把对应秩作废，得到窗口内有效样本的秩。
    Xf = np.where(invalid, np.inf, X)
    Yf = np.where(invalid, np.inf, Y)
    rx = np.argsort(np.argsort(Xf, axis=1), axis=1).astype(float)
    ry = np.argsort(np.argsort(Yf, axis=1), axis=1).astype(float)
    rx[invalid] = np.nan
    ry[invalid] = np.nan
    corr = _rolling_pearson_2d(rx, ry, min_obs=min_obs)
    out[window - 1:] = corr
    return pd.Series(out, index=xs.index)


def rolling_ic(df, factor, target="cn_ret1", window=120, method="spearman", horizon=1, entry_lag=0):
    future = forward_return(df[target], horizon=horizon, entry_lag=entry_lag)
    f = df[factor]
    if method == "spearman":
        s = rolling_spearman(f, future, window)
    else:
        s = f.replace([np.inf, -np.inf], np.nan).rolling(int(window), min_periods=max(20, int(window) // 4)).corr(
            future.replace([np.inf, -np.inf], np.nan)
        )
    s.name = f"{factor}_rolling_ic_{window}"
    return s


def stability_summary(series):
    s = pd.Series(series).replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) == 0:
        return {
            "mean": np.nan, "median": np.nan, "std": np.nan,
            "positive_ratio": np.nan, "worst": np.nan, "best": np.nan, "icir": np.nan,
        }
    std = float(s.std())
    mean = float(s.mean())
    return {
        "mean": mean,
        "median": float(s.median()),
        "std": std,
        "positive_ratio": float((s > 0).mean()),
        "worst": float(s.min()),
        "best": float(s.max()),
        "icir": float(mean / std) if std > 0 else np.nan,
    }


def regime_mask(df):
    vol = df["cn_ret1"].rolling(20).std()
    trend = df["cn_ret1"].rolling(60).sum()
    vol_med = vol.rolling(252, min_periods=120).median()
    sp = df["sp500_ret1"] if "sp500_ret1" in df.columns else pd.Series(np.nan, index=df.index)
    us_vol = sp.rolling(20).std()
    us_med = us_vol.rolling(252, min_periods=120).median()
    return {
        "cn_high_vol": vol >= vol_med,
        "cn_low_vol": vol < vol_med,
        "cn_bull_trend": trend >= 0,
        "cn_bear_trend": trend < 0,
        "us_high_vol": us_vol >= us_med,
        "us_low_vol": us_vol < us_med,
    }


def signal_backtest(df, factor, target="cn_ret1", threshold=0.0, cost_bps=8, entry_lag=0, annual_days=252):
    """按因子符号交易。默认 entry_lag=0：隔夜美股已知后交易当日 A 股。"""
    f = df[factor]
    signal = np.where(f > threshold, 1.0, np.where(f < -threshold, -1.0, 0.0))
    sig = pd.Series(signal, index=df.index)
    ret = df[target].shift(-int(entry_lag))
    gross = sig * ret
    turnover = sig.diff().abs().fillna(np.abs(sig))
    net = (gross - turnover * cost_bps / 10000.0).replace([np.inf, -np.inf], np.nan).dropna()
    if net.empty:
        return {"factor": factor, "obs": 0}
    eq = (1 + net).cumprod()
    cagr = eq.iloc[-1] ** (annual_days / len(net)) - 1
    vol = net.std() * np.sqrt(annual_days)
    sharpe = net.mean() / net.std() * np.sqrt(annual_days) if net.std() > 0 else np.nan
    dd = eq / eq.cummax() - 1
    return {
        "factor": factor, "threshold": threshold, "obs": len(net), "cagr": float(cagr),
        "annual_vol": float(vol) if pd.notna(vol) else np.nan,
        "sharpe": float(sharpe) if pd.notna(sharpe) else np.nan,
        "max_drawdown": float(dd.min()) if len(dd) else np.nan,
        "hit_rate": float((net > 0).mean()),
        "avg_daily": float(net.mean()),
        "turnover": float(turnover.reindex(net.index).mean()) if len(net) else np.nan,
        "entry_lag": int(entry_lag),
    }


def oos_fit(df, factor, target="cn_ret1", oos_ratio=0.30, entry_lag=0):
    y = df[target].shift(-int(entry_lag))
    d = pd.concat([df[factor], y], axis=1, keys=[factor, target]).replace([np.inf, -np.inf], np.nan).dropna()
    split = int(len(d) * (1 - oos_ratio))
    train, test = d.iloc[:split], d.iloc[split:]
    if len(train) < 50 or len(test) < 20:
        return pd.DataFrame([{
            "factor": factor, "model": "Huber", "train_n": len(train), "oos_n": len(test),
            "oos_r2": np.nan, "oos_mae": np.nan, "slope": np.nan, "intercept": np.nan,
            "converged": False, "n_iter": 0,
        }])
    xtr, ytr, xte, yte = train[[factor]], train[target], test[[factor]], test[target]
    rows = []
    for name in ["OLS", "Huber"]:
        model = robust_huber() if name == "Huber" else LinearRegression()
        model.fit(xtr, ytr)
        pred = model.predict(xte)
        if name == "Huber":
            inner = model.named_steps["model"]
            slope = float(inner.coef_[0])
            intercept = float(inner.intercept_)
            converged = bool(inner.n_iter_ < inner.max_iter)
            n_iter = int(inner.n_iter_)
        else:
            slope = float(model.coef_[0])
            intercept = float(model.intercept_)
            converged = True
            n_iter = 0
        rows.append({
            "factor": factor, "model": name, "train_n": len(train), "oos_n": len(test),
            "oos_r2": float(r2_score(yte, pred)), "oos_mae": float(mean_absolute_error(yte, pred)),
            "slope": slope, "intercept": intercept, "converged": converged, "n_iter": n_iter,
        })
    return pd.DataFrame(rows)


def multivariate_marginal_effect(df, us_factor, controls, target="cn_ret1", oos_ratio=0.30, entry_lag=0):
    local = [c for c in controls if c in df.columns and c != us_factor]
    y = df[target].shift(-int(entry_lag))
    cols = [us_factor] + local
    d = pd.concat([df[cols], y.rename(target)], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    empty = {
        "factor": us_factor, "n": len(d),
        "marginal_coef": np.nan, "marginal_coef_scaled": np.nan, "oos_r2": np.nan,
    }
    if len(d) < 150:
        return empty
    split = int(len(d) * (1 - oos_ratio))
    tr, te = d.iloc[:split], d.iloc[split:]
    if len(tr) < 80 or len(te) < 20:
        return empty
    features = [us_factor] + local
    model = robust_huber()
    model.fit(tr[features], tr[target])
    pred = model.predict(te[features])
    inner = model.named_steps["model"]
    return {
        "factor": us_factor,
        "n": int(len(d)),
        "marginal_coef_scaled": float(inner.coef_[0]),
        "marginal_coef": float(inner.coef_[0]),
        "oos_r2": float(r2_score(te[target], pred)),
    }


def neutralized_ic(df, factor, controls, target="cn_ret1", entry_lag=0):
    """先用本地控制变量残差化目标，再看美国因子对残差的 Spearman IC。"""
    y = forward_return(df[target], horizon=1, entry_lag=entry_lag)
    used = [c for c in controls if c in df.columns and c != factor]
    d = pd.concat([df[[factor] + used], y.rename("y")], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 80 or not used:
        return corr_ic(d[factor], d["y"], "spearman") if len(d) >= 20 else (np.nan, np.nan)
    resid = d["y"] - LinearRegression().fit(d[used], d["y"]).predict(d[used])
    return corr_ic(d[factor], resid, "spearman")
