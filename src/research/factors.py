from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_div(num, den):
    return num / den.replace(0, np.nan)


def _add(factor_cols, *names):
    factor_cols.extend(names)


def build_factors(df: pd.DataFrame):
    x = df.copy()
    factor_cols = []

    # 美国主要股指隔夜 / 多周期动量
    for src, label in [
        ("sp500_ret1", "SP500"),
        ("nasdaq_ret1", "NASDAQ"),
        ("dow_ret1", "DOW"),
        ("ndx_ret1", "NDX"),
    ]:
        if src in x:
            x[f"F_{label}_OVERNIGHT"] = x[src]
            _add(factor_cols, f"F_{label}_OVERNIGHT")
            for w in [2, 3, 5, 10]:
                x[f"F_{label}_MOM_{w}"] = x[src].rolling(w).sum()
                _add(factor_cols, f"F_{label}_MOM_{w}")

    if "sp500_ret1" in x:
        x["F_SP500_ACCEL"] = x["sp500_ret1"].rolling(3).mean() - x["sp500_ret1"].rolling(10).mean()
        x["F_SP500_VOL_RATIO"] = _safe_div(x["sp500_ret1"].rolling(20).std(), x["sp500_ret1"].rolling(120).std())
        x["F_SP500_SHOCK"] = _safe_div(x["sp500_ret1"], x["sp500_ret1"].rolling(60).std())
        _add(factor_cols, "F_SP500_ACCEL", "F_SP500_VOL_RATIO", "F_SP500_SHOCK")

    if "nasdaq_ret1" in x and "dow_ret1" in x:
        x["F_US_GROWTH_VALUE"] = x["nasdaq_ret1"] - x["dow_ret1"]
        x["F_US_GROWTH_VALUE_MOM5"] = x["F_US_GROWTH_VALUE"].rolling(5).sum()
        _add(factor_cols, "F_US_GROWTH_VALUE", "F_US_GROWTH_VALUE_MOM5")

    # 波动率 / 风险冲击
    for prefix in ["vix", "qvix300", "qvix50", "qvix500"]:
        if f"{prefix}_close" in x:
            x[f"F_{prefix.upper()}_CHG"] = x[f"{prefix}_ret1"]
            x[f"F_{prefix.upper()}_LEVEL_Z"] = _safe_div(
                x[f"{prefix}_close"] - x[f"{prefix}_close"].rolling(120).mean(),
                x[f"{prefix}_close"].rolling(120).std(),
            )
            x[f"F_{prefix.upper()}_ACCEL"] = x[f"{prefix}_close"].pct_change(3, fill_method=None)
            _add(
                factor_cols,
                f"F_{prefix.upper()}_CHG",
                f"F_{prefix.upper()}_LEVEL_Z",
                f"F_{prefix.upper()}_ACCEL",
            )

    if "sp500_ret1" in x and "vix_ret1" in x:
        vix_z = _safe_div(
            x["vix_close"] - x["vix_close"].rolling(120).mean(),
            x["vix_close"].rolling(120).std(),
        ) if "vix_close" in x else x["vix_ret1"]
        x["F_SP500_X_VIXZ"] = x["sp500_ret1"] * vix_z
        high = (vix_z > 0).astype(float)
        x["F_SP500_HIVOL"] = x["sp500_ret1"] * high
        x["F_SP500_LOVOL"] = x["sp500_ret1"] * (1.0 - high)
        # 简单风险调整：美股收益对 VIX 变化的同步暴露
        x["F_SP500_RISK_ADJ"] = x["sp500_ret1"] + 0.1 * x["vix_ret1"]
        _add(factor_cols, "F_SP500_X_VIXZ", "F_SP500_HIVOL", "F_SP500_LOVOL", "F_SP500_RISK_ADJ")

    # CNH
    if "usdcnh_ret1" in x:
        x["F_USDCNH"] = x["usdcnh_ret1"]
        x["F_USDCNH_MOM_5"] = x["usdcnh_ret1"].rolling(5).sum()
        x["F_USDCNH_SHOCK"] = _safe_div(x["usdcnh_ret1"], x["usdcnh_ret1"].rolling(60).std())
        _add(factor_cols, "F_USDCNH", "F_USDCNH_MOM_5", "F_USDCNH_SHOCK")

    # 美国 10Y：收益率变化，而不是价格百分比
    if "us10y_close" in x:
        x["F_US10Y_DRET"] = x["us10y_close"].diff()
        x["F_US10Y_DRET_5"] = x["us10y_close"].diff(5)
        x["F_US10Y_LEVEL_Z"] = _safe_div(
            x["us10y_close"] - x["us10y_close"].rolling(120).mean(),
            x["us10y_close"].rolling(120).std(),
        )
        _add(factor_cols, "F_US10Y_DRET", "F_US10Y_DRET_5", "F_US10Y_LEVEL_Z")
        if "sp500_ret1" in x:
            x["F_SP500_X_RATES"] = x["sp500_ret1"] * x["F_US10Y_DRET"]
            _add(factor_cols, "F_SP500_X_RATES")

    # 黄金 / 原油（数据层已拉取，原先未进入因子池）
    for src, label in [("gold", "GOLD"), ("oil", "OIL")]:
        if f"{src}_ret1" in x:
            x[f"F_{label}_OVERNIGHT"] = x[f"{src}_ret1"]
            x[f"F_{label}_MOM_5"] = x[f"{src}_ret1"].rolling(5).sum()
            x[f"F_{label}_SHOCK"] = _safe_div(x[f"{src}_ret1"], x[f"{src}_ret1"].rolling(60).std())
            _add(factor_cols, f"F_{label}_OVERNIGHT", f"F_{label}_MOM_5", f"F_{label}_SHOCK")

    if "gold_ret1" in x and "sp500_ret1" in x:
        x["F_FLIGHT_TO_SAFETY"] = x["gold_ret1"] - x["sp500_ret1"]
        _add(factor_cols, "F_FLIGHT_TO_SAFETY")

    # 行业相对强弱
    pref_cols = [c for c in x.columns if c.startswith("pref_")]
    for c in pref_cols:
        label = c[5:].upper()
        x[f"F_US_{label}_PREF"] = x[c]
        x[f"F_US_{label}_PREF_MOM5"] = x[c].rolling(5).sum()
        _add(factor_cols, f"F_US_{label}_PREF", f"F_US_{label}_PREF_MOM5")

    # 行业隔夜：只保留科技 / 金融 / 能源，避免因子池无约束膨胀
    for name in ["tech", "financials", "energy"]:
        col = f"sector_{name}_ret1"
        if col in x:
            x[f"F_US_{name.upper()}_OVERNIGHT"] = x[col]
            _add(factor_cols, f"F_US_{name.upper()}_OVERNIGHT")

    # 美国指数内部离散度 / 一致性
    ix = [c for c in ["sp500_ret1", "nasdaq_ret1", "dow_ret1", "ndx_ret1"] if c in x]
    if len(ix) >= 2:
        x["F_US_INDEX_DISPERSION"] = x[ix].max(axis=1) - x[ix].min(axis=1)
        x["F_US_BREADTH_SIGN"] = np.sign(x[ix]).sum(axis=1) / len(ix)
        _add(factor_cols, "F_US_INDEX_DISPERSION", "F_US_BREADTH_SIGN")

    # 周末信息堆积：周一交易日 × 美股隔夜
    if "date" in x and "sp500_ret1" in x:
        monday = (pd.to_datetime(x["date"]).dt.dayofweek == 0).astype(float)
        x["F_SP500_MONDAY"] = x["sp500_ret1"] * monday
        _add(factor_cols, "F_SP500_MONDAY")

    # 中国自身 lag/control，全部基于已实现的 T-1，避免用到 T 日收益。
    if "cn_ret1" in x:
        cn_lag = x["cn_ret1"].shift(1)
        x["F_CN_LAG1"] = cn_lag
        x["F_CN_MOM_5"] = cn_lag.rolling(5).sum()
        x["F_CN_MOM_20"] = cn_lag.rolling(20).sum()
        x["F_CN_VOL_20"] = cn_lag.rolling(20).std()
        x["F_CN_SHOCK"] = _safe_div(cn_lag, cn_lag.rolling(60).std())
        _add(factor_cols, "F_CN_LAG1", "F_CN_MOM_5", "F_CN_MOM_20", "F_CN_VOL_20", "F_CN_SHOCK")

    return x, list(dict.fromkeys(factor_cols))


CN_CONTROL_FACTORS = ["F_CN_LAG1", "F_CN_MOM_5", "F_CN_MOM_20", "F_CN_VOL_20", "F_CN_SHOCK"]
