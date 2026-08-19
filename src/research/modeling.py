from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def robust_huber():
    # 先标准化再做 Huber，显著降低不同量纲导致的优化困难。
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", HuberRegressor(
            epsilon=1.35,
            alpha=1e-4,
            max_iter=3000,
            tol=1e-7,
        )),
    ])


def fit_oos(train_x, train_y, test_x, test_y, model_name="Huber"):
    model = robust_huber() if model_name == "Huber" else Pipeline([
        ("scale", StandardScaler()), ("model", LinearRegression())
    ])
    model.fit(train_x, train_y)
    pred = model.predict(test_x)
    inner = model.named_steps["model"]
    return {
        "model": model_name,
        "oos_r2": float(r2_score(test_y, pred)),
        "oos_mae": float(mean_absolute_error(test_y, pred)),
        "converged": bool(getattr(inner, "n_iter_", 0) < inner.max_iter)
        if model_name == "Huber" else True,
        "n_iter": int(getattr(inner, "n_iter_", 0)) if model_name == "Huber" else 0,
        "model_obj": model,
    }


def pairwise_corr_groups(df, factors, threshold=0.85):
    factors = [f for f in factors if f in df.columns]
    if not factors:
        return [], [], pd.DataFrame()
    corr = df[factors].corr(method="spearman")
    keep = []
    dropped = []
    for f in factors:
        too_close = any(abs(corr.loc[f, k]) >= threshold for k in keep)
        if too_close:
            dropped.append(f)
        else:
            keep.append(f)
    return keep, dropped, corr


def orthogonalize_train_test(train: pd.DataFrame, test: pd.DataFrame, factors):
    """只用 train 拟合残差化关系，再转换 train/test，避免正交化泄漏。"""
    tr = train.copy()
    te = test.copy()
    out_names = []
    for i, f in enumerate(factors):
        name = f"O_{f}"
        if i == 0:
            tr[name] = tr[f]
            te[name] = te[f]
        else:
            prev = [f"O_{p}" for p in factors[:i]]
            d = tr[[f] + prev].replace([np.inf, -np.inf], np.nan).dropna()
            if len(d) < max(100, len(prev) * 30):
                tr[name] = tr[f]
                te[name] = te[f]
            else:
                model = LinearRegression().fit(d[prev], d[f])
                tr[name] = np.nan
                te[name] = np.nan
                tr.loc[d.index, name] = d[f] - model.predict(d[prev])
                valid = te[prev + [f]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(valid):
                    te.loc[valid.index, name] = valid[f] - model.predict(valid[prev])
        out_names.append(name)
    return tr, te, out_names, out_names


def _score_window(payload):
    tr, te, factor_pool, target, max_combo, top_k, min_ic = payload
    scored = []
    for f in factor_pool:
        if f not in tr.columns:
            continue
        d = tr[[f, target]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(d) < 150:
            continue
        ic = d[f].corr(d[target], method="spearman")
        if pd.notna(ic):
            scored.append((f, float(ic)))
    scored.sort(key=lambda z: abs(z[1]), reverse=True)
    candidates = [f for f, ic in scored if abs(ic) >= min_ic][:top_k]
    if not candidates:
        return []
    keep, _dropped, _corr = pairwise_corr_groups(tr, candidates, threshold=0.85)
    if not keep:
        return []
    tr_ortho, te_ortho, _, _ = orthogonalize_train_test(tr, te, keep)
    ic_map = dict(scored)
    rows = []
    for k in range(1, min(max_combo, len(keep)) + 1):
        for combo in itertools.combinations(range(len(keep)), k):
            raw_names = [keep[i] for i in combo]
            cols = [f"O_{f}" for f in raw_names]
            trd = tr_ortho[cols + [target]].replace([np.inf, -np.inf], np.nan).dropna()
            ted = te_ortho[cols + [target]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(trd) < 150 or len(ted) < 30:
                continue
            fit = fit_oos(trd[cols], trd[target], ted[cols], ted[target], "Huber")
            pred = fit["model_obj"].predict(ted[cols])
            direction = np.mean(np.sign(pred) == np.sign(ted[target].to_numpy()))
            rows.append({
                "window_start": tr.index[0],
                "window_train_end": tr.index[-1],
                "window_test_end": te.index[-1],
                "combo_size": k,
                "factors": "|".join(raw_names),
                "factors_orthogonalized": "|".join(cols),
                "train_ic_mean": float(np.nanmean([ic_map.get(f, np.nan) for f in raw_names])),
                "oos_r2": fit["oos_r2"],
                "oos_mae": fit["oos_mae"],
                "oos_direction_hit": float(direction),
                "converged": fit["converged"],
                "n_iter": fit["n_iter"],
            })
    return rows


def walk_forward_combo_search(
    df,
    factor_pool,
    target="cn_ret1",
    train_size=756,
    test_size=126,
    step=126,
    max_combo=3,
    top_k=8,
    min_ic=0.03,
    embargo=0,
    n_jobs=1,
    entry_lag=0,
):
    """滚动 Walk-forward 组合搜索。

    每个窗口：
    1) 只用窗口训练段筛选高 IC 因子；
    2) 对候选因子去高度相关；
    3) 对保留因子正交化；
    4) 枚举 1~max_combo 因子组合；
    5) 用训练段拟合稳健回归；
    6) 只在之后 test 段评价。
    embargo 用于在训练和测试之间留出间隔，降低滚动因子重叠带来的泄漏。
    """
    work = df.copy()
    if int(entry_lag) != 0:
        work[target] = work[target].shift(-int(entry_lag))
    n = len(work)
    train_size, test_size, step, embargo = int(train_size), int(test_size), int(step), int(embargo)
    payloads = []
    start = 0
    while start + train_size + embargo + test_size <= n:
        tr = work.iloc[start:start + train_size].copy()
        te = work.iloc[start + train_size + embargo:start + train_size + embargo + test_size].copy()
        payloads.append((tr, te, list(factor_pool), target, int(max_combo), int(top_k), float(min_ic)))
        start += step

    all_rows = []
    if int(n_jobs) > 1 and len(payloads) > 1:
        with ProcessPoolExecutor(max_workers=int(n_jobs)) as ex:
            for rows in ex.map(_score_window, payloads):
                all_rows.extend(rows)
    else:
        for payload in payloads:
            all_rows.extend(_score_window(payload))
    return pd.DataFrame(all_rows)
