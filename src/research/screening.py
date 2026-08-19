from __future__ import annotations

import numpy as np
import pandas as pd


def bh_qvalues(pvalues) -> pd.Series:
    """Benjamini-Hochberg FDR q-value。"""
    p = pd.Series(pvalues, dtype=float)
    q = pd.Series(np.nan, index=p.index, dtype=float)
    mask = p.notna() & np.isfinite(p)
    if mask.sum() == 0:
        return q
    pv = p[mask].clip(lower=0.0, upper=1.0)
    n = len(pv)
    order = pv.argsort().to_numpy()
    ranked_index = pv.index.to_numpy()[order]
    ranked = pv.to_numpy()[order]
    qraw = ranked * n / np.arange(1, n + 1)
    qrev = np.minimum.accumulate(qraw[::-1])[::-1]
    q.loc[ranked_index] = np.clip(qrev, 0.0, 1.0)
    return q


def rank_factors(scores, stability, oos, backtest, marginal, acceptance, window=120):
    sp = scores.loc[scores["method"] == "spearman"].copy()
    stab = stability.loc[stability["window"] == window].copy()
    rename = {
        "mean": "rolling_ic_mean",
        "positive_ratio": "rolling_ic_positive_ratio",
        "std": "rolling_ic_std",
        "icir": "icir",
        "worst": "rolling_ic_worst",
    }
    stab = stab.rename(columns=rename)
    oos_h = oos.loc[oos["model"] == "Huber", ["factor", "oos_r2", "oos_mae"]].copy()
    keep_bt = [c for c in ["factor", "sharpe", "cagr", "max_drawdown", "hit_rate", "turnover"] if c in backtest.columns]
    keep_mg = [c for c in ["factor", "marginal_coef_scaled", "marginal_coef"] if c in marginal.columns]

    ranking = (
        sp.merge(stab[["factor"] + [c for c in rename.values() if c in stab.columns]], on="factor", how="left")
        .merge(oos_h, on="factor", how="left")
        .merge(backtest[keep_bt], on="factor", how="left")
        .merge(marginal[keep_mg], on="factor", how="left")
    )
    if "icir" not in ranking.columns:
        ranking["icir"] = ranking["rolling_ic_mean"] / ranking["rolling_ic_std"].replace(0, np.nan)
    ranking["fdr_q"] = bh_qvalues(ranking.get("p"))

    ranking["research_score"] = (
        ranking["ic"].abs().fillna(0) * 0.25
        + ranking["rolling_ic_mean"].abs().fillna(0) * 0.15
        + ranking["icir"].abs().clip(0, 3).fillna(0) / 3 * 0.15
        + ranking["rolling_ic_positive_ratio"].fillna(0) * 0.10
        + ranking["oos_r2"].clip(-1, 1).fillna(0) * 0.10
        + ranking["sharpe"].clip(-3, 3).fillna(0) / 3 * 0.15
        + ranking["hit_rate"].fillna(0) * 0.10
    )

    min_abs_ic = float(acceptance.get("min_abs_ic", 0.03))
    min_pos = float(acceptance.get("min_rolling_positive_ratio", 0.55))
    min_oos = float(acceptance.get("min_oos_r2", 0.0))
    min_sharpe = float(acceptance.get("min_sharpe_after_cost", 0.0))
    max_q = float(acceptance.get("max_fdr_q", 0.10))

    ranking["stable_candidate"] = (
        (ranking["ic"].abs() >= min_abs_ic)
        & (ranking["rolling_ic_positive_ratio"] >= min_pos)
        & (ranking["sharpe"] > min_sharpe)
        & (ranking["oos_r2"] >= min_oos)
        & (ranking["fdr_q"].fillna(1.0) <= max_q)
    )
    return ranking.sort_values("research_score", ascending=False).reset_index(drop=True)
