from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..reporting.report import write_research_report
from .factors import CN_CONTROL_FACTORS, build_factors
from .metrics import (
    corr_ic,
    ic_decay,
    lead_lag_matrix,
    multivariate_marginal_effect,
    neutralized_ic,
    oos_fit,
    regime_mask,
    rolling_ic,
    signal_backtest,
    stability_summary,
)
from .modeling import pairwise_corr_groups, walk_forward_combo_search
from .screening import rank_factors


def _aggregate_stability(data, factor, cfg, entry_lag):
    rows = []
    for w in cfg["research"]["rolling_windows"]:
        s = rolling_ic(data, factor, "cn_ret1", int(w), "spearman", horizon=1, entry_lag=entry_lag)
        z = stability_summary(s)
        rows.append({"factor": factor, "window": w, **z})
    return pd.DataFrame(rows)


def run_pipeline(master: pd.DataFrame, cfg: dict, out_dir: Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data, factors = build_factors(master)
    target = "cn_ret1"
    research = cfg.get("research", {})
    entry_lag = int(research.get("entry_lag", 0))
    methods = list(research.get("corr_methods", ["pearson", "spearman", "kendall"]))
    q = tuple(research.get("winsorize_q", [0.01, 0.99]))
    cost_bps = research.get("transaction_cost_bps", 8)
    oos_ratio = research.get("oos_ratio", 0.30)
    lags = tuple(research.get("lags", [-5, -3, -2, -1, 0, 1, 2, 3, 5]))
    horizons = tuple(research.get("horizons", [1, 2, 3, 5, 10]))

    print(f"[research] factors={len(factors)} rows={len(data):,} entry_lag={entry_lag}")

    for factor in factors:
        f = data[factor].replace([np.inf, -np.inf], np.nan)
        lo, hi = f.quantile(q[0]), f.quantile(q[1])
        data[factor] = f.clip(lo, hi)

    regimes = regime_mask(data)
    score_rows, decay_rows, lag_rows, oos_rows = [], [], [], []
    bt_rows, regime_rows, marginal_rows, stab_rows, neut_rows = [], [], [], [], []

    for i, factor in enumerate(factors, 1):
        if i == 1 or i % 10 == 0 or i == len(factors):
            print(f"[research] evaluate {i}/{len(factors)} {factor}")
        for method in methods:
            ic, p = corr_ic(data[factor], data[target].shift(-entry_lag), method)
            n_obs = int(pd.concat([data[factor], data[target].shift(-entry_lag)], axis=1).dropna().shape[0])
            score_rows.append({"factor": factor, "method": method, "ic": ic, "p": p, "n": n_obs})
        decay_rows.append(ic_decay(data, factor, target, horizons, entry_lag=entry_lag))
        lag_rows.append(lead_lag_matrix(data, factor, target, lags))
        stab_rows.append(_aggregate_stability(data, factor, cfg, entry_lag))
        oos_rows.append(oos_fit(data, factor, target, oos_ratio, entry_lag=entry_lag))
        marginal_rows.append(multivariate_marginal_effect(
            data, factor, CN_CONTROL_FACTORS, target, oos_ratio, entry_lag=entry_lag,
        ))
        nic, npval = neutralized_ic(data, factor, CN_CONTROL_FACTORS, target, entry_lag=entry_lag)
        neut_rows.append({"factor": factor, "neutralized_spearman_ic": nic, "neutralized_p": npval})
        bt_rows.append(signal_backtest(
            data, factor, target, 0.0, cost_bps,
            entry_lag=entry_lag, annual_days=research.get("annual_days", 252),
        ))
        for regime, mask in regimes.items():
            sub = data.loc[mask]
            ic, p = corr_ic(sub[factor], sub[target].shift(-entry_lag), "spearman")
            regime_rows.append({"factor": factor, "regime": regime, "ic": ic, "p": p, "n": int(mask.sum())})

    scores = pd.DataFrame(score_rows)
    decay = pd.concat(decay_rows, ignore_index=True) if decay_rows else pd.DataFrame()
    lags_df = pd.concat(lag_rows, ignore_index=True) if lag_rows else pd.DataFrame()
    stability = pd.concat(stab_rows, ignore_index=True) if stab_rows else pd.DataFrame()
    oos = pd.concat(oos_rows, ignore_index=True) if oos_rows else pd.DataFrame()
    backtest = pd.DataFrame(bt_rows)
    regime = pd.DataFrame(regime_rows)
    marginal = pd.DataFrame(marginal_rows)
    neutralized = pd.DataFrame(neut_rows)

    scores.to_csv(out_dir / "factor_scores.csv", index=False, encoding="utf-8-sig")
    decay.to_csv(out_dir / "factor_ic_decay.csv", index=False, encoding="utf-8-sig")
    lags_df.to_csv(out_dir / "lead_lag_matrix.csv", index=False, encoding="utf-8-sig")
    stability.to_csv(out_dir / "factor_stability.csv", index=False, encoding="utf-8-sig")
    oos.to_csv(out_dir / "oos_results.csv", index=False, encoding="utf-8-sig")
    backtest.to_csv(out_dir / "signal_backtest.csv", index=False, encoding="utf-8-sig")
    regime.to_csv(out_dir / "regime_analysis.csv", index=False, encoding="utf-8-sig")
    marginal.to_csv(out_dir / "marginal_us_effect.csv", index=False, encoding="utf-8-sig")
    neutralized.to_csv(out_dir / "neutralized_ic.csv", index=False, encoding="utf-8-sig")

    ranking = rank_factors(
        scores, stability, oos, backtest, marginal,
        cfg.get("acceptance", {}), window=120,
    )
    ranking = ranking.merge(neutralized, on="factor", how="left")
    ranking.to_csv(out_dir / "factor_ranking.csv", index=False, encoding="utf-8-sig")

    pool = [f for f in factors if f in data.columns]
    corr_keep, corr_drop, corr_matrix = pairwise_corr_groups(data, pool, threshold=0.85)
    if corr_matrix is not None and not corr_matrix.empty:
        corr_matrix.to_csv(out_dir / "factor_correlation_spearman.csv", encoding="utf-8-sig")
    dec_rows = [{"factor": f, "status": "kept"} for f in corr_keep] + [
        {"factor": f, "status": "dropped"} for f in corr_drop
    ]
    pd.DataFrame(dec_rows).to_csv(out_dir / "decorrelation_selection.csv", index=False, encoding="utf-8-sig")

    combo_cfg = cfg.get("walk_forward", {})
    print("[research] walk-forward combo search")
    combo = walk_forward_combo_search(
        data, pool, target=target,
        train_size=int(combo_cfg.get("train_size", 756)),
        test_size=int(combo_cfg.get("test_size", 126)),
        step=int(combo_cfg.get("step", 126)),
        max_combo=int(combo_cfg.get("max_combo", 3)),
        top_k=int(combo_cfg.get("top_k", 8)),
        min_ic=float(combo_cfg.get("min_ic", 0.03)),
        embargo=int(combo_cfg.get("embargo", 0)),
        n_jobs=int(combo_cfg.get("n_jobs", 1)),
        entry_lag=entry_lag,
    )
    combo.to_csv(out_dir / "walk_forward_combo_search.csv", index=False, encoding="utf-8-sig")
    if not combo.empty:
        combo_summary = (
            combo.groupby("factors", as_index=False)
            .agg(
                windows=("factors", "count"),
                mean_oos_r2=("oos_r2", "mean"),
                mean_direction_hit=("oos_direction_hit", "mean"),
                convergence_ratio=("converged", "mean"),
            )
            .sort_values(["mean_oos_r2", "mean_direction_hit"], ascending=False)
        )
        combo_summary.to_csv(out_dir / "walk_forward_combo_summary.csv", index=False, encoding="utf-8-sig")
    else:
        combo_summary = pd.DataFrame()

    write_research_report(out_dir, data, ranking, combo_summary)
    print(f"[research] done -> {out_dir}")
    return ranking
