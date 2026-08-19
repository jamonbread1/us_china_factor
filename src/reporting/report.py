from __future__ import annotations

from pathlib import Path

import pandas as pd


def df_to_markdown(df: pd.DataFrame, max_rows: int = 20) -> str:
    view = df.head(max_rows).copy()
    try:
        return view.to_markdown(index=False)
    except Exception:
        cols = list(view.columns)
        header = "| " + " | ".join(map(str, cols)) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        lines = [header, sep]
        for _, row in view.iterrows():
            cells = []
            for c in cols:
                val = row[c]
                if pd.isna(val):
                    cells.append("")
                elif isinstance(val, float):
                    cells.append(f"{val:.4f}")
                else:
                    cells.append(str(val))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)


def write_research_report(out_dir: Path, data: pd.DataFrame, ranking: pd.DataFrame, combo_summary: pd.DataFrame):
    n_pass = int(ranking["stable_candidate"].fillna(False).sum()) if "stable_candidate" in ranking.columns else 0
    top = ranking.head(20)
    combo_block = df_to_markdown(combo_summary.head(15)) if combo_summary is not None and not combo_summary.empty else "_无有效 Walk-forward 组合_"
    report = [
        "# 中美市场影响因子深度研究报告",
        "",
        f"- 样本：{len(data):,}",
        f"- 日期：{pd.to_datetime(data['date']).min().date()} ~ {pd.to_datetime(data['date']).max().date()}",
        "- 时间对齐：A股 T 日只使用 T 日开盘前已经完成的美国交易日。",
        "- 研究验证：全样本 + 多滞后 + 前向 IC 衰减 + Rolling IC + Regime + 时间序列 OOS + 成本后信号。",
        "- 多重检验：Spearman p 值做 Benjamini-Hochberg FDR，进入候选需通过 q 值门槛。",
        "- 组合研究：训练窗 Spearman 去相关（85%）→ 训练窗正交化 → Walk-forward 枚举 → embargo 后 OOS。",
        f"- 通过稳定性门槛的因子数：{n_pass}",
        "",
        "## 推荐候选因子",
        df_to_markdown(top),
        "",
        "## Walk-forward 组合摘要",
        combo_block,
        "",
        "## 研究解释",
        "- `stable_candidate=True` 不是实盘许可，而是进入人工复核 / 更严格 Walk-forward 的候选集合。",
        "- 单纯高 Pearson 不作为通过条件；优先关注 Spearman IC、ICIR、FDR、OOS 和成本后收益。",
        "- `marginal_coef_scaled` 用于回答：控制中国自身趋势/波动后，美国因子是否仍有独立解释力。",
        "- `lead_lag_matrix.csv` 用于识别真正领先关系，而不是把同步相关误当成预测关系。",
        "- `factor_ic_decay.csv` 的持有期收益是 **前向** 累加，不再误用滚动窗口回看。",
        "- `walk_forward_combo_search.csv` 按时间滚动，训练与测试之间可设置 embargo。",
    ]
    (out_dir / "research_report.md").write_text("\n".join(report), encoding="utf-8")
