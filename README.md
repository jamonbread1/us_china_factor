# CN-US Market Research Engine

面向中国服务器的中美市场影响因子研究工程。重点不是“标普和沪深 300 的全样本相关”，而是在 **无未来函数** 约束下做因子挖掘、稳定性检验和 Walk-forward 组合验收。

## 研究问题怎么拆

1. **时间正确性**：A 股 T 日只能使用 T 日开盘前已经完成的美国市场数据（`merge_asof` + 禁止同日匹配）。
2. **领先滞后**：检验 -5/-3/-2/-1/0/+1/+2/+3/+5。
3. **多周期影响**：未来 1/2/3/5/10 个交易日的 **前向** 持有期 IC 衰减。
4. **影响因子**：美股指数、动量、波动、冲击、VIX/QVIX、CNH、美债、黄金原油、行业偏好、风险交互。
5. **本地控制**：中国自身前一日收益、5/20 日动量、波动和冲击；并计算中性化 IC。
6. **稳定性**：20/60/120/252 日 Rolling Spearman IC、正 IC 占比、ICIR、最差窗口。
7. **Regime**：A 股高低波动 / 牛熊，以及美股高低波动。
8. **OOS**：最后 30% 时间序列样本只做验收，不随机打乱。
9. **成本后信号**：隔夜信息已知后交易当日 A 股，并计入换手成本。
10. **多重检验**：Spearman p 值做 BH-FDR，避免因子池变大后的假阳性。
11. **组合搜索**：训练窗筛选 → 去冗余 → 正交化 → 1~3 因子枚举 → embargo 后 OOS。

## 相对上一版的优化

- 修复 `factor_ic_decay` / Rolling IC 把未来收益做成“回看滚动和”的错误。
- 修复 `signal_backtest` 默认交易 **次日**（隔夜美股应对应当日 A 股）。
- 修复 `HuberRegressor` 未导入、`marginal_coef_scaled` 列不存在导致排序崩溃。
- 黄金 / 原油 / VIX 交互 / 避险价差进入因子池（数据原先拉了但没用）。
- Rolling Spearman IC 改为滑动窗口向量化，避免逐日 `scipy.stats`。
- 缓存会检查是否覆盖到 `end_date`，避免永远吃过期 pickle。
- 数据源并行拉取；Walk-forward 可配置 `n_jobs` 与 `embargo`。
- 增加 `--fast` 迭代档，方便先验证链路再跑全量。

## 中国服务器策略

默认优先 AKShare 国内数据接口，并用本地 pickle 缓存减少重复访问。VIX 走 Cboe 官方历史文件，失败则 DataHub 镜像，不使用 Yahoo。

## 运行

```bash
pip install -r requirements.txt
python run_research.py
```

首次联网抓取后：

```bash
python run_research.py --offline
```

快速迭代（更少窗口 / 更小组合）：

```bash
python run_research.py --offline --fast
```

只更新数据：

```bash
python run_research.py --data-only
```

开着加速器、不用东方财富（推荐你现在的环境）：

```bash
python run_research.py --intl --data-only
python run_research.py --offline
```

`--intl` 的数据源：沪深300/美股指数/美债走新浪，VIX 走 CBOE，人民币/黄金/原油/行业 ETF 走 Yahoo（Stooq 期货本身不提供 CSV）。QVIX 仍会试一次，失败就跳过。数据进 `output/cache/` 和 `output/master_dataset.csv` 后，`--offline` 只做计算。

测试：

```bash
pytest -q
```

## 输出

- `master_dataset.csv`：带 source date 的审计数据
- `factor_scores.csv`：Pearson / Spearman / Kendall
- `lead_lag_matrix.csv`：领先滞后矩阵
- `factor_ic_decay.csv`：前向持有期 IC
- `factor_stability.csv`：Rolling IC 稳定性与 ICIR
- `regime_analysis.csv`：市场状态下的条件 IC
- `marginal_us_effect.csv`：控制中国本地变量后的美国边际影响
- `neutralized_ic.csv`：目标残差化后的因子 IC
- `oos_results.csv`：时间序列 OOS 回归
- `signal_backtest.csv`：成本后信号表现
- `factor_ranking.csv`：含 FDR q 值的候选排序
- `walk_forward_combo_search.csv` / `walk_forward_combo_summary.csv`
- `research_report.md`：自动研究报告

## 验收原则

`abs(IC) >= 0.03` 只是候选门槛。进入后续研究需要同时满足稳定性、FDR、OOS、成本后收益，以及跨 Regime 的合理性。`stable_candidate=True` 不是实盘许可。
