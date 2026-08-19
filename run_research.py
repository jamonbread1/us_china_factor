import argparse
from pathlib import Path

import yaml

from src.data.providers import DataCatalog
from src.research.pipeline import run_pipeline


def apply_fast_profile(cfg: dict) -> dict:
    """迭代调试用：减少相关方法和滚动窗口，缩小组合搜索。"""
    research = cfg.setdefault("research", {})
    research["rolling_windows"] = [60, 120]
    research["corr_methods"] = ["pearson", "spearman"]
    research["horizons"] = [1, 5]
    wf = cfg.setdefault("walk_forward", {})
    wf["top_k"] = 5
    wf["max_combo"] = 2
    return cfg


def main():
    p = argparse.ArgumentParser(description="CN-US factor research engine")
    p.add_argument("--config", default="config/default.yaml")
    p.add_argument("--offline", action="store_true", help="只用本地缓存，不再联网")
    p.add_argument("--data-only", action="store_true", help="只拉数并写成 master_dataset.csv")
    p.add_argument("--fast", action="store_true", help="更快的研究配置，便于迭代")
    p.add_argument("--output", default="output")
    p.add_argument("--workers", type=int, default=6, help="数据拉取线程数")
    p.add_argument(
        "--intl",
        action="store_true",
        help="不用东方财富。人民币/黄金/原油/美股 ETF 走 Stooq；指数走新浪；VIX 走 CBOE",
    )
    p.add_argument(
        "--no-proxy",
        action="store_true",
        help="忽略 HTTP(S)_PROXY。一般开着加速器拉 Stooq/新浪时不需要",
    )
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.fast:
        apply_fast_profile(cfg)

    prefer_intl = bool(args.intl or cfg.get("data", {}).get("prefer_intl", False))
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = DataCatalog(
        start_date=cfg["start_date"],
        end_date=cfg["end_date"],
        cache_dir=out_dir / "cache",
        offline=args.offline,
        max_workers=args.workers,
        no_proxy=args.no_proxy,
        prefer_intl=prefer_intl,
    )
    master = catalog.build_master(cfg)
    master.to_csv(out_dir / "master_dataset.csv", index=False, encoding="utf-8-sig")
    if args.data_only:
        print(f"Data ready: {len(master):,} rows -> {out_dir / 'master_dataset.csv'}")
        print("Next: python run_research.py --offline")
        return
    run_pipeline(master, cfg, out_dir)


if __name__ == "__main__":
    main()
