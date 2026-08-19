from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import io
import time
import urllib.request

import pandas as pd

from .net import (
    call_with_proxy_fallback,
    fetch_fred_csv,
    fetch_stooq_csv,
    fetch_yahoo_daily,
    format_fetch_hint,
    looks_like_dropped_connection,
    looks_like_eastmoney,
    looks_like_proxy_error,
)

try:
    import akshare as ak
except ImportError:  # 允许在未安装 AKShare 的环境运行纯算法单元测试
    ak = None


def retry(func, *args, tries=5, base_sleep=2.0, **kwargs):
    last = None
    for i in range(tries):
        try:
            out = func(*args, **kwargs)
            if out is None or getattr(out, "empty", False):
                raise RuntimeError("empty response")
            return out
        except Exception as exc:
            last = exc
            if i == tries - 1:
                raise
            # 对端主动掐线时继续连打只会更慢，最多再试一次。
            if looks_like_dropped_connection(exc) and i >= 1:
                raise
            time.sleep(base_sleep * (2 ** i))
    raise RuntimeError(last)


def normalize_price(df, prefix, date_col=None, price_col=None):
    cols = {str(c).lower(): c for c in df.columns}
    if date_col is None:
        date_col = cols.get("date") or cols.get("日期")
    if price_col is None:
        price_col = cols.get("close") or cols.get("最新价") or cols.get("收盘")
    if not date_col or not price_col:
        raise ValueError(f"Unsupported columns: {list(df.columns)}")
    out = df[[date_col, price_col]].copy()
    out.columns = ["date", "close"]
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna().drop_duplicates("date").sort_values("date")
    out[f"{prefix}_close"] = out["close"]
    out[f"{prefix}_ret1"] = out["close"].pct_change(fill_method=None)
    return out[["date", f"{prefix}_close", f"{prefix}_ret1"]].reset_index(drop=True)


def _require_ak():
    if ak is None:
        raise RuntimeError("AKShare 未安装，请先 pip install -r requirements.txt")
    return ak


class DataCatalog:
    def __init__(
        self,
        start_date,
        end_date,
        cache_dir: Path,
        offline=False,
        max_workers=6,
        no_proxy=False,
        prefer_intl=False,
    ):
        self.start = pd.Timestamp(start_date).normalize()
        self.end = pd.Timestamp(end_date).normalize()
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.max_workers = int(max_workers)
        self.no_proxy = bool(no_proxy)
        self.prefer_intl = bool(prefer_intl)

    def _slice(self, df):
        if df is None or getattr(df, "empty", True) or "date" not in df.columns:
            return df
        return df[(df["date"] >= self.start) & (df["date"] <= self.end)].copy()

    def _cache_covers(self, df) -> bool:
        if df is None or getattr(df, "empty", True) or "date" not in df.columns:
            return False
        last = pd.to_datetime(df["date"], errors="coerce").max()
        if pd.isna(last):
            return False
        # 周末 / 假日允许最多 4 个自然日缺口
        return last >= self.end - pd.Timedelta(days=4)

    def _call(self, fn, *args, **kwargs):
        return call_with_proxy_fallback(fn, *args, disable_proxy=self.no_proxy, **kwargs)

    def _get(self, name, fn, *args, tries=5, **kwargs):
        path = self.cache / f"{name}.pkl"
        if path.exists():
            try:
                old = pd.read_pickle(path)
            except Exception:
                old = None
            if old is not None and not getattr(old, "empty", True):
                if self.offline or self._cache_covers(old):
                    return old
        if self.offline:
            if path.exists():
                return pd.read_pickle(path)
            raise RuntimeError(f"offline 模式缺少缓存: {path}")
        df = retry(lambda: self._call(fn, *args, **kwargs), tries=tries)
        df.to_pickle(path)
        return df

    def _eastmoney_blocked(self, exc: BaseException) -> bool:
        return (
            looks_like_dropped_connection(exc)
            or looks_like_eastmoney(exc)
            or looks_like_proxy_error(exc)
        )

    def _stooq(self, cache_name, stooq_symbol, prefix):
        raw = self._get(cache_name, fetch_stooq_csv, stooq_symbol)
        return self._slice(normalize_price(raw, prefix))

    def _intl(self, prefix, yahoo_symbols, stooq_symbols=(), fred_id=None):
        """国际源：Yahoo -> Stooq 现货/ETF -> 可选 FRED。不走东财。"""
        errors = []
        for ys in yahoo_symbols:
            try:
                print(f"[data] {prefix} via Yahoo {ys}")
                key = f"{prefix}_yh_{ys.replace('=', '_').replace('.', '_')}"
                raw = self._get(key, fetch_yahoo_daily, ys, self.start, self.end, tries=2)
                return self._slice(normalize_price(raw, prefix))
            except Exception as exc:
                errors.append(f"yahoo {ys}: {exc}")
        for ss in stooq_symbols:
            try:
                print(f"[data] {prefix} via Stooq {ss}")
                return self._stooq(f"{prefix}_stooq_{ss.replace('.', '_')}", ss, prefix)
            except Exception as exc:
                errors.append(f"stooq {ss}: {exc}")
        if fred_id:
            try:
                print(f"[data] {prefix} via FRED {fred_id}")
                raw = self._get(f"{prefix}_fred_{fred_id}", fetch_fred_csv, fred_id, tries=2)
                return self._slice(normalize_price(raw, prefix))
            except Exception as exc:
                errors.append(f"fred {fred_id}: {exc}")
        raise RuntimeError(" ; ".join(errors))

    def aligned_source(self, target, source, value_cols=None):
        """A 股 T 日只合并严格早于 T 的源市场数据，禁止同日/未来对齐。"""
        t = target.sort_values("date").copy()
        s = source.sort_values("date").copy().rename(columns={"date": "__source_date"})
        out = pd.merge_asof(
            t, s, left_on="date", right_on="__source_date",
            direction="backward", allow_exact_matches=False,
        )
        out["date_source"] = out["__source_date"]
        out.drop(columns=["__source_date"], inplace=True)
        return out

    def us_index(self, symbol, name):
        raw = self._get(name, _require_ak().index_us_stock_sina, symbol=symbol)
        return self._slice(normalize_price(raw, name))

    def us_stock(self, symbol, name):
        if self.prefer_intl:
            return self._intl(name, [symbol], [f"{symbol.lower()}.us"])
        try:
            raw = self._get(
                name, _require_ak().stock_us_hist, symbol=symbol, period="daily",
                start_date=self.start.strftime("%Y%m%d"),
                end_date=self.end.strftime("%Y%m%d"),
                adjust="",
                tries=2,
            )
            return self._slice(normalize_price(raw, name))
        except Exception as exc:
            print(f"[data] {name} eastmoney failed, fallback intl {symbol}: {exc}")
            return self._intl(name, [symbol], [f"{symbol.lower()}.us"])

    def cn_hs300(self):
        try:
            raw = self._get("hs300", _require_ak().stock_zh_index_daily, symbol="sh000300")
        except Exception:
            raw = self._get(
                "hs300_tx", _require_ak().stock_zh_index_daily_tx, symbol="sh000300",
                start_date=self.start.strftime("%Y%m%d"),
                end_date=self.end.strftime("%Y%m%d"),
            )
        return self._slice(normalize_price(raw, "cn"))

    def fx_usdcnh(self):
        if self.prefer_intl:
            return self._intl("usdcnh", ["USDCNH=X", "CNH=X"], ["usdcnh"])
        try:
            raw = self._get("usdcnh", _require_ak().forex_hist_em, symbol="USDCNH", tries=2)
            return self._slice(normalize_price(raw, "usdcnh", date_col="日期", price_col="最新价"))
        except Exception as exc:
            print(f"[data] usdcnh eastmoney failed, fallback intl: {exc}")
            return self._intl("usdcnh", ["USDCNH=X", "CNH=X"], ["usdcnh"])

    def us10y(self):
        raw = self._get("us10y", _require_ak().bond_gb_us_sina, symbol="美国10年期国债")
        return self._slice(normalize_price(raw, "us10y"))

    def vix(self):
        """VIX: 本地缓存 -> CBOE 官方 CSV -> DataHub 镜像；不依赖 Yahoo。"""
        path = self.cache / "vix.pkl"
        if path.exists():
            try:
                old = pd.read_pickle(path)
                if old is not None and not old.empty and (self.offline or self._cache_covers(old)):
                    return self._slice(old)
            except Exception:
                pass
        if self.offline:
            raise RuntimeError("offline 模式缺少 VIX 缓存")

        def _download(url):
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if self.no_proxy else urllib.request.build_opener()
            with opener.open(req, timeout=20) as resp:
                return pd.read_csv(io.BytesIO(resp.read()))

        urls = [
            "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
            "https://datahub.io/core/finance-vix/_r/-/data/vix-daily.csv",
        ]
        last = None
        for url in urls:
            try:
                raw = self._call(_download, url)
                out = normalize_price(
                    raw, "vix",
                    date_col="DATE" if "DATE" in raw.columns else "date",
                    price_col="CLOSE" if "CLOSE" in raw.columns else "close",
                )
                out.to_pickle(path)
                return self._slice(out)
            except Exception as exc:
                last = exc
        raise RuntimeError(f"VIX external sources unavailable: {last}")

    def commodity_proxy(self, symbol, name):
        """黄金/原油：Yahoo 期货或 ETF，不用东财，也不用 Stooq 期货（官方禁 CSV）。"""
        yahoo = {"gold": ["GC=F", "GLD"], "oil": ["CL=F", "USO"]}[name]
        stooq = {"gold": ["xauusd", "gld.us"], "oil": ["uso.us"]}[name]
        fred = {"gold": None, "oil": "DCOILWTICO"}[name]
        if self.prefer_intl:
            return self._intl(name, yahoo, stooq, fred_id=fred)
        try:
            raw = self._get(f"{name}_global", _require_ak().futures_global_hist_em, symbol=symbol, tries=2)
            out = normalize_price(raw, name, date_col="日期", price_col="最新价")
            return self._slice(out)
        except Exception as exc:
            print(f"[data] {name} eastmoney futures failed, fallback intl: {exc}")
            return self._intl(name, yahoo, stooq, fred_id=fred)

    def qvix_300(self):
        raw = self._get("qvix300", _require_ak().index_option_300index_qvix, tries=2)
        return self._slice(normalize_price(raw, "qvix300"))

    def qvix_50(self):
        raw = self._get("qvix50", _require_ak().index_option_50etf_qvix, tries=2)
        return self._slice(normalize_price(raw, "qvix50"))

    def qvix_500(self):
        raw = self._get("qvix500", _require_ak().index_option_500etf_qvix, tries=2)
        return self._slice(normalize_price(raw, "qvix500"))

    def _fetch_one(self, kind, name, spec, cfg):
        if kind == "us_index":
            return name, self.us_index(spec, name)
        if name == "usdcnh" and spec:
            return name, self.fx_usdcnh()
        if name == "us10y" and spec:
            return name, self.us10y()
        if name == "qvix300" and spec:
            return name, self.qvix_300()
        if name == "qvix50" and spec:
            return name, self.qvix_50()
        if name == "qvix500" and spec:
            return name, self.qvix_500()
        if name == "vix" and spec:
            return name, self.vix()
        if name == "gold" and spec:
            return name, self.commodity_proxy(cfg.get("special", {}).get("gold_symbol", "GC00Y"), "gold")
        if name == "oil" and spec:
            return name, self.commodity_proxy(cfg.get("special", {}).get("oil_symbol", "CL00Y"), "oil")
        return name, None

    def _merge_source(self, master, name, src):
        src = src[["date", f"{name}_close", f"{name}_ret1"]]
        aligned = self.aligned_source(master, src)
        aligned.rename(columns={"date_source": f"{name}_date_source"}, inplace=True)
        return aligned

    def build_master(self, cfg):
        if self.no_proxy:
            print("[data] --no-proxy: ignore HTTP(S)_PROXY for this run")
        if self.prefer_intl:
            print("[data] --intl: skip Eastmoney; use Sina + CBOE + Yahoo")
        cn = self.cn_hs300()[["date", "cn_close", "cn_ret1"]].sort_values("date")
        jobs = []
        for name, symbol in cfg.get("us", {}).items():
            jobs.append(("us_index", name, symbol))
        special = cfg.get("special", {})
        for key in ["usdcnh", "us10y", "qvix300", "qvix50", "qvix500", "vix", "gold", "oil"]:
            jobs.append(("special", key, special.get(key, True)))

        fetched = {}
        workers = max(1, min(self.max_workers, len(jobs)))
        print(f"[data] fetching {len(jobs)} series with {workers} workers")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(self._fetch_one, kind, name, spec, cfg): name for kind, name, spec in jobs}
            for fut in as_completed(futs):
                name = futs[fut]
                try:
                    key, src = fut.result()
                    if src is not None and not src.empty:
                        fetched[key] = src
                        print(f"[data] ok {key} n={len(src)}")
                    else:
                        print(f"[data] skip {name}: empty")
                except Exception as exc:
                    print(format_fetch_hint(name, exc))

        master = cn.copy()
        for _kind, name, _spec in jobs:
            if name in fetched:
                master = self._merge_source(master, name, fetched[name])

        if cfg.get("sector_etfs", {}).get("enabled", True):
            symbols = list(cfg["sector_etfs"]["symbols"].items())
            sector_src = {}
            with ThreadPoolExecutor(max_workers=max(1, min(self.max_workers, len(symbols) or 1))) as ex:
                futs = {
                    ex.submit(self.us_stock, etf, f"sector_{name}"): name
                    for etf, name in symbols
                }
                for fut in as_completed(futs):
                    name = futs[fut]
                    try:
                        src = fut.result()
                        sector_src[name] = src
                        print(f"[data] ok sector_{name} n={len(src)}")
                    except Exception as exc:
                        print(format_fetch_hint(f"sector_{name}", exc))
            for _etf, name in symbols:
                if name in sector_src:
                    src = sector_src[name][["date", f"sector_{name}_close", f"sector_{name}_ret1"]]
                    master = self.aligned_source(master, src)
                    master.rename(columns={"date_source": f"sector_{name}_date_source"}, inplace=True)

        sector_cols = [c for c in master.columns if c.startswith("sector_") and c.endswith("_ret1")]
        if len(sector_cols) >= 4:
            x = master[sector_cols]
            groups = cfg["sector_etfs"]["groups"]
            for factor_name, spec in groups.items():
                a = [f"sector_{v}_ret1" for v in spec["long"] if f"sector_{v}_ret1" in x]
                b = [f"sector_{v}_ret1" for v in spec["short"] if f"sector_{v}_ret1" in x]
                if a and b:
                    master[f"pref_{factor_name}"] = x[a].mean(axis=1) - x[b].mean(axis=1)

        master = master.dropna(subset=["cn_ret1"]).sort_values("date").reset_index(drop=True)
        date_cols = [c for c in master.columns if c.endswith("_date_source")]
        for c in date_cols:
            d = pd.to_datetime(master[c], errors="coerce")
            bad = d.notna() & (d >= master["date"])
            if bad.any():
                raise AssertionError(f"Look-ahead detected: {c}, rows={int(bad.sum())}")
        return master
