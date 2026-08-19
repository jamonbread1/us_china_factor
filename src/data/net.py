from __future__ import annotations

from contextlib import contextmanager
import io
import os
import urllib.request

import pandas as pd


PROXY_ENV_KEYS = (
    "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
    "all_proxy", "ALL_PROXY", "no_proxy", "NO_PROXY",
)

# 东财域名：日本节点 / 系统代理经常被对端直接断开。
EASTMONEY_HINT_HOSTS = ("eastmoney.com", "push2his.", "push2.eastmoney")


def looks_like_proxy_error(exc: BaseException) -> bool:
    text = str(exc)
    lowered = text.lower()
    tokens = (
        "proxyerror",
        "unable to connect to proxy",
        "proxy connection",
        "cannot connect to proxy",
        "tunnel connection failed",
        "proxyerror(",
    )
    if any(tok in lowered for tok in tokens):
        return True
    cur: BaseException | None = exc
    seen = 0
    while cur is not None and seen < 6:
        name = type(cur).__name__.lower()
        if "proxy" in name:
            return True
        cur = cur.__cause__ or cur.__context__
        seen += 1
    return False


def looks_like_dropped_connection(exc: BaseException) -> bool:
    """东财常见手法：连上后直接掐连接，错误里不一定带 eastmoney 字样。"""
    text = str(exc).lower()
    tokens = (
        "remotedisconnected",
        "connection aborted",
        "remote end closed connection",
        "connection reset by peer",
        "protocolerror",
    )
    if any(tok in text for tok in tokens):
        return True
    cur: BaseException | None = exc
    seen = 0
    while cur is not None and seen < 6:
        name = type(cur).__name__.lower()
        if name in {"remotedisconnected", "protocolerror", "connectionreseterror"}:
            return True
        cur = cur.__cause__ or cur.__context__
        seen += 1
    return False


def looks_like_eastmoney(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(host in text for host in EASTMONEY_HINT_HOSTS)


def format_fetch_hint(name: str, exc: BaseException) -> str:
    bits = [f"[WARN] skip {name}: {exc}"]
    if looks_like_proxy_error(exc):
        bits.append(
            "[hint] 仍在走系统代理。可关加速器，或: python run_research.py --no-proxy"
        )
    elif looks_like_dropped_connection(exc) or looks_like_eastmoney(exc):
        bits.append(
            "[hint] 东财主动断开（不是因子代码问题）。关加速器后仍如此，通常是海外 IP "
            "或并发风控。人民币/黄金/原油请用国际源: python run_research.py --intl"
        )
    return "\n".join(bits)


@contextmanager
def without_proxy():
    saved = {key: os.environ.pop(key) for key in PROXY_ENV_KEYS if key in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def call_with_proxy_fallback(fn, *args, disable_proxy=False, **kwargs):
    """先按当前代理请求；若是 ProxyError，再直连重试一次。"""
    if disable_proxy:
        with without_proxy():
            return fn(*args, **kwargs)
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        if not looks_like_proxy_error(exc):
            raise
        with without_proxy():
            return fn(*args, **kwargs)


_UA = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}


def fetch_stooq_csv(symbol: str, timeout: int = 20) -> pd.DataFrame:
    """Stooq 日线。期货（gc.f/cl.f）官方不允许 CSV，不要走这条。"""
    symbol = symbol.lower()
    urls = [
        f"https://stooq.com/q/d/l/?s={symbol}&i=d",
        f"https://stooq.pl/q/d/l/?s={symbol}&i=d",
    ]
    last = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={**_UA, "Referer": "https://stooq.com/"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            text = raw.decode("utf-8", errors="replace").strip()
            preview = " ".join(text.split())[:120]
            lowered = text.lower()
            if (
                not text
                or lowered.startswith("<")
                or "not found" in lowered
                or "exceeded" in lowered
                or "no data" in lowered
            ):
                last = RuntimeError(f"Stooq rejected {symbol}: {preview or 'empty'}")
                continue
            df = pd.read_csv(io.StringIO(text))
            if df.empty or len(df.columns) < 2:
                last = RuntimeError(f"Stooq empty table for {symbol}: {preview}")
                continue
            return df
        except Exception as exc:
            last = exc
    raise RuntimeError(last)


def parse_yahoo_chart(payload: dict) -> pd.DataFrame:
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise RuntimeError(f"Yahoo error: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise RuntimeError("Yahoo chart result empty")
    result = results[0]
    ts = result.get("timestamp") or []
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    close = quote.get("close") or (result.get("indicators") or {}).get("adjclose", [{}])[0].get("adjclose")
    if not ts or close is None:
        raise RuntimeError("Yahoo chart missing timestamp/close")
    out = pd.DataFrame({"Date": pd.to_datetime(ts, unit="s", utc=True).tz_localize(None).normalize(), "Close": close})
    return out.dropna()


def fetch_yahoo_daily(symbol: str, start=None, end=None, timeout: int = 20) -> pd.DataFrame:
    """Yahoo v8 chart，开加速器时通常比东财/Stooq 期货更稳。"""
    encoded = urllib.parse.quote(symbol, safe="")
    if start is None:
        query = "interval=1d&range=max"
    else:
        p1 = int(pd.Timestamp(start).timestamp())
        p2 = int((pd.Timestamp(end) + pd.Timedelta(days=3)).timestamp())
        query = f"period1={p1}&period2={p2}&interval=1d"
    last = None
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/{encoded}?{query}"
        try:
            req = urllib.request.Request(url, headers={**_UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            df = parse_yahoo_chart(payload)
            if df.empty:
                raise RuntimeError("Yahoo parsed empty")
            return df
        except Exception as exc:
            last = exc
    raise RuntimeError(f"Yahoo failed for {symbol}: {last}")


def fetch_fred_csv(series_id: str, timeout: int = 20) -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        df = pd.read_csv(io.BytesIO(resp.read()))
    if df.empty or len(df.columns) < 2:
        raise RuntimeError(f"FRED empty for {series_id}")
    df = df.rename(columns={df.columns[0]: "Date", df.columns[1]: "Close"})
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    return df.dropna()
