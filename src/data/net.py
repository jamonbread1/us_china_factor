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


def fetch_stooq_csv(symbol: str, timeout: int = 20) -> pd.DataFrame:
    """Stooq 日线。symbol 例: usdcnh, gc.f, cl.f, gld.us, xlk.us"""
    url = f"https://stooq.com/q/d/l/?s={symbol.lower()}&i=d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    text = raw.decode("utf-8", errors="replace").strip()
    if not text or text.lower().startswith("<!") or "not found" in text.lower():
        raise RuntimeError(f"Stooq empty/invalid for {symbol}")
    df = pd.read_csv(io.StringIO(text))
    if df.empty:
        raise RuntimeError(f"Stooq empty for {symbol}")
    return df
