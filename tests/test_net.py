import os

import pandas as pd

from src.data.net import (
    call_with_proxy_fallback,
    format_fetch_hint,
    looks_like_dropped_connection,
    looks_like_eastmoney,
    looks_like_proxy_error,
    without_proxy,
)
from src.data.providers import normalize_price


class _ProxyError(Exception):
    pass


def test_looks_like_proxy_error_from_akshare_message():
    msg = (
        "HTTPSConnectionPool(host='push2his.eastmoney.com', port=443): "
        "Max retries exceeded (Caused by ProxyError('Unable to connect to proxy', "
        "RemoteDisconnected('Remote end closed connection without response')))"
    )
    assert looks_like_proxy_error(RuntimeError(msg))
    assert looks_like_eastmoney(RuntimeError(msg))


def test_without_proxy_restores_env():
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"
    try:
        with without_proxy():
            assert "HTTPS_PROXY" not in os.environ
        assert os.environ["HTTPS_PROXY"] == "http://127.0.0.1:7890"
    finally:
        os.environ.pop("HTTPS_PROXY", None)


def test_call_retries_direct_after_proxy_error():
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] == 1:
            raise _ProxyError("Unable to connect to proxy")
        return pd.DataFrame({"ok": [1]})

    out = call_with_proxy_fallback(flaky)
    assert len(out) == 1
    assert state["n"] == 2


def test_format_hint_mentions_accelerator():
    hint = format_fetch_hint("gold", RuntimeError("ProxyError Unable to connect to proxy"))
    assert "--no-proxy" in hint


def test_remote_disconnect_is_eastmoney_drop():
    exc = RuntimeError("('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))")
    assert looks_like_dropped_connection(exc)
    hint = format_fetch_hint("usdcnh", exc)
    assert "--intl" in hint


def test_stooq_csv_normalizes():
    raw = pd.DataFrame({
        "Date": ["2024-01-02", "2024-01-03"],
        "Open": [1.0, 1.1],
        "High": [1.1, 1.2],
        "Low": [0.9, 1.0],
        "Close": [1.0, 1.1],
        "Volume": [0, 0],
    })
    out = normalize_price(raw, "usdcnh")
    assert round(out["usdcnh_ret1"].iloc[1], 6) == 0.1
