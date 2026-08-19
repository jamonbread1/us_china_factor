from pathlib import Path

import pandas as pd

from src.data.net import parse_yahoo_chart
from src.data.providers import DataCatalog


def _ohlc_frame():
    return pd.DataFrame({
        "Date": ["2024-01-02", "2024-01-03", "2024-01-04"],
        "Open": [1.0, 1.1, 1.2],
        "High": [1.1, 1.2, 1.3],
        "Low": [0.9, 1.0, 1.1],
        "Close": [1.0, 1.1, 1.2],
        "Volume": [0, 0, 0],
    })


def test_parse_yahoo_chart():
    payload = {
        "chart": {
            "result": [{
                "timestamp": [1704153600, 1704240000],
                "indicators": {"quote": [{"close": [10.0, 11.0]}]},
            }],
            "error": None,
        }
    }
    out = parse_yahoo_chart(payload)
    assert list(out["Close"]) == [10.0, 11.0]


def test_prefer_intl_uses_yahoo_not_eastmoney(monkeypatch, tmp_path):
    called = []

    def fake_yahoo(symbol, start=None, end=None, timeout=20):
        called.append(symbol)
        return _ohlc_frame()

    def boom(*_a, **_k):
        raise AssertionError("eastmoney/akshare should not be called in --intl")

    monkeypatch.setattr("src.data.providers.fetch_yahoo_daily", fake_yahoo)
    monkeypatch.setattr("src.data.providers._require_ak", boom)

    cat = DataCatalog("2024-01-01", "2024-01-10", Path(tmp_path), prefer_intl=True)
    fx = cat.fx_usdcnh()
    gold = cat.commodity_proxy("GC00Y", "gold")
    etf = cat.us_stock("XLK", "sector_tech")

    assert called[0] == "USDCNH=X"
    assert "GC=F" in called
    assert "XLK" in called
    assert "usdcnh_ret1" in fx.columns
    assert "gold_ret1" in gold.columns
    assert "sector_tech_ret1" in etf.columns
