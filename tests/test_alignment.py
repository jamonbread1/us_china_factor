import pandas as pd

from src.data.providers import DataCatalog, normalize_price


def test_pct_change_is_continuous():
    raw = pd.DataFrame({
        "date": ["2026-01-01", "2026-01-02", "2026-01-05"],
        "close": [100, 110, 121],
    })
    out = normalize_price(raw, "x")
    assert round(out["x_ret1"].iloc[1], 6) == 0.10
    assert round(out["x_ret1"].iloc[2], 6) == 0.10


def test_asof_alignment_forbids_same_day_and_future(tmp_path):
    catalog = DataCatalog("2016-01-01", "2026-08-18", tmp_path, offline=True)
    cn = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
        "cn_ret1": [0.01, -0.02, 0.00],
    })
    us = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05"]),
        "sp500_close": [100.0, 101.0, 102.0],
        "sp500_ret1": [0.0, 0.01, 0.0099],
    })
    aligned = catalog.aligned_source(cn, us)
    # 1/2 没有更早的美国数据
    assert pd.isna(aligned["date_source"].iloc[0])
    # 1/3 只能用 1/2
    assert aligned["date_source"].iloc[1] == pd.Timestamp("2024-01-02")
    # 1/4 只能用 1/3，不能用未来 1/5
    assert aligned["date_source"].iloc[2] == pd.Timestamp("2024-01-03")
    assert (aligned["date_source"].dropna() < aligned.loc[aligned["date_source"].notna(), "date"]).all()
