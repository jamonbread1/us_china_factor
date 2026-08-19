import numpy as np
import pandas as pd

from src.research.modeling import robust_huber, walk_forward_combo_search


def test_huber_converges_on_scaled_multifactor_data():
    rng = np.random.default_rng(42)
    x = pd.DataFrame({f"x{i}": rng.normal(0, 1, 800) * (10 ** i) for i in range(3)})
    y = 0.5 * x.x0 - 0.2 * x.x1 + 0.1 * x.x2 + rng.normal(0, 0.05, 800)
    m = robust_huber().fit(x, y)
    inner = m.named_steps["model"]
    assert inner.n_iter_ < inner.max_iter


def test_walk_forward_produces_oos_windows_without_crashing():
    rng = np.random.default_rng(7)
    n = 500
    df = pd.DataFrame({
        "f1": rng.normal(size=n),
        "f2": rng.normal(size=n),
        "f3": rng.normal(size=n),
    })
    df["cn_ret1"] = 0.02 * df["f1"] - 0.01 * df["f2"] + rng.normal(0, 0.1, n)
    out = walk_forward_combo_search(
        df, ["f1", "f2", "f3"],
        train_size=250, test_size=100, step=100,
        max_combo=2, top_k=3, min_ic=0.0, embargo=5,
    )
    assert not out.empty
    assert out["converged"].all()
