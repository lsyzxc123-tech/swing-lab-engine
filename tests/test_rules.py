"""진입 조건 계산이 예시 설정으로 끝까지 도는지 (가짜 가격, 네트워크 없음)"""
import os
import sys

import numpy as np
import pandas as pd
import yaml

os.environ.pop("CORE_DIR", None)
os.environ["CORE_SAMPLE"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import common  # noqa: E402


def test_entry_mask_runs_on_fake_prices():
    r = yaml.safe_load(open(os.path.join(ROOT, "config.sample.yaml"), encoding="utf-8"))["rules"]
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", periods=400)
    cols = [f"T{i}" for i in range(5)]
    c = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, (400, 5)), axis=0)), index=idx, columns=cols)
    p = {"Close": c, "High": c * 1.01, "Low": c * 0.99, "Open": c,
         "Volume": pd.DataFrame(rng.integers(1e6, 5e6, (400, 5)).astype(float), index=idx, columns=cols)}
    ind = common.add_indicators(p, c["T0"], exit_smas=(r["exit_sma"],))
    m = common.entry_mask(c, ind, r)
    assert m.shape == c.shape
    assert set(common.market_regime(c["T0"]).unique()) <= set(common.MARKET) | {"na"}
