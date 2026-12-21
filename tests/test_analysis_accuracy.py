"""분석 계산 정확도 — 지표를 단순 pandas 구현과 대조하고, 스크리너 경로와 백테스트 경로가 같은 진입 판정을 내는지 본다.

가짜 가격과 시험용 임의 규칙만 쓴다 (네트워크·실제 수치 없음). 알려진 결함은 xfail(strict) 로 남긴다.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

os.environ.pop("CORE_DIR", None)
os.environ["CORE_SAMPLE"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import backtest  # noqa: E402
import common  # noqa: E402
import screener  # noqa: E402

# 시험용 임의 규칙 (실제 설정과 무관, 신호가 자주 나도록 느슨하게)
RULES = {"universe": "sp500", "min_price": 2, "min_dollar_volume_m": 0.5, "require_above_sma200": True,
         "require_spy_above_sma200": True, "min_rs_63d": -50, "min_pct_of_52w_high": 60, "rsi_entry": 35,
         "earnings_exclude_days": 4, "exclude_recent_earnings_days": 1, "exit_sma": 6, "max_hold_days": 4,
         "atr_stop_mult": 0, "rank_by": "rs"}


def panel(n=420, m=12, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n)
    cols = [f"T{i}" for i in range(m)]
    c = pd.DataFrame(40 * np.exp(np.cumsum(rng.normal(0.0008, 0.02, (n, m)), axis=0)), index=idx, columns=cols)
    p = {"Close": c, "Open": c.shift(1).fillna(c), "High": c * 1.01, "Low": c * 0.99,
         "Volume": pd.DataFrame(rng.integers(1e5, 1e6, (n, m)).astype(float), index=idx, columns=cols)}
    spy = pd.Series(300 * np.exp(np.cumsum(rng.normal(0.0006, 0.01, n))), index=idx)
    return p, spy


def test_indicators_match_plain_pandas():
    p, spy = panel()
    ind = common.add_indicators(p, spy, exit_smas=(6,))
    c, v = p["Close"], p["Volume"]
    i, t = len(c) - 1, "T4"
    assert ind["sma200"][t].iloc[i] == pytest.approx(c[t].iloc[i - 199:i + 1].mean())
    assert ind["sma6"][t].iloc[i] == pytest.approx(c[t].iloc[i - 5:i + 1].mean())
    assert ind["dv50"][t].iloc[i] == pytest.approx((c[t] * v[t]).iloc[i - 49:i + 1].mean())
    rs = (c[t].iloc[i] / c[t].iloc[i - 63] - spy.iloc[i] / spy.iloc[i - 63]) * 100
    assert ind["rs63"][t].iloc[i] == pytest.approx(rs)
    assert ind["hi252"][t].iloc[i] == pytest.approx(c[t].iloc[i - 251:i + 1].max())
    assert np.isnan(ind["hi252"][t].iloc[198]) and not np.isnan(ind["hi252"][t].iloc[199])   # 최소 200일
    assert ind["rvol"][t].iloc[i] == pytest.approx(v[t].iloc[i] / v[t].iloc[i - 49:i + 1].mean())
    up = spy.iloc[i] > spy.iloc[i - 199:i + 1].mean()
    assert bool(ind["spy_up"][t].iloc[i]) == bool(up) and not ind["spy_up"][t].iloc[:199].any()


def test_screener_path_and_backtest_path_give_the_same_entry_every_day():
    """스크리너는 마지막 날 값(dict of Series)으로, 백테스트는 numpy 2차원 배열로 entry_mask 를 부른다.
    실적 창을 빼면 두 경로의 판정이 모든 날·모든 종목에서 같아야 한다."""
    p, spy = panel()
    ind = common.add_indicators(p, spy, exit_smas=(6,))
    ind["earn_ok"] = pd.DataFrame(True, index=p["Close"].index, columns=p["Close"].columns)
    A = backtest.to_arrays(p, ind)
    S = {k: A[k] for k in backtest.KEYS}
    bt = common.entry_mask(A["Close"], S, RULES)
    n_sig = 0
    for i in range(len(p["Close"])):
        last = {k: v.iloc[i] for k, v in ind.items() if k != "earn_ok"}
        sc = common.entry_mask(p["Close"].iloc[i], last, RULES)
        assert (sc.to_numpy() == bt[i]).all(), p["Close"].index[i]
        n_sig += int(sc.sum())
    assert n_sig > 0                     # 시험이 빈 판정끼리만 비교하지 않게


def test_backtest_keys_cover_every_indicator_entry_mask_reads():
    """entry_mask 가 읽는 지표가 백테스트 KEYS 에 다 있어야 한다 (CLAUDE.md 원칙 1)."""
    import ast
    import inspect
    src = inspect.getsource(common.entry_mask)
    used = {n.slice.value for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == "ind"
            and isinstance(n.slice, ast.Constant)}
    assert used and used <= set(backtest.KEYS)


def _screener_world(monkeypatch, tmp_path, n_ok, n_near, max_results):
    """후보 n_ok+n_near 개가 모두 진입 조건을 통과하고, 순위가 높은 n_near 개는 실적이 임박한 판."""
    monkeypatch.chdir(tmp_path)
    n = 330
    idx = pd.bdate_range("2024-01-02", periods=n)
    names = [f"S{k:02d}" for k in range(n_ok + n_near)]
    c = pd.DataFrame({t: 50 * np.exp(np.arange(n) * 0.002 * (1 + 0.1 * k)) for k, t in enumerate(names)}, index=idx)
    c.iloc[-1] = c.iloc[-2] * 0.95                                  # 마지막 날 일제히 하락 → RSI2 낮음
    stocks = {"Close": c, "Open": c, "High": c * 1.01, "Low": c * 0.99, "Volume": c * 0 + 1e6}
    mc = pd.DataFrame({t: 100 * np.exp(np.arange(n) * 0.0005) for t in screener.MARKET}, index=idx)
    market = {"Close": mc, "Open": mc, "High": mc, "Low": mc, "Volume": mc * 0 + 1e6}
    monkeypatch.setattr(screener, "download_prices", lambda tickers, start: market if "SPY" in tickers else stocks)
    monkeypatch.setattr(screener, "get_universe", lambda name: names)
    monkeypatch.setattr(screener, "load_config", lambda: {"rules": dict(RULES, min_rs_63d=-1000),
                                                          "screener": {"max_results": max_results}})
    near = set(names[-n_near:])                                     # rs 순위가 높은 쪽 (상승률 큰 종목)
    monkeypatch.setattr(screener, "next_earnings", lambda t: idx[-1] + pd.Timedelta(days=2) if t in near else None)
    monkeypatch.setenv("TARGET_SESSION", "")
    screener.main()
    got = pd.read_excel(tmp_path / "results" / "screener" / f"{idx[-1]:%Y-%m-%d}.xlsx", sheet_name="후보", index_col=0)
    return got, near


def test_screener_excludes_upcoming_earnings_from_the_shown_list(tmp_path, monkeypatch):
    got, near = _screener_world(monkeypatch, tmp_path, n_ok=6, n_near=2, max_results=5)
    assert len(got) == 5 and not (set(got.index) & near)


@pytest.mark.xfail(strict=True, reason="불일치(합성): 스크리너는 순위 상위 2배수만 실적일을 조회해, 그 안에서 많이 빠지면 "
                                       "조건을 통과한 다른 종목이 있어도 결과가 상한보다 적게 나온다 (백테스트는 실적 창을 먼저 적용)")
def test_screener_fills_the_list_after_earnings_exclusions(tmp_path, monkeypatch):
    got, near = _screener_world(monkeypatch, tmp_path, n_ok=6, n_near=5, max_results=3)
    assert len(got) == 3


# ───────── 최근 실적일 커버리지 (캐시 낡음 경고) ─────────
def _d(*xs):
    return np.array(xs, dtype="datetime64[D]")


def test_recent_earnings_coverage_catches_a_stale_cache_that_overall_coverage_misses():
    """전 종목에 날짜는 있지만(전체 커버리지 100%) 전부 오래전 날짜면 최근 커버리지는 0 → 경고 대상."""
    names = ["A", "B", "C", "D"]
    stale = {t: _d("2025-01-20", "2025-04-20", "2025-07-20") for t in names}
    assert np.mean([t in stale for t in names]) * 100 == 100
    assert backtest.recent_earnings_coverage(names, stale, pd.Timestamp("2026-06-30")) == 0


def test_recent_earnings_coverage_is_full_for_a_fresh_cache_and_ignores_future_dates():
    """반대 방향: 최근 분기 발표가 있으면 경고 안 남. 기준일 뒤 예정일·창 경계는 정확히 센다."""
    asof = pd.Timestamp("2026-06-30")
    earn = {"A": _d("2026-04-25"),                   # 창 안
            "B": _d("2026-03-02"),                   # 정확히 asof-120일 = 창 경계(포함)
            "C": _d("2026-03-01", "2026-07-20"),     # 창 밖 + 기준일 뒤 예정일만
            "D": _d("2026-06-30")}                   # 기준일 당일(포함)
    names = ["A", "B", "C", "D", "E"]                # E: 실적 정보 없음
    assert backtest.recent_earnings_coverage(names, earn, asof) == pytest.approx(60.0)
    assert backtest.recent_earnings_coverage(["A", "D"], earn, asof) == 100
    assert backtest.recent_earnings_coverage([], earn, asof) == 0


def test_backtest_report_adds_the_recent_coverage_warning():
    """보고 메모에 최근 커버리지 경고가 붙는 경로가 main 안에 연결돼 있다 (기존 전체 커버리지 경고는 그대로)."""
    s = open(os.path.join(ROOT, "backtest.py"), encoding="utf-8").read()
    assert "recent_earnings_coverage(names, earn, asof)" in s
    assert "실적일 커버리지 {coverage:.1f}% < 70%" in s
