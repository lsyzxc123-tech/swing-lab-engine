"""매매 규칙·백테스트 계산 회귀 시험 — 가짜 가격과 임의 값만 쓴다 (네트워크·실제 수치 없음).

지키려는 것: ① 지표·진입 조건·실적 제외 창의 경계 ② 백테스트가 내일 자료를 미리 보지 않음
③ 스크리너와 백테스트가 같은 실적 제외 규칙을 씀 ④ 자료 수집이 일부 실패해도 조용히 틀리지 않음.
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

# 시험용 임의 규칙 (실제 설정과 무관)
RULES = {"universe": "sp500", "min_price": 3, "min_dollar_volume_m": 1, "require_above_sma200": True,
         "require_spy_above_sma200": True, "min_rs_63d": 2, "min_pct_of_52w_high": 80, "rsi_entry": 12,
         "earnings_exclude_days": 3, "exclude_recent_earnings_days": 2, "exit_sma": 7, "max_hold_days": 3,
         "atr_stop_mult": 0, "rank_by": "rs"}
BT = {"slippage_bps": 0, "max_positions": 2}


# ---------------- 지표 ----------------
def test_rsi_matches_a_plain_wilder_loop_and_hits_both_ends():
    rng = np.random.default_rng(1)
    c = pd.Series(100 + np.cumsum(rng.normal(0, 1, 60)))
    got = common.rsi(c, 2)
    up = dn = None
    want = [np.nan]
    for i in range(1, len(c)):
        d = c[i] - c[i - 1]
        u, v = max(d, 0), max(-d, 0)
        up, dn = (u, v) if up is None else (up / 2 + u / 2, dn / 2 + v / 2)
        want.append(100 * up / (up + dn))
    assert np.allclose(got.iloc[2:], want[2:])
    assert common.rsi(pd.Series(np.arange(1.0, 20)), 2).iloc[-1] == 100
    assert common.rsi(pd.Series(np.arange(20.0, 1, -1)), 2).iloc[-1] == 0


def test_atr_uses_the_gap_from_the_previous_close():
    h, l, c = pd.Series([10.0, 20.0]), pd.Series([9.0, 19.0]), pd.Series([9.5, 19.5])
    tr = common.atr(h, l, c, 1)
    assert tr.iloc[1] == pytest.approx(20.0 - 9.5)   # 고가-저가(1)가 아니라 전일 종가와의 차이


def _one(**over):
    """모든 조건을 통과하는 한 칸짜리 입력. over 로 한 가지만 바꾼다."""
    ind = {"dv50": np.array([5e6]), "rs63": np.array([6.0]), "hi252": np.array([100.0]), "rsi2": np.array([5.0]),
           "sma200": np.array([50.0]), "spy_up": np.array([1.0]), "earn_ok": np.array([1.0])}
    c = np.array([over.pop("c", 90.0)])
    ind.update({k: np.array([v]) for k, v in over.items()})
    return c, ind


@pytest.mark.parametrize("change", [
    {"c": 2.0, "hi252": 2.0, "sma200": 1.0},   # 가격 하한
    {"dv50": 0.5e6},                            # 거래대금
    {"rs63": 1.9},                             # 상대강도
    {"hi252": 200.0},                           # 52주 고점 대비
    {"rsi2": 12.0},                             # RSI 는 '미만'
    {"sma200": 90.0},                           # 200일선은 '초과'
    {"spy_up": 0.0},                            # 시장 필터
    {"earn_ok": 0.0},                           # 실적 창
    {"rsi2": np.nan}, {"sma200": np.nan}, {"hi252": np.nan}, {"rs63": np.nan}, {"dv50": np.nan},   # 자료 없음 = 진입 안 함
])
def test_entry_mask_every_condition_can_block_alone(change):
    assert common.entry_mask(*_one(), RULES)[0]
    assert not common.entry_mask(*_one(**change), RULES)[0]


def test_entry_mask_optional_filters_follow_the_settings():
    off = dict(RULES, require_above_sma200=False, require_spy_above_sma200=False)
    assert common.entry_mask(*_one(sma200=90.0, spy_up=0.0), off)[0]
    c, ind = _one(spy_up=0.0)
    del ind["earn_ok"]                         # 스크리너 경로: earn_ok 없음
    assert not common.entry_mask(c, ind, RULES)[0]
    assert not common.entry_mask(c, ind, {k: v for k, v in RULES.items() if k != "require_spy_above_sma200"})[0]


def test_earnings_window_edges_are_inclusive_on_both_sides():
    idx = pd.date_range("2025-03-01", periods=12)
    e = {"A": np.array(["2025-03-07"], dtype="datetime64[D]"), "B": np.array([], dtype="datetime64[D]")}
    ok = common.earnings_ok(idx, ["A", "B", "C"], e, RULES)     # 발표 3일 전 ~ 2일 후
    blocked = [f"{d:%m-%d}" for d in idx[~ok["A"].to_numpy()]]
    assert blocked == ["03-04", "03-05", "03-06", "03-07", "03-08", "03-09"]
    assert ok["B"].all() and ok["C"].all()                       # 실적일 모름 = 제외하지 않음


def test_earnings_window_with_several_dates_and_after_the_last_one():
    idx = pd.date_range("2025-01-01", periods=120)
    days = np.array(["2025-01-10", "2025-02-10", "2025-04-20"], dtype="datetime64[D]")
    ok = common.earnings_ok(idx, ["A"], {"A": days}, RULES)["A"].to_numpy()
    d = idx.to_numpy().astype("datetime64[D]")
    want = np.ones(len(d), bool)
    for x in days:
        want &= ~((d >= x - np.timedelta64(3, "D")) & (d <= x + np.timedelta64(2, "D")))
    assert (ok == want).all() and ok[-1]


def test_market_regime_marks_missing_history_and_both_directions():
    up = pd.Series(np.linspace(100, 300, 40))
    assert set(common.market_regime(up, ma=5, lookback=5, band=0.01).iloc[:5]) == {"na"}
    assert common.market_regime(up, ma=5, lookback=5, band=0.01).iloc[-1] == "up"
    assert common.market_regime(up[::-1].reset_index(drop=True), ma=5, lookback=5, band=0.01).iloc[-1] == "down"
    assert common.market_regime(pd.Series([100.0] * 40), ma=5, lookback=5, band=0.01).iloc[-1] == "side"


def test_md_table_formats_missing_numbers_and_dates():
    df = pd.DataFrame({"a": [1.5, np.nan], "n": [1200, 3], "d": [pd.Timestamp("2025-01-02")] * 2, "s": ["x", None]})
    lines = common.md_table(df, index=False).splitlines()
    assert lines[2] == "| 1.50 | 1,200 | 2025-01-02 | x |"
    assert lines[3] == "| N/A | 3 | 2025-01-02 | N/A |"


# ---------------- 자료 수집 실패 ----------------
def test_universe_falls_back_to_the_saved_list(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("data")
    pd.Series(["AAA", "BBB"], name="ticker").to_csv("data/universe_sp500.csv", index=False)
    monkeypatch.setattr(common, "_wiki_symbols", lambda url: (_ for _ in ()).throw(OSError("down")))
    assert common.get_universe("sp500") == ["AAA", "BBB"]
    monkeypatch.setattr(common, "_wiki_symbols", lambda url: ["X.Y", "nan", ""])     # 표가 망가져 종목 수가 비정상
    assert common.get_universe("sp500") == ["AAA", "BBB"]
    assert pd.read_csv("data/universe_sp500.csv")["ticker"].tolist() == ["AAA", "BBB"]   # 저장본을 덮어쓰지 않음


def test_universe_without_any_saved_list_stops(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(common, "_wiki_symbols", lambda url: [])
    with pytest.raises(Exception):
        common.get_universe("sp500")


def _fake_yf(fail=()):
    def download(batch, start, **kw):
        if batch[0] in fail:
            raise OSError("rate limit")
        idx = pd.date_range("2025-01-01", periods=3, tz="America/New_York")
        cols = pd.MultiIndex.from_product([common.FIELDS, batch])
        return pd.DataFrame(1.0, index=idx, columns=cols)
    return download


def test_download_keeps_going_when_one_batch_fails(monkeypatch):
    monkeypatch.setattr(common.time, "sleep", lambda s: None)
    monkeypatch.setattr(common.yf, "download", _fake_yf(fail={"C"}))
    p = common.download_prices(["A", "B", "A", "C", "D"], "2025-01-01", chunk=2)
    assert list(p["Close"].columns) == ["A", "B"]            # 실패한 묶음(C, D)은 빠지고 중복은 한 번만
    assert p["Close"].index.tz is None and set(p) == set(common.FIELDS)


def test_download_with_every_batch_failed_raises_instead_of_returning_empty(monkeypatch):
    monkeypatch.setattr(common.time, "sleep", lambda s: None)
    monkeypatch.setattr(common.yf, "download", _fake_yf(fail={"A"}))
    with pytest.raises(ValueError):
        common.download_prices(["A", "B"], "2025-01-01", chunk=2)


def test_earnings_cache_keeps_empty_answers_and_retries_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(common.time, "sleep", lambda s: None)
    cache = str(tmp_path / "data" / "earnings.csv")
    calls = []

    def fetch(t):
        calls.append(t)
        if t == "BAD":
            raise OSError("blocked")
        return {"A": ["2025-02-01", "2025-05-01"], "NONE": []}[t]
    monkeypatch.setattr(common, "_fetch_earnings", fetch)
    out = common.load_earnings(["A", "NONE", "BAD"], sleep=0, cache=cache)
    assert list(out) == ["A"] and [str(d) for d in out["A"]] == ["2025-02-01", "2025-05-01"]
    calls.clear()
    common.load_earnings(["A", "NONE", "BAD"], sleep=0, cache=cache)
    assert calls == ["BAD"]                                   # 받은 것·'없음'은 다시 안 묻고, 실패만 다시


def test_earnings_fetch_stops_after_five_failures_in_a_row(tmp_path, monkeypatch):
    monkeypatch.setattr(common.time, "sleep", lambda s: None)
    calls = []

    def fetch(t):
        calls.append(t)
        raise OSError("blocked")
    monkeypatch.setattr(common, "_fetch_earnings", fetch)
    out = common.load_earnings([f"T{i}" for i in range(20)], sleep=0, cache=str(tmp_path / "d" / "e.csv"))
    assert out == {} and len(calls) == 5


# ---------------- 백테스트 계산 ----------------
def _arrays(n, cols=1, **over):
    """신호가 한 번도 안 나는 기본 판. 시험마다 필요한 칸만 바꾼다."""
    A = {k: np.full((n, cols), 100.0) for k in ("Open", "High", "Low", "Close")}
    A.update({"sma200": np.full((n, cols), 50.0), "rsi2": np.full((n, cols), 50.0), "dv50": np.full((n, cols), 5e6),
              "rs63": np.full((n, cols), 6.0), "hi252": np.full((n, cols), 100.0), "atr14": np.full((n, cols), 1.0),
              "spy_up": np.ones((n, cols)), "earn_ok": np.ones((n, cols)), "sma7": np.full((n, cols), 1e9)})
    for k, v in over.items():
        A[k] = v
    return A


def test_signal_at_close_fills_next_open_and_time_exit_counts_trading_days():
    A = _arrays(8)
    A["rsi2"][1, 0] = 5.0                                    # 1일 종가에 신호
    A["Open"][:, 0] = [100, 100, 110, 100, 100, 120, 100, 100]
    eq, inv, tr = backtest.simulate(A, RULES, dict(BT, slippage_bps=100), 0, 8)
    (j, ei, xi, px, sell, why), = tr
    assert (j, ei, xi, why) == (0, 2, 5, "시간청산")          # 2일 시가 진입, 3거래일 보유 뒤 5일 시가 청산
    assert px == pytest.approx(110 * 1.01) and sell == pytest.approx(120 * 0.99)
    assert eq[0] == eq[1] == 1.0 and inv[1] == 0             # 신호 당일에는 아직 안 들어감
    assert eq[-1] == pytest.approx(0.5 + 0.5 * sell / px)    # 자리 2개 중 1개만 씀


def test_sma_exit_and_stop_fill_prices():
    A = _arrays(6)
    A["rsi2"][0, 0] = 5.0
    A["sma7"][2, 0] = 90.0                                   # 2일 종가가 청산선 위 → 3일 시가 청산
    _, _, tr = backtest.simulate(A, RULES, BT, 0, 6)
    assert [(t[1], t[2], t[5]) for t in tr] == [(1, 3, "SMA청산")]

    stop = dict(RULES, atr_stop_mult=2)                      # 진입가 100, ATR 1 → 손절선 98
    A = _arrays(6)
    A["rsi2"][0, 0] = 5.0
    A["Low"][2, 0] = 97.0                                    # 장중에 닿음 → 손절선 가격
    _, _, tr = backtest.simulate(A, stop, BT, 0, 6)
    assert (tr[0][2], tr[0][4], tr[0][5]) == (2, 98.0, "손절")
    A["Open"][2, 0] = 95.0                                   # 갭 하락 시작 → 시가 (손절선보다 나쁜 값)
    A["Low"][2, 0] = 94.0
    _, _, tr = backtest.simulate(A, stop, BT, 0, 6)
    assert (tr[0][4], tr[0][5]) == (95.0, "손절")


def test_position_limit_picks_by_rank_and_never_overspends():
    A = _arrays(6, cols=4)
    A["rsi2"][0, :] = 5.0
    A["rs63"][0, :] = [3.0, 9.0, 4.0, 7.0]
    eq, inv, tr = backtest.simulate(A, RULES, BT, 0, 6)
    assert sorted(t[0] for t in tr) == [1, 3]                # 자리 2개 → 상대강도 높은 둘
    assert inv.max() <= 1 + 1e-12 and (eq > 0).all()
    by_rsi = dict(RULES, rank_by="rsi")
    A["rsi2"][0, :] = [1.0, 9.0, 3.0, 7.0]
    _, _, tr = backtest.simulate(A, by_rsi, BT, 0, 6)
    assert sorted(t[0] for t in tr) == [0, 2]                # RSI 낮은 둘


def _panel(seed, n=420, cols=6):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    names = [f"T{i}" for i in range(cols)]
    c = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0.001, 0.03, (n, cols)), axis=0)), index=idx, columns=names)
    o = c.shift(1).fillna(c.iloc[0]) * (1 + rng.normal(0, 0.005, (n, cols)))
    p = {"Close": c, "Open": o, "High": np.maximum(c, o) * 1.01, "Low": np.minimum(c, o) * 0.99,
         "Volume": pd.DataFrame(rng.integers(1e6, 5e6, (n, cols)).astype(float), index=idx, columns=names)}
    spy = pd.Series(100 * np.exp(np.cumsum(np.full(n, 0.0005))), index=idx)
    return p, spy


def _run(p, spy, rules, bt, i0=260):
    ind = common.add_indicators(p, spy, [rules["exit_sma"]])
    ind["earn_ok"] = common.earnings_ok(p["Close"].index, p["Close"].columns, {}, rules)
    return backtest.simulate(backtest.to_arrays(p, ind), rules, bt, i0, len(p["Close"]))


def test_backtest_never_reads_tomorrows_data():
    """k 일 뒤 가격을 전부 바꿔도 k 일까지의 자산·거래는 그대로여야 한다 (미래 자료 참조 방지)."""
    rules = dict(RULES, rsi_entry=40, min_pct_of_52w_high=50, min_rs_63d=-100, atr_stop_mult=2, max_hold_days=4)
    p, spy = _panel(3)
    eq, _, tr = _run(p, spy, rules, BT)
    assert len(tr) >= 5                                      # 비교할 거래가 실제로 있음
    for k in (300, 350, 400):
        q = {f: v.copy() for f, v in p.items()}
        for f in ("Open", "High", "Low", "Close"):
            q[f].iloc[k + 1:] *= 3.7
        q["Volume"].iloc[k + 1:] *= 0.1
        eq2, _, tr2 = _run(q, spy, rules, BT)
        assert np.array_equal(eq[:k - 260 + 1], eq2[:k - 260 + 1])
        assert [t for t in tr if t[2] <= k] == [t for t in tr2 if t[2] <= k]


def test_backtest_gives_the_same_answer_twice():
    rules = dict(RULES, rsi_entry=40, min_pct_of_52w_high=50, min_rs_63d=-100)
    a, b = _run(*_panel(5), rules, BT), _run(*_panel(5), rules, BT)
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]


def test_higher_cost_never_helps():
    rules = dict(RULES, rsi_entry=40, min_pct_of_52w_high=50, min_rs_63d=-100)
    p, spy = _panel(7)
    free, _, tr = _run(p, spy, rules, BT)
    paid, _, _ = _run(p, spy, rules, dict(BT, slippage_bps=50))
    assert len(tr) > 0 and paid[-1] < free[-1]


def test_metrics_on_a_hand_made_curve():
    d = pd.to_datetime(["2024-01-01", "2024-07-01", "2024-10-01", "2025-01-01"])
    m = backtest.metrics([1.0, 1.1, 0.99, 1.21], d)
    assert m["MaxDD(%)"] == pytest.approx((0.99 / 1.1 - 1) * 100)
    assert m["총수익(%)"] == pytest.approx(21.0)
    assert m["CAGR(%)"] == pytest.approx((1.21 ** (365.25 / 366) - 1) * 100)
    assert m["Calmar"] == pytest.approx(m["CAGR(%)"] / abs(m["MaxDD(%)"]))
    flat = backtest.metrics([1.0, 1.0, 1.0], d[:3])
    assert np.isnan(flat["Sharpe"]) and np.isnan(flat["Calmar"])


def test_pf_and_trade_stats_handle_empty_and_one_sided_results():
    assert backtest.trade_stats(pd.DataFrame(), [0.0]) == {"거래수": 0}
    wins = backtest.pf_payoff(pd.Series([1.0, 2.0]))
    assert np.isnan(wins["PF"]) and np.isnan(wins["손익비"])     # 손실 거래가 없으면 0으로 나누지 않고 N/A
    mixed = backtest.pf_payoff(pd.Series([3.0, 1.0, -2.0]))
    assert mixed == {"PF": 2.0, "손익비": 1.0}


def test_walk_forward_test_windows_follow_training_and_do_not_overlap():
    rules = dict(RULES, rsi_entry=40, min_pct_of_52w_high=50, min_rs_63d=-100)
    p, spy = _panel(11, n=1100)
    ind = common.add_indicators(p, spy, [rules["exit_sma"]])
    ind["earn_ok"] = common.earnings_ok(p["Close"].index, p["Close"].columns, {}, rules)
    dates = p["Close"].index
    bt = dict(BT, start=f"{dates[260]:%Y-%m-%d}", grid={"rsi_entry": [20, 40], "max_hold_days": [2, 4]},
              walk_forward={"train_years": 1, "test_years": 1, "min_trades": 1})
    wf, oos = backtest.walk_forward(backtest.to_arrays(p, ind), dates, rules, bt)
    assert len(wf) >= 2 and oos.index.is_unique and oos.index.is_monotonic_increasing
    for row in wf.itertuples():
        train_end = pd.Timestamp(row[1].split(" ~ ")[1])
        test_start = pd.Timestamp(row[2].split(" ~ ")[0])
        assert train_end < test_start                        # 고른 설정은 그 뒤 기간에서만 채점


def test_monte_carlo_needs_enough_data_and_is_repeatable():
    r = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 300))
    assert backtest.monte_carlo(r.iloc[:10], runs=5, block=5) is None
    a, b = backtest.monte_carlo(r, runs=50, block=5), backtest.monte_carlo(r, runs=50, block=5)
    assert a.equals(b) and (a["1년 내 MaxDD(%)"] <= 0).all()
    assert a["1년 수익률(%)"].is_monotonic_increasing


# ---------------- 스크리너 끝까지 ----------------
def _screener_world(monkeypatch, tmp_path, earnings):
    """오르다가 마지막 이틀 눌린 종목 4개 + 제자리 종목 1개. 저장은 임시 폴더."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TARGET_SESSION", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    n = 330
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    path = 20 * np.exp(np.arange(n) * 0.003)
    path[-2:] = path[-3] * np.array([0.985, 0.97])
    names = ["AAA", "BBB", "CCC", "EEE", "FLAT"]
    c = pd.DataFrame({t: path * (1 + i / 100) for i, t in enumerate(names[:4])} | {"FLAT": np.full(n, 20.0)}, index=idx)
    stocks = {"Close": c, "Open": c, "High": c * 1.01, "Low": c * 0.99,
              "Volume": pd.DataFrame(2e6, index=idx, columns=names)}
    mc = pd.DataFrame({t: 100 * np.exp(np.arange(n) * 0.0005) for t in screener.MARKET}, index=idx)
    market = {f: mc for f in common.FIELDS}
    monkeypatch.setattr(screener, "download_prices", lambda tickers, start: market if "SPY" in tickers else stocks)
    monkeypatch.setattr(screener, "get_universe", lambda name: names)
    monkeypatch.setattr(screener, "load_config", lambda: {"rules": dict(RULES, atr_stop_mult=2), "screener": {"max_results": 10}})
    asof = idx[-1]
    monkeypatch.setattr(screener, "next_earnings", lambda t: asof + pd.Timedelta(days=earnings[t]) if t in earnings else None)
    return asof, stocks


def test_screener_end_to_end_applies_the_same_earnings_window_as_the_backtest(tmp_path, monkeypatch):
    offsets = {"AAA": 4, "BBB": 3, "CCC": -2}                # 창 밖 / 발표 3일 전(안) / 발표 2일 후(안), EEE 는 모름
    asof, stocks = _screener_world(monkeypatch, tmp_path, offsets)
    screener.main()
    md = (tmp_path / "results" / "screener" / "latest.md").read_text(encoding="utf-8")
    table = md.split("## 후보")[1]
    assert "## 후보 2개" in md and "| AAA |" in table and "| EEE |" in table
    assert all(f"| {t} |" not in table for t in ("BBB", "CCC", "FLAT"))
    assert "이내로 제외: BBB" in md and "라 제외: CCC" in md
    got = pd.read_excel(tmp_path / "results" / "screener" / f"{asof:%Y-%m-%d}.xlsx", sheet_name="후보", index_col=0)
    assert sorted(got.index) == ["AAA", "EEE"] and "참고손절(종가기준)" in got
    # 같은 날짜·같은 실적일을 백테스트 쪽 함수에 넣어도 같은 종목이 막혀야 한다
    earn = {t: np.array([(asof + pd.Timedelta(days=d)).date()], dtype="datetime64[D]") for t, d in offsets.items()}
    ok = common.earnings_ok(stocks["Close"].index, ["AAA", "BBB", "CCC", "EEE"], earn, RULES).iloc[-1]
    assert ok.to_dict() == {"AAA": True, "BBB": False, "CCC": False, "EEE": True}


def test_screener_says_so_when_the_market_filter_blocks_everything(tmp_path, monkeypatch):
    asof, stocks = _screener_world(monkeypatch, tmp_path, {})
    down = pd.DataFrame({t: 100 * np.exp(-np.arange(330) * 0.001) for t in screener.MARKET}, index=stocks["Close"].index)
    monkeypatch.setattr(screener, "download_prices",
                        lambda tickers, start: {f: down for f in common.FIELDS} if "SPY" in tickers else stocks)
    screener.main()
    md = (tmp_path / "results" / "screener" / "latest.md").read_text(encoding="utf-8")
    assert "## 후보 0개" in md and "조건에 맞는 종목 없음" in md and "규칙상 신규 진입 없음" in md


def test_screener_skips_without_saving_when_the_session_data_is_not_ready(tmp_path, monkeypatch):
    asof, _ = _screener_world(monkeypatch, tmp_path, {})
    marks = []
    monkeypatch.setattr(screener.market_session, "too_late", lambda target, now: False)
    monkeypatch.setattr(screener.market_session, "mark", marks.append)
    monkeypatch.setenv("TARGET_SESSION", f"{asof + pd.Timedelta(days=1):%Y-%m-%d}")
    screener.main()
    assert marks == ["not_ready"] and not (tmp_path / "results").exists()


# ---------------- 백테스트 끝까지 ----------------
def test_backtest_main_writes_the_full_report_from_fake_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    p, spy = _panel(13, n=900)
    names = list(p["Close"].columns)
    spy_panel = {f: pd.DataFrame({"SPY": spy}) for f in common.FIELDS}
    monkeypatch.setattr(backtest, "download_prices", lambda tickers, start: spy_panel if tickers == ["SPY"] else p)
    monkeypatch.setattr(backtest, "get_universe", lambda name: names)
    monkeypatch.setattr(backtest, "load_earnings", lambda tickers, sleep, minutes: {})
    rules = dict(RULES, rsi_entry=40, min_pct_of_52w_high=50, min_rs_63d=-100, atr_stop_mult=2)
    cfg = {"rules": rules, "backtest": dict(BT, start=f"{p['Close'].index[300]:%Y-%m-%d}", earnings_sleep_sec=0,
                                            earnings_fetch_max_minutes=1, slippage_bps=5,
                                            grid={"rsi_entry": [20, 40], "max_hold_days": [2, 4]},
                                            walk_forward={"train_years": 1, "test_years": 1, "min_trades": 1},
                                            monte_carlo={"runs": 20, "block_days": 5})}
    monkeypatch.setattr(backtest, "load_config", lambda: cfg)
    backtest.main()
    out = tmp_path / "results" / "backtest"
    tag = f"{p['Close'].index[-1]:%Y-%m-%d}"
    md = (out / "latest.md").read_text(encoding="utf-8")
    for part in ("## 성과", "## 거래 통계", "## 시장 국면별", "## 워크포워드", "실적일 커버리지 0.0% < 70%", "생존"):
        assert part in md
    sheets = pd.read_excel(out / f"{tag}_backtest.xlsx", sheet_name=None)
    assert {"요약", "거래통계", "국면별", "워크포워드", "거래내역", "자산곡선", "메모", "설정"} <= set(sheets)
    curve = sheets["자산곡선"]
    assert curve["전략"].iloc[0] == 1.0 and (curve["전략"] > 0).all() and curve["SPY"].iloc[0] == 1.0
    assert (out / f"{tag}_equity.png").stat().st_size > 0
