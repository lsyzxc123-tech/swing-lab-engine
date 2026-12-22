"""[버튼 실행] RSI2 Trend Pullback 백테스트 → results/backtest/
1) 기본 규칙으로 전체 기간  2) 워크포워드(처음 보는 기간 성적)  3) 몬테카를로(낙폭 분포)
"""
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd

from common import (MARKET, add_indicators, download_prices, earnings_ok, entry_mask, get_universe,
                    load_config, load_earnings, market_regime, md_table, round2, write_markdown)

import corecfg
_K = corecfg.params('backtest')
REGIME_NOTE = _K["REGIME_NOTE"]   # 보고서의 국면 정의 설명
KEYS = ("sma200", "rsi2", "dv50", "rs63", "hi252", "atr14", "spy_up", "earn_ok")


def to_arrays(p, ind):
    A = {k: p[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close")}
    A.update({k: v.to_numpy(dtype=float) for k, v in ind.items()})
    return A


def simulate(A, prm, bt, i0, i1):
    """일별 시뮬레이션. 신호는 종가에 판단 → 다음날 시가 체결."""
    O, L, C = (A[k][i0:i1] for k in ("Open", "Low", "Close"))
    S = {k: A[k][i0:i1] for k in KEYS}
    smax = A[f"sma{prm['exit_sma']}"][i0:i1]
    sig = entry_mask(C, S, prm)
    rank = S["rs63"] if prm["rank_by"] == "rs" else -S["rsi2"]
    slip, maxpos, smult = bt["slippage_bps"] / 1e4, bt["max_positions"], prm["atr_stop_mult"]

    n = i1 - i0
    cash, pos, p_exit, p_entry, trades = 1.0, {}, {}, [], []
    equity, invested = np.empty(n), np.empty(n)

    def close(j, px, i, why):
        nonlocal cash
        ps = pos.pop(j)
        sell = px * (1 - slip)
        cash += ps["sh"] * sell
        trades.append((j, ps["ei"] + i0, i + i0, ps["px"], sell, why))

    for i in range(n):
        for j, why in p_exit.items():                      # 시가 청산
            if j in pos:
                px = O[i, j] if not np.isnan(O[i, j]) else pos[j]["last"]
                close(j, px, i, why)
        p_exit = {}
        for j, alloc, a in p_entry:                         # 시가 진입
            if j in pos or np.isnan(O[i, j]) or cash <= 0:
                continue
            buy, amt = O[i, j] * (1 + slip), min(alloc, cash)
            cash -= amt
            stop = buy - smult * a if smult > 0 and not np.isnan(a) else -np.inf
            pos[j] = {"sh": amt / buy, "px": buy, "ei": i, "stop": stop, "held": 0, "last": buy}
        p_entry = []
        for j in list(pos):                                 # 장중 손절
            if not np.isnan(L[i, j]) and L[i, j] <= pos[j]["stop"]:
                o = O[i, j]
                close(j, min(o, pos[j]["stop"]) if not np.isnan(o) else pos[j]["stop"], i, "손절")
        mv = 0.0                                            # 종가 평가
        for j, ps in pos.items():
            if not np.isnan(C[i, j]):
                ps["last"] = C[i, j]
            mv += ps["sh"] * ps["last"]
        eq = cash + mv
        equity[i], invested[i] = eq, (mv / eq if eq > 0 else 0)
        if i == n - 1:
            break
        for j, ps in pos.items():                           # 종가 청산 신호
            ps["held"] += 1
            if C[i, j] > smax[i, j]:
                p_exit[j] = "SMA청산"
            elif ps["held"] >= prm["max_hold_days"]:
                p_exit[j] = "시간청산"
        slots = maxpos - (len(pos) - len(p_exit))           # 종가 진입 신호
        if slots > 0:
            cand = [j for j in np.flatnonzero(sig[i]) if j not in pos]
            if cand:
                order = np.argsort(-np.nan_to_num(rank[i, cand], nan=-1e9))[:slots]
                p_entry = [(cand[o], eq / maxpos, S["atr14"][i, cand[o]]) for o in order]
    return equity, invested, trades


def metrics(values, dates):
    s = pd.Series(np.asarray(values, dtype=float), index=dates).dropna()
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    ret = s.pct_change().dropna()
    cagr = ((s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1) * 100 if yrs > 0 else np.nan
    mdd = (s / s.cummax() - 1).min() * 100
    return {
        "기간": f"{s.index[0]:%Y-%m-%d} ~ {s.index[-1]:%Y-%m-%d}",
        "CAGR(%)": cagr,
        "MaxDD(%)": mdd,
        "Sharpe": ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else np.nan,
        "총수익(%)": (s.iloc[-1] / s.iloc[0] - 1) * 100,
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,   # 칼마 = CAGR ÷ |MaxDD|
    }


def trades_df(trades, names, dates):
    tr = pd.DataFrame(trades, columns=["j", "ei", "xi", "진입가", "청산가", "청산사유"])
    if tr.empty:
        return tr
    tr.insert(0, "티커", names[tr["j"]])
    tr.insert(1, "진입일", dates[tr["ei"]])
    tr.insert(2, "청산일", dates[tr["xi"]])
    tr["수익률(%)"] = (tr["청산가"] / tr["진입가"] - 1) * 100
    tr["보유일"] = tr["xi"] - tr["ei"]
    return tr.drop(columns=["j", "ei", "xi"])


def pf_payoff(r):
    """공통 지표: PF = 총이익 ÷ 총손실, 손익비 = 평균 이익 ÷ 평균 손실 (거래별 수익률 기준, 균등 비중)"""
    w, l = r[r > 0], r[r < 0]
    return {"PF": w.sum() / -l.sum() if len(l) else np.nan,
            "손익비": w.mean() / -l.mean() if len(w) and len(l) else np.nan}


def by_market(eq, d, tr, spy):
    """시장 국면별 성과 (기록·진단용). 하루 수익률은 전 거래일 종가 기준 국면, 거래는 신호일(진입 전날) 종가 기준 국면."""
    prev = market_regime(spy).shift(1).fillna("na")
    e = pd.Series(np.asarray(eq, dtype=float), index=d)
    dr, sr = e.pct_change().fillna(0), spy.reindex(d).pct_change().fillna(0)
    pm = prev.reindex(d)
    known = int((pm != "na").sum())
    rows = []
    for code, name in MARKET.items():
        m = (pm == code).to_numpy()
        n = int(m.sum())
        row = {"시장 국면": name, "거래일": n, "기간 비중(%)": n / known * 100 if known else np.nan}
        for label, r in (("전략", dr[m]), ("SPY", sr[m])):
            c = (1 + r).cumprod()
            row |= {f"{label} 누적(%)": (c.iloc[-1] - 1) * 100 if n else np.nan,
                    f"{label} 연환산(%)": (c.iloc[-1] ** (252 / n) - 1) * 100 if n else np.nan,
                    f"{label} 이은 낙폭(%)": min((c / c.cummax() - 1).min(), c.min() - 1, 0) * 100 if n else np.nan}
        t = tr[prev.reindex(pd.DatetimeIndex(tr["진입일"])).to_numpy() == code] if len(tr) else tr
        r = t["수익률(%)"] if len(t) else pd.Series(dtype=float)
        row |= {"거래수": int(len(t)), "승률(%)": (r > 0).mean() * 100 if len(t) else np.nan,
                "평균 수익률(%)": r.mean() if len(t) else np.nan, **pf_payoff(r)}
        rows.append(row)
    return pd.DataFrame(rows)


def trade_stats(tr, invested):
    if tr.empty:
        return {"거래수": 0}
    r = tr["수익률(%)"]
    return {
        "거래수": int(len(tr)), "승률(%)": (r > 0).mean() * 100, "평균 수익률(%)": r.mean(),
        **pf_payoff(r),
        "평균 이익(%)": r[r > 0].mean(), "평균 손실(%)": r[r <= 0].mean(),
        "평균 보유(거래일)": tr["보유일"].mean(),
        "손절 비율(%)": (tr["청산사유"] == "손절").mean() * 100,
        "평균 투자비중(%)": np.mean(invested) * 100,
    }


def walk_forward(A, dates, rules, bt):
    wf, grid = bt["walk_forward"], bt["grid"]
    combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    test_start = pd.Timestamp(bt["start"]) + pd.DateOffset(years=wf["train_years"])
    rows, rets = [], []
    while test_start < dates[-1]:
        a = dates.searchsorted(test_start - pd.DateOffset(years=wf["train_years"]))
        b = dates.searchsorted(test_start)
        c = min(dates.searchsorted(test_start + pd.DateOffset(years=wf["test_years"])), len(dates))
        if c - b < 20:
            break
        scored = []
        for combo in combos:
            prm = {**rules, **combo}
            eq, _, tr = simulate(A, prm, bt, a, b)
            scored.append((len(tr) >= wf["min_trades"], metrics(eq, dates[a:b])["CAGR(%)"], combo))
        ok = [x for x in scored if x[0]] or scored
        _, train_cagr, best = max(ok, key=lambda x: x[1])
        eq, _, tr = simulate(A, {**rules, **best}, bt, b, c)
        m = metrics(eq, dates[b:c])
        rows.append({"학습 기간": f"{dates[a]:%Y-%m-%d} ~ {dates[b - 1]:%Y-%m-%d}",
                     "시험 기간": m["기간"], **{f"선택 {k}": v for k, v in best.items()},
                     "학습 CAGR(%)": train_cagr, "시험 CAGR(%)": m["CAGR(%)"],
                     "시험 MaxDD(%)": m["MaxDD(%)"], "시험 거래수": len(tr)})
        rets.append(pd.Series(eq, index=dates[b:c]).pct_change().fillna(0.0))
        test_start = dates[c - 1] + pd.Timedelta(days=1)
    oos = pd.concat(rets) if rets else pd.Series(dtype=float)
    return pd.DataFrame(rows), oos


def monte_carlo(ret, runs, block, horizon=252, seed=42):
    r = ret.dropna().to_numpy()
    if len(r) < block * 3:
        return None
    rng = np.random.default_rng(seed)
    k = int(np.ceil(horizon / block))
    ann, mdd = [], []
    for _ in range(runs):
        path = np.concatenate([r[s:s + block] for s in rng.integers(0, len(r) - block, k)])[:horizon]
        eq = np.cumprod(1 + path)
        ann.append((eq[-1] - 1) * 100)
        mdd.append((eq / np.maximum.accumulate(eq) - 1).min() * 100)
    q = [5, 50, 95]
    return pd.DataFrame({"1년 수익률(%)": np.percentile(ann, q), "1년 내 MaxDD(%)": np.percentile(mdd, q)},
                        index=pd.Index(["나쁜 경우(하위 5%)", "중간(50%)", "좋은 경우(상위 5%)"], name="구분"))


RECENT_EARNINGS_DAYS = 120   # 분기(약 91일) + 여유: 실적 발표가 정상이면 이 안에 한 번은 있음


def recent_earnings_coverage(names, earn, asof, days=RECENT_EARNINGS_DAYS):
    """기준일 asof 이전 days 일(asof 포함) 안에 실적일이 하나라도 있는 종목 비율(%).
    전체 커버리지는 '날짜가 하나라도 있는 비율'이라 캐시가 낡아도 떨어지지 않는다 — 이 값이 낡음을 잡는다.
    asof 뒤(예정) 날짜는 세지 않는다."""
    if not len(names):
        return 0.0
    hi = np.datetime64(pd.Timestamp(asof).date(), "D")
    lo = hi - np.timedelta64(days, "D")
    return float(np.mean([t in earn and bool(((earn[t] >= lo) & (earn[t] <= hi)).any()) for t in names]) * 100)


def main():
    cfg = load_config()
    rules, bt = cfg["rules"], cfg["backtest"]
    start = pd.Timestamp(bt["start"])
    dl = (start - pd.Timedelta(days=450)).strftime("%Y-%m-%d")

    print("[1/4] 데이터 다운로드 + 실적일")
    p = download_prices(get_universe(rules["universe"]), dl)
    dates, names = p["Close"].index, p["Close"].columns
    spy = download_prices(["SPY"], dl)["Close"]["SPY"].reindex(dates).ffill()
    exits = sorted({rules["exit_sma"], *bt["grid"].get("exit_sma", [])})
    ind = add_indicators(p, spy, exits)
    earn = load_earnings(list(names), bt["earnings_sleep_sec"], bt["earnings_fetch_max_minutes"])
    ind["earn_ok"] = earnings_ok(dates, names, earn, rules)
    coverage = np.mean([t in earn for t in names]) * 100
    A = to_arrays(p, ind)
    i0 = dates.searchsorted(start)
    asof = dates[-1]

    print("[2/4] 기본 규칙 백테스트")
    eq, inv, tr = simulate(A, rules, bt, i0, len(dates))
    d = dates[i0:]
    tr = trades_df(tr, names, dates)
    full = pd.DataFrame([{"구분": "전략 (기본 규칙, 전체)", **metrics(eq, d)},
                         {"구분": "SPY (같은 기간)", **metrics(spy.iloc[i0:].to_numpy(), d)}])

    print("[3/4] 워크포워드")
    wf, oos = walk_forward(A, dates, rules, bt)
    if len(oos):
        oos_eq = (1 + oos).cumprod()
        full = pd.concat([full, pd.DataFrame([
            {"구분": "전략 (워크포워드 시험구간 연결)", **metrics(oos_eq.to_numpy(), oos_eq.index)},
            {"구분": "SPY (시험구간)", **metrics(spy.reindex(oos_eq.index).to_numpy(), oos_eq.index)}])])
    full = full.set_index("구분")

    print("[4/4] 몬테카를로")
    mc_src = oos if len(oos) else pd.Series(eq, index=d).pct_change()
    mc = monte_carlo(mc_src, bt["monte_carlo"]["runs"], bt["monte_carlo"]["block_days"])

    # ----- 판정 -----
    key = "전략 (워크포워드 시험구간 연결)" if len(oos) else "전략 (기본 규칙, 전체)"
    spy_key = "SPY (시험구간)" if len(oos) else "SPY (같은 기간)"
    beat = full.loc[key, "CAGR(%)"] > full.loc[spy_key, "CAGR(%)"]
    verdict = ("✅ 처음 보는 기간에서 SPY CAGR을 이김 → 생존편향 없는 데이터로 재검증할 가치 있음" if beat else
               "❌ 처음 보는 기간에서 SPY CAGR을 못 이김 → 생존편향(결과 부풀림)까지 감안하면 실제로도 못 이길 가능성이 높음")
    notes = [verdict,
             "⚠️ 현재 지수 구성종목만 사용(상장폐지·편출 종목 없음) → 결과가 실제보다 좋게 나오는 방향의 편향",
             "가격은 수정주가(배당·분할 반영), 신호는 종가 판단 → 다음날 시가 체결, 비용은 매수·매도 각 "
             f"{bt['slippage_bps'] / 100:.2f}%",
             f"실적 제외 규칙(발표 {rules['earnings_exclude_days']}일 전 ~ {rules['exclude_recent_earnings_days']}일 후 "
             f"진입 안 함): 실적일 확보 종목 {coverage:.1f}% ({sum(t in earn for t in names)}/{len(names)})"]
    if coverage < 70:
        notes.append(f"⚠️ 실적일 커버리지 {coverage:.1f}% < 70% → 실적 제외 규칙이 일부 종목에만 적용됨. "
                     "다시 실행하면 캐시에 없는 종목을 이어서 받음")
    recent = recent_earnings_coverage(names, earn, asof)
    if recent < 70:
        notes.append(f"⚠️ 최근 {RECENT_EARNINGS_DAYS}일 실적일 확보 종목 {recent:.1f}% < 70% → 실적일 캐시가 낡음 "
                     "(이미 받은 종목은 다시 받지 않음). 최근 구간의 실적 제외 규칙이 일부 종목에만 적용됨")

    # ----- 저장 -----
    out = "results/backtest"
    os.makedirs(out, exist_ok=True)
    tag = f"{asof:%Y-%m-%d}"
    stats = pd.DataFrame([trade_stats(tr, inv)]).T.rename(columns={0: "값"})
    mkt = by_market(eq, d, tr, spy)
    with pd.ExcelWriter(f"{out}/{tag}_backtest.xlsx", engine="openpyxl") as w:
        round2(full).to_excel(w, sheet_name="요약")
        stats.to_excel(w, sheet_name="거래통계")
        round2(mkt).to_excel(w, sheet_name="국면별", index=False)
        round2(wf).to_excel(w, sheet_name="워크포워드", index=False)
        if mc is not None:
            round2(mc).to_excel(w, sheet_name="몬테카를로")
        round2(tr).to_excel(w, sheet_name="거래내역", index=False)
        pd.DataFrame({"전략": eq, "SPY": spy.iloc[i0:].to_numpy() / spy.iloc[i0]}, index=d
                     ).round(4).to_excel(w, sheet_name="자산곡선")
        pd.DataFrame({"메모": notes}).to_excel(w, sheet_name="메모", index=False)
        cfg_rows = [{"항목": f"{sec}.{k}", "값": str(v)} for sec in ("rules", "backtest")
                    for k, v in cfg[sec].items()]
        pd.DataFrame(cfg_rows).to_excel(w, sheet_name="설정", index=False)

    fig, ax = plt.subplots(2, 1, figsize=(10, 8))
    ax[0].plot(d, eq / eq[0], label="Strategy (default rules)")
    ax[0].plot(d, spy.iloc[i0:] / spy.iloc[i0], label="SPY")
    ax[0].set_title("Full period (in-sample)")
    if len(oos):
        ax[1].plot(oos_eq.index, oos_eq, label="Strategy (walk-forward OOS)")
        s2 = spy.reindex(oos_eq.index)
        ax[1].plot(s2.index, s2 / s2.iloc[0], label="SPY")
        ax[1].set_title("Walk-forward out-of-sample")
    for a in ax:
        a.set_yscale("log")
        a.yaxis.set_major_formatter(ScalarFormatter())
        a.yaxis.set_minor_formatter(NullFormatter())
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out}/{tag}_equity.png", dpi=110)

    st = trade_stats(tr, inv)
    md = [f"# 백테스트 결과 ({tag} close 기준 데이터)", "", *[f"- {x}" for x in notes], "",
          "## 성과", md_table(full), "", "## 거래 통계 (기본 규칙)",
          md_table(pd.DataFrame([st]), index=False), "",
          "## 시장 국면별 (기본 규칙, 전체 기간)",
          REGIME_NOTE, "",
          md_table(mkt, index=False), "",
          "## 워크포워드", md_table(wf, index=False) if len(wf) else "기간 부족", ""]
    if mc is not None:
        md += ["## 몬테카를로 (향후 1년 분포)", md_table(mc), ""]
    md += [f"![equity](./{tag}_equity.png)", "", f"전체 표: `{out}/{tag}_backtest.xlsx`"]
    write_markdown("\n".join(md), f"{out}/latest.md")
    print("완료:", verdict)


if __name__ == "__main__":
    main()
