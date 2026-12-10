"""[매일 자동] RSI2 Trend Pullback 후보 → results/screener/날짜.xlsx + latest.md"""
import os
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import yfinance as yf

import market_session   # 미국 거래일 회차 (실행 제어만, 전략과 무관)

from common import (add_indicators, download_prices, entry_mask, get_universe,
                    load_config, md_table, round2, write_markdown)

MARKET = ["SPY", "QQQ", "IWM", "^VIX"]


def next_earnings(ticker):
    try:
        cal = yf.Ticker(ticker).calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if dates:
            return pd.Timestamp(dates[0]).normalize()
    except Exception:
        pass
    return None


def market_table(mk):
    rows = []
    for t in MARKET:
        c = mk["Close"][t].dropna() if t in mk["Close"] else pd.Series(dtype=float)
        if len(c) < 2:
            rows.append({"티커": t, "종가": np.nan})
            continue
        row = {"티커": t, "종가": c.iloc[-1], "등락(%)": (c.iloc[-1] / c.iloc[-2] - 1) * 100}
        if t != "^VIX":
            for n in (20, 50, 200):
                row[f"SMA{n} 대비(%)"] = (c.iloc[-1] / c.rolling(n).mean().iloc[-1] - 1) * 100
        rows.append(row)
    return pd.DataFrame(rows).set_index("티커")


def main():
    target = os.getenv("TARGET_SESSION", "")   # 게이트가 정한 회차(미국 거래일). 없으면 예전대로 최신 자료로 진행
    if target and market_session.too_late(target, datetime.now(timezone.utc)):
        print(f"회차 {target} 처리 시작이 다음 장 시작에 너무 가까움 — 저장 없이 건너뜀 (지난 판단 소급 금지)")
        market_session.mark("not_ready")
        return
    cfg = load_config()
    r, s = cfg["rules"], cfg["screener"]
    start = (date.today() - timedelta(days=550)).isoformat()

    print("[1/3] 시장 지표")
    mk = download_prices(MARKET, start)
    market = market_table(mk)

    print("[2/3] 종목 데이터")
    p = download_prices(get_universe(r["universe"]), start)
    asof = p["Close"].index[-1]
    if target and f"{asof:%Y-%m-%d}" != target:
        print(f"회차 {target} 자료 미준비(최신 {asof:%Y-%m-%d}) — 저장 없이 건너뜀")
        market_session.mark("not_ready")
        return
    spy = mk["Close"]["SPY"].reindex(p["Close"].index).ffill()
    ind = add_indicators(p, spy, [r["exit_sma"]])

    c = p["Close"].iloc[-1]
    last = {k: v.iloc[-1] for k, v in ind.items()}
    mask = entry_mask(c, last, r)
    x = f"sma{r['exit_sma']}"
    df = pd.DataFrame({
        "종가": c,
        "RSI2": last["rsi2"],
        f"SMA{r['exit_sma']}(청산선)": last[x],
        "SMA200 대비(%)": (c / last["sma200"] - 1) * 100,
        "RS63(%p)": last["rs63"],
        "52주고점 대비(%)": c / last["hi252"] * 100,
        "ATR14": last["atr14"],
        "ATR%": last["atr14"] / c * 100,
        "RVOL": last["rvol"],
        "거래대금50일($M)": last["dv50"] / 1e6,
    })[mask]
    if r["atr_stop_mult"] > 0:
        df["참고손절(종가기준)"] = df["종가"] - r["atr_stop_mult"] * df["ATR14"]
        df["손절폭(%)"] = r["atr_stop_mult"] * df["ATR%"]
    if r["rank_by"] == "rs":
        df = df.sort_values("RS63(%p)", ascending=False)
    else:
        df = df.sort_values("RSI2")
    df.index.name = "티커"

    print(f"[3/3] 실적일 확인 ({min(len(df), s['max_results'] * 2)}개)")
    df = df.head(s["max_results"] * 2).copy()
    earn = [next_earnings(t) for t in df.index]
    days = np.array([(e - asof).days if e is not None else np.nan for e in earn], dtype=float)
    recent_n = r["exclude_recent_earnings_days"]
    labels = []
    for e, dd in zip(earn, days):
        if e is None:
            labels.append("N/A")
        elif dd >= 0:
            labels.append(e.strftime("%Y-%m-%d"))
        elif dd >= -recent_n:
            labels.append(f"{e:%Y-%m-%d} (실적 직후)")
        else:
            labels.append("N/A(다음 일정 미갱신)")
    df["다음 실적일"] = labels
    df["실적까지(일)"] = np.where(days >= -recent_n, days, np.nan)
    with np.errstate(invalid="ignore"):
        near = (days >= 0) & (days <= r["earnings_exclude_days"])
        recent = (days < 0) & (days >= -recent_n)
    excl_near, excl_recent = list(df.index[near]), list(df.index[recent])
    df = df[~(near | recent)].head(s["max_results"])

    # ----- 경고 -----
    notes = []
    stale = (pd.Timestamp(date.today()) - asof).days
    if stale > 4:
        notes.append(f"⚠️ 데이터가 {stale}일 전 것입니다 (기준 {asof:%Y-%m-%d}).")
    spy_vs200 = market.loc["SPY"].get("SMA200 대비(%)", np.nan)
    if r.get("require_spy_above_sma200", True):
        if not last["spy_up"].any():   # entry_mask와 같은 지표로 판단
            notes.append("⛔ SPY가 200일선 아래 → 규칙상 신규 진입 없음.")
    elif pd.notna(spy_vs200) and spy_vs200 < 0:
        notes.append("⚠️ SPY가 200일선 아래 → 시장 역풍, 후보 신뢰도를 낮게 보세요.")
    if excl_near:
        notes.append(f"실적 {r['earnings_exclude_days']}일 이내로 제외: {', '.join(excl_near)}")
    if excl_recent:
        notes.append(f"실적 발표 직후({recent_n}일 이내)라 제외: {', '.join(excl_recent)}")

    # ----- 저장 -----
    os.makedirs("results/screener", exist_ok=True)
    xlsx = f"results/screener/{asof:%Y-%m-%d}.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        (round2(df) if len(df) else pd.DataFrame({"결과": ["조건에 맞는 종목 없음"]})
         ).to_excel(w, sheet_name="후보")
        round2(market).to_excel(w, sheet_name="시장")
        pd.DataFrame({"메모": notes or ["특이사항 없음"]}).to_excel(w, sheet_name="메모", index=False)
        pd.DataFrame([{"항목": k, "값": str(v)} for k, v in r.items()]).to_excel(
            w, sheet_name="규칙", index=False)

    show = ["종가", "RSI2", "RS63(%p)", "ATR%", "다음 실적일"]
    if "참고손절(종가기준)" in df:
        show.insert(4, "참고손절(종가기준)")
    md = [f"# 스크리너 결과 ({asof:%Y-%m-%d} close 기준)", "",
          *[f"- {n}" for n in notes], "", "## 시장", md_table(market), "",
          f"## 후보 {len(df)}개", md_table(df[show]) if len(df) else "조건에 맞는 종목 없음", "",
          f"전체 표: `{xlsx}`"]
    write_markdown("\n".join(md), "results/screener/latest.md")
    print(f"완료: 후보 {len(df)}개 → {xlsx}")


if __name__ == "__main__":
    main()
