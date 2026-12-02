"""공통 함수: 설정, 종목 목록, 가격 다운로드, 지표, 진입 조건, 리포트 출력"""
import io
import os
import time

import numpy as np
import pandas as pd
import requests
import yaml
import yfinance as yf

FIELDS = ["Open", "High", "Low", "Close", "Volume"]
WIKI = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}
UNIVERSES = {"sp500": ["sp500"], "sp1500": ["sp500", "sp400", "sp600"]}


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------- 종목 목록 ----------------
def _wiki_symbols(url):
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (swing-lab)"}, timeout=30).text
    for table in pd.read_html(io.StringIO(html)):
        for col in table.columns:
            if str(col).strip().lower() in ("symbol", "ticker", "ticker symbol"):
                return table[col].astype(str).str.strip().tolist()
    raise ValueError(f"종목 표를 찾지 못함: {url}")


def get_universe(name):
    """Wikipedia에서 현재 지수 구성종목을 가져옴. 실패하면 마지막으로 저장된 목록 사용."""
    cache = f"data/universe_{name}.csv"
    try:
        tickers = []
        for key in UNIVERSES[name]:
            tickers += _wiki_symbols(WIKI[key])
        tickers = sorted({t.replace(".", "-") for t in tickers if t and t.lower() != "nan"})
        if len(tickers) < 400:
            raise ValueError(f"종목 수 비정상: {len(tickers)}")
        os.makedirs("data", exist_ok=True)
        pd.Series(tickers, name="ticker").to_csv(cache, index=False)
        print(f"[종목] {name}: {len(tickers)}개 (Wikipedia)")
    except Exception as e:
        print(f"[종목] Wikipedia 실패 ({e}) → 저장된 목록 사용")
        tickers = pd.read_csv(cache)["ticker"].tolist()
    return tickers


# ---------------- 가격 다운로드 ----------------
def download_prices(tickers, start, chunk=100, retries=3):
    """yfinance 일봉(수정주가). 반환: {'Open': 날짜x종목 DataFrame, ...}"""
    tickers = list(dict.fromkeys(tickers))
    parts = {f: [] for f in FIELDS}
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        df = None
        for attempt in range(retries):
            try:
                df = yf.download(batch, start=start, auto_adjust=True, actions=False,
                                 group_by="column", threads=True, progress=False)
                if df is not None and not df.empty:
                    break
            except Exception as e:
                print(f"  재시도 {attempt + 1}/{retries}: {e}")
            time.sleep(5 * (attempt + 1))
        if df is None or df.empty:
            print(f"  [경고] {batch[0]} 묶음 다운로드 실패")
            continue
        if not isinstance(df.columns, pd.MultiIndex):
            df.columns = pd.MultiIndex.from_product([df.columns, batch[:1]])
        for f in FIELDS:
            if f in df.columns.get_level_values(0):
                parts[f].append(df[f])
        print(f"  다운로드 {min(i + chunk, len(tickers))}/{len(tickers)}")
        time.sleep(1)

    panel = {}
    for f in FIELDS:
        d = pd.concat(parts[f], axis=1)
        d = d.loc[:, ~d.columns.duplicated()]
        d.index = pd.to_datetime(d.index)
        if d.index.tz is not None:
            d.index = d.index.tz_convert(None)
        panel[f] = d.sort_index()
    close = panel["Close"].dropna(axis=1, how="all")
    return {f: panel[f].reindex(index=close.index, columns=close.columns).astype(float)
            for f in FIELDS}


# ---------------- 실적 발표일 ----------------
EARNINGS_CACHE = "data/earnings.csv"


def _fetch_earnings(ticker):
    """과거·예정 실적 발표일 (미국 동부 기준 날짜). 표가 없으면 [], 요청 실패면 예외."""
    df = yf.Ticker(ticker).get_earnings_dates(limit=60)
    if df is None or df.empty:
        return []
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    return sorted({d.strftime("%Y-%m-%d") for d in idx.normalize()})


def load_earnings(tickers, sleep=1.0, max_minutes=60, cache=EARNINGS_CACHE):
    """종목별 실적 발표일 {티커: datetime64[D] 배열}. data/earnings.csv에 캐시하고
    캐시에 없는 종목만 새로 받음. 실적 정보가 없는 종목은 날짜 빈칸으로 저장(다시 요청 안 함).
    요청 실패 종목은 저장하지 않아 다음 실행 때 다시 시도."""
    rows = pd.read_csv(cache, dtype=str) if os.path.exists(cache) else pd.DataFrame(columns=["ticker", "date"])
    todo = [t for t in dict.fromkeys(tickers) if t not in set(rows["ticker"])]
    if todo:
        print(f"[실적일] 캐시에 없는 {len(todo)}개 종목 요청")
    new, fails, t0 = [], 0, time.time()

    def save():
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        pd.concat([rows, pd.DataFrame(new, columns=["ticker", "date"])]).sort_values(
            ["ticker", "date"]).to_csv(cache, index=False)

    for i, t in enumerate(todo, 1):
        if time.time() - t0 > max_minutes * 60:
            print(f"  [실적일] 시간 한도 {max_minutes}분 도달 → 남은 {len(todo) - i + 1}개는 다음 실행에")
            break
        try:
            dates = _fetch_earnings(t)
            new += [(t, d) for d in dates] or [(t, None)]
            fails = 0
        except Exception as e:
            fails += 1
            print(f"  [실적일] {t} 실패: {e}")
            if fails >= 5:
                print("  [실적일] 연속 실패 5회 → 이번 실행은 수집 중단")
                break
            time.sleep(30 * fails)   # rate limit이면 길게 쉼
        time.sleep(sleep)
        if i % 50 == 0:
            save()
            print(f"  실적일 {i}/{len(todo)}")
    if todo:
        save()
        rows = pd.read_csv(cache, dtype=str)
    out = {}
    for t, g in rows.dropna(subset=["date"]).groupby("ticker"):
        out[t] = np.sort(pd.to_datetime(g["date"]).to_numpy().astype("datetime64[D]"))
    return out


def earnings_ok(index, columns, earnings, r):
    """날짜x종목 bool: 신호일 d 기준 [d - 발표후 일수, d + 발표전 일수] 안에 실적 발표가 없으면 True.
    실적 정보가 없는 종목은 True (스크리너와 동일: 모르면 제외하지 않음)."""
    ahead, behind = int(r["earnings_exclude_days"]), int(r["exclude_recent_earnings_days"])
    d = pd.DatetimeIndex(index).to_numpy().astype("datetime64[D]")
    ok = np.ones((len(d), len(columns)), dtype=bool)
    for j, t in enumerate(columns):
        e = earnings.get(t)
        if e is None or len(e) == 0:
            continue
        k = np.searchsorted(e, d - np.timedelta64(behind, "D"))   # d-behind 이후 첫 실적일
        nxt = e[np.minimum(k, len(e) - 1)]
        ok[:, j] = ~((k < len(e)) & (nxt <= d + np.timedelta64(ahead, "D")))
    return pd.DataFrame(ok, index=index, columns=columns)


# ---------------- 지표 ----------------
def rsi(close, n=2):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 * up / (up + dn)


def atr(high, low, close, n=14):
    pc = close.shift(1)
    tr = np.maximum(np.maximum(high - low, (high - pc).abs()), (low - pc).abs())
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def add_indicators(p, spy_close, exit_smas=(5,)):
    c, h, l, v = p["Close"], p["High"], p["Low"], p["Volume"]
    spy = spy_close.reindex(c.index)
    spy_ret = spy.pct_change(63, fill_method=None)
    spy_up = spy > spy.rolling(200).mean()   # 200일 미만 구간은 False (진입 불가)
    ind = {
        "sma200": c.rolling(200).mean(),
        "rsi2": rsi(c, 2),
        "atr14": atr(h, l, c, 14),
        "dv50": (c * v).rolling(50).mean(),
        "rs63": c.pct_change(63, fill_method=None).sub(spy_ret, axis=0) * 100,
        "hi252": c.rolling(252, min_periods=200).max(),
        "rvol": v / v.rolling(50).mean(),
        # 종목별 배열과 같은 모양으로 맞춤 (백테스트의 2차원 인덱싱용)
        "spy_up": pd.DataFrame(np.repeat(spy_up.to_numpy()[:, None], c.shape[1], axis=1),
                               index=c.index, columns=c.columns),
    }
    for n in exit_smas:
        ind[f"sma{n}"] = c.rolling(int(n)).mean()
    return ind


def entry_mask(c, ind, r):
    """진입 조건 (스크리너·백테스트 공용). numpy 배열과 pandas 둘 다 됨."""
    with np.errstate(invalid="ignore", divide="ignore"):
        m = (c >= r["min_price"]) & (ind["dv50"] >= r["min_dollar_volume_m"] * 1e6)
        m = m & (ind["rs63"] >= r["min_rs_63d"])
        m = m & (c / ind["hi252"] * 100 >= r["min_pct_of_52w_high"])
        m = m & (ind["rsi2"] < r["rsi_entry"])
        if r["require_above_sma200"]:
            m = m & (c > ind["sma200"])
        if r.get("require_spy_above_sma200", True):
            m = m & (ind["spy_up"] > 0)
        if "earn_ok" in ind:   # 백테스트: 과거 실적일 기준 (스크리너는 다음 실적일 조회로 같은 규칙 적용)
            m = m & (ind["earn_ok"] > 0)
    return m


# ---------------- 출력 ----------------
# 시장 국면 분류 — 성과를 나눠 보는 용도(진입 규칙 아님). 정의: docs/국면별_성과_기준.md (chart-ai·ai-securities 와 같음)
MARKET = {"up": "상승", "side": "횡보", "down": "하락"}
import corecfg
_K = corecfg.params('common')
REGIME_MA, REGIME_LOOKBACK, REGIME_BAND = _K["REGIME_MA"], _K["REGIME_LOOKBACK"], _K["REGIME_BAND"]


def market_regime(spy_close, ma=REGIME_MA, lookback=REGIME_LOOKBACK, band=REGIME_BAND):
    """날짜별 국면 코드(그날 종가 기준). 상승·하락·횡보 기준 수치는 비공개 설정에 있다. 자료 부족 = na"""
    m, mom = spy_close.rolling(ma).mean(), spy_close / spy_close.shift(lookback) - 1
    out = pd.Series("side", index=spy_close.index)
    out[(spy_close > m) & (mom >= band)] = "up"
    out[(spy_close < m) & (mom <= -band)] = "down"
    out[m.isna() | mom.isna()] = "na"
    return out


def round2(df):
    """숫자 열만 소수점 2자리"""
    return df.round({c: 2 for c in df.select_dtypes("number").columns})


def md_table(df, index=True):
    d = (df.reset_index() if index else df).astype(object)
    lines = ["| " + " | ".join(str(c) for c in d.columns) + " |",
             "|" + "---|" * len(d.columns)]
    for row in d.itertuples(index=False):
        cells = []
        for v in row:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("N/A")
            elif isinstance(v, (bool, np.bool_)):
                cells.append(str(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{v:,.2f}")
            elif isinstance(v, pd.Timestamp):
                cells.append(f"{v:%Y-%m-%d}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_markdown(md, path):
    """repo에 .md로 저장 + GitHub Actions 실행 화면 요약에도 표시"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(md)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(md + "\n")
