"""자료 품질 결정론 검사 — 비공개 저장소의 결과·자료 파일을 읽어 문제 건수만 센다.

- 읽기만 한다. 파일을 고치지 않고, 네트워크·API 를 쓰지 않는다.
- 실행 워크플로에는 연결하지 않는다 (수동: python datacheck.py <비공개 저장소 폴더> [--asof YYYY-MM-DD]).
- 출력은 검사 이름·파일·열·건수·예시 행 번호뿐이다. 문턱값은 자료 품질 안전 한도이고 전략 수치가 아니다.
- 날짜 검사는 market_session 의 NYSE 달력(휴장일·주말)을 쓴다.
"""
import os
import sys
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

import market_session as M

JUMP_PCT = 50.0      # 하루·한 구간 수익률 절댓값이 이보다 크면 '급변'으로 센다 (자료 오류 의심 표시용, 전략 수치 아님)
MAX_SAMPLES = 5      # 문제마다 보여 줄 예시 행 수


@dataclass
class Issue:
    file: str
    check: str
    column: str
    count: int
    total: int
    samples: list = field(default_factory=list)


class Report:
    def __init__(self):
        self.issues, self.checked = [], []

    def add(self, file, check, column, bad, total=None, labels=None):
        """bad: bool 배열(문제 행) 또는 건수. 0 건이면 '검사함'으로만 남긴다."""
        if isinstance(bad, (int, np.integer)):
            n, samples = int(bad), []
            total = n if total is None else total
        else:
            bad = np.asarray(bad, dtype=bool)
            n, total = int(bad.sum()), len(bad) if total is None else total
            idx = np.flatnonzero(bad)[:MAX_SAMPLES]
            samples = [str(labels[i]) if labels is not None else int(i) for i in idx]
        self.checked.append((file, check, column))
        if n:
            self.issues.append(Issue(file, check, column, n, int(total), samples))
        return n

    def count(self, check=None, file=None):
        return sum(i.count for i in self.issues if (check is None or i.check == check) and (file is None or i.file == file))

    def markdown(self):
        lines = [f"검사 {len(self.checked)}개 · 문제 {len(self.issues)}종", "",
                 "| 파일 | 검사 | 열 | 건수 | 전체 | 예시(행 번호·값) |", "|---|---|---|---|---|---|"]
        for i in self.issues:
            lines.append(f"| {i.file} | {i.check} | {i.column} | {i.count} | {i.total} | {', '.join(map(str, i.samples))} |")
        return "\n".join(lines)


# ───────── 날짜 도우미 ─────────
def to_dates(s):
    """문자열·시각 → date 배열(못 읽으면 None). 시각이 붙어 있어도 날짜만 본다."""
    d = pd.to_datetime(pd.Series(s), errors="coerce")
    return np.array([x.date() if pd.notna(x) else None for x in d], dtype=object)


def trading_days_between(a, b):
    """a 다음 거래일부터 b 까지 거래일 수 (a<b). a>=b 면 0."""
    n, d = 0, a
    while d < b:
        d = M.next_trading_day(d)
        if d <= b:
            n += 1
    return n


# ───────── 개별 검사 (DataFrame 하나) ─────────
def missing(rep, name, df, cols):
    for c in cols:
        if c not in df.columns:
            rep.add(name, "열 없음", c, 1, 1)
            continue
        v = df[c]
        bad = v.isna() | (v.astype(str).str.strip() == "")
        rep.add(name, "결측", c, bad.to_numpy())


def duplicates(rep, name, df, keys):
    keys = [k for k in keys if k in df.columns]
    if keys:
        bad = df.duplicated(keys, keep="first").to_numpy()
        rep.add(name, "중복 행", "+".join(keys), bad, labels=df.index)


def unparseable_dates(rep, name, df, col):
    raw = df[col]
    d = to_dates(raw)
    bad = np.array([x is None for x in d]) & raw.notna().to_numpy()
    rep.add(name, "날짜 형식 오류", col, bad, labels=df.index)
    return d


def order(rep, name, df, col):
    """덧붙이기 장부: 날짜가 앞 행보다 이르면 역순."""
    d = pd.to_datetime(df[col], errors="coerce")
    bad = (d < d.cummax().shift(1)).to_numpy()
    rep.add(name, "날짜 역순", col, bad, labels=df.index)


def future(rep, name, df, col, asof):
    d = to_dates(df[col])
    bad = np.array([x is not None and x > asof for x in d])
    rep.add(name, "미래 날짜", col, bad, labels=df.index)


def non_trading(rep, name, df, col):
    d = to_dates(df[col])
    bad = np.array([x is not None and not M.is_trading_day(x) for x in d])
    rep.add(name, "휴장일 날짜", col, bad, labels=[f"{i}:{x}" for i, x in zip(df.index, d)])


def not_after(rep, name, df, a, b, strict=False, check="날짜 순서 역전"):
    """a 가 b 보다 늦으면(또는 strict 면 같아도) 문제. 둘 중 하나라도 비면 넘어간다."""
    da, db = to_dates(df[a]), to_dates(df[b])
    bad = np.array([x is not None and y is not None and (x >= y if strict else x > y) for x, y in zip(da, db)])
    rep.add(name, check, f"{a}≤{b}" if not strict else f"{a}<{b}", bad, labels=df.index)


def positive(rep, name, df, cols):
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            rep.add(name, "0·음수 가격", c, (v <= 0).to_numpy(), labels=df.index)


def non_negative(rep, name, df, cols):
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            rep.add(name, "음수", c, (v < 0).to_numpy(), labels=df.index)


def in_range(rep, name, df, col, lo, hi, integer=False):
    v = pd.to_numeric(df[col], errors="coerce")
    bad = (v < lo) | (v > hi)
    if integer:
        bad = bad | (v.notna() & (v % 1 != 0))
    rep.add(name, f"범위 이탈[{lo},{hi}]", col, bad.to_numpy(), labels=df.index)


def jumps(rep, name, df, cols, limit=JUMP_PCT):
    """퍼센트 수익률 열의 절댓값이 limit 초과면 '급변' (분할·자료 오류 의심 표시)."""
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            rep.add(name, f"급변(절댓값>{limit:g}%)", c, (v.abs() > limit).to_numpy(), labels=df.index)


def price_jumps(rep, name, df, date_col, key_col, price_col, limit=JUMP_PCT):
    """같은 키(종목)의 연속 행 가격 변화가 limit% 를 넘으면 급변."""
    d = df[[date_col, key_col, price_col]].copy()
    d["_d"] = pd.to_datetime(d[date_col], errors="coerce")
    d["_p"] = pd.to_numeric(d[price_col], errors="coerce")
    d = d.sort_values([key_col, "_d"])
    chg = d.groupby(key_col)["_p"].pct_change(fill_method=None).abs() * 100
    bad = pd.Series(False, index=df.index)
    bad.loc[chg.index] = (chg > limit).to_numpy()
    rep.add(name, f"가격 급변>{limit:g}%", price_col, bad.to_numpy(), labels=df.index)


def session_gaps(rep, name, df, col, start=None):
    """매일 쌓이는 장부: 처음~마지막 날짜 사이 거래일 중 빠진 회차."""
    d = sorted({x for x in to_dates(df[col]) if x is not None and (start is None or x >= start)})
    if len(d) < 2:
        return []
    have, miss, cur = set(d), [], d[0]
    while cur < d[-1]:
        cur = M.next_trading_day(cur)
        if cur not in have:
            miss.append(cur.isoformat())
    rep.add(name, "빠진 거래일", col, len(miss), trading_days_between(d[0], d[-1]) + 1)
    if miss:
        rep.issues[-1].samples = miss[:MAX_SAMPLES]
    return miss


def stale_open(rep, name, df, date_col, open_mask, asof, max_days, check="미완료 정체"):
    """open_mask 행(아직 안 끝난 행) 중 date_col 뒤로 거래일 max_days 를 넘긴 행."""
    d = to_dates(df[date_col])
    m = np.asarray(open_mask, dtype=bool)
    bad = np.array([bool(o) and x is not None and trading_days_between(x, asof) > max_days for o, x in zip(m, d)])
    rep.add(name, check, date_col, bad, labels=[f"{i}:{x}" for i, x in zip(df.index, d)])
    return bad


def coverage(rep, name, universe, have, min_pct, check="커버리지 부족"):
    """universe 중 have 에 있는 비율(%). min_pct 미만이면 문제 1건으로 남긴다."""
    u = list(dict.fromkeys(universe))
    hit = sum(t in have for t in u)
    pct = hit / len(u) * 100 if u else 0.0
    rep.add(name, f"{check}<{min_pct:g}%", f"{pct:.1f}%", int(pct < min_pct), len(u))
    return pct


def read_csv(root, rel):
    path = os.path.join(root, rel)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, dtype=object, compression="infer")


def parse_args(argv):
    root = argv[1] if len(argv) > 1 and not argv[1].startswith("--") else "."
    asof = date.today()
    if "--asof" in argv:
        asof = date.fromisoformat(argv[argv.index("--asof") + 1])
    return root, asof


# ───────── swing-lab 비공개 저장소 자료·결과 파일 ─────────
import glob

MIN_COVERAGE = 70.0     # backtest.py 가 실적일 커버리지 경고를 내는 문턱과 같다 (시험이 확인)
RECENT_DAYS = 120       # '최근 실적일 있음' = 기준일 앞 이 달력일 안에 지난 실적일이 하나라도 있음 (분기 + 여유)


def check_earnings_cache(rep, e, universe, asof):
    n = "data/earnings.csv"
    missing(rep, n, e, ["ticker"])
    duplicates(rep, n, e, ["ticker", "date"])
    d = unparseable_dates(rep, n, e, "date")
    rep.add(n, "주말 실적일", "date", np.array([x is not None and x.weekday() >= 5 for x in d]), labels=e.index)
    if universe is None:
        return
    have_any = set(e.dropna(subset=["date"]).ticker)
    rep.add(n, "목록 종목이 캐시에 없음", "ticker", (~universe.isin(set(e.ticker))).to_numpy(),
            labels=list(universe))
    coverage(rep, n, universe, have_any, MIN_COVERAGE, check="실적일 커버리지")
    lo = asof - pd.Timedelta(days=RECENT_DAYS).to_pytimedelta()
    recent = {t for t, x in zip(e.ticker, d) if x is not None and lo <= x <= asof}
    coverage(rep, n, universe, recent, MIN_COVERAGE, check=f"최근 {RECENT_DAYS}일 실적일 커버리지")


def check_universe(rep, u):
    n = "data/universe_sp1500.csv"
    missing(rep, n, u, ["ticker"])
    duplicates(rep, n, u, ["ticker"])


def screener_files(root):
    return sorted(glob.glob(os.path.join(root, "results", "screener", "????-??-??.xlsx")))


def check_screener(rep, root, asof):
    n = "results/screener"
    files = screener_files(root)
    days = pd.DataFrame({"date": [os.path.basename(f)[:10] for f in files]})
    if days.empty:
        rep.add(n, "파일 없음", "-", 1, 1)
        return
    future(rep, n, days, "date", asof)
    non_trading(rep, n, days, "date")
    session_gaps(rep, n, days, "date")
    for f in files:
        x = pd.read_excel(f, sheet_name="후보")
        if "결과" in x.columns:      # '조건에 맞는 종목 없음'
            continue
        name = f"{n}/{os.path.basename(f)}"
        duplicates(rep, name, x, [x.columns[0]])
        positive(rep, name, x, ["종가", "ATR14"])
        if "RSI2" in x.columns:
            in_range(rep, name, x, "RSI2", 0, 100)


def check_backtest(rep, root):
    files = sorted(glob.glob(os.path.join(root, "results", "backtest", "*_backtest.xlsx")))
    for f in files[-1:]:
        n = f"results/backtest/{os.path.basename(f)}"
        t = pd.read_excel(f, sheet_name="거래내역")
        missing(rep, n, t, ["티커", "진입일", "청산일", "진입가", "청산가"])
        duplicates(rep, n, t, ["티커", "진입일"])
        non_trading(rep, n, t, "진입일")
        non_trading(rep, n, t, "청산일")
        not_after(rep, n, t, "진입일", "청산일")
        positive(rep, n, t, ["진입가", "청산가"])
        jumps(rep, n, t, ["수익률(%)"])


def check_repo(root, asof):
    rep = Report()
    u = read_csv(root, "data/universe_sp1500.csv")
    if u is not None:
        check_universe(rep, u)
    e = read_csv(root, "data/earnings.csv")
    if e is None:
        rep.add("data/earnings.csv", "파일 없음", "-", 1, 1)
    else:
        check_earnings_cache(rep, e, None if u is None else u.ticker.dropna(), asof)
    check_screener(rep, root, asof)
    check_backtest(rep, root)
    return rep


if __name__ == "__main__":
    root, asof = parse_args(sys.argv)
    print(check_repo(root, asof).markdown())
