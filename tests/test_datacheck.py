"""자료 품질 검사기(datacheck.py) 시험 — 가짜 표만 쓴다 (실제 자료·수치 없음).

각 검사가 ① 깨끗한 표에서는 0 건 ② 일부러 넣은 문제를 정확한 건수로 찾는지 본다.
"""
import os
import subprocess
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

os.environ.pop("CORE_DIR", None)
os.environ["CORE_SAMPLE"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import datacheck as D  # noqa: E402

ASOF = date(2025, 12, 31)


def rep():
    return D.Report()


# ───────── 공통 검사 ─────────
def test_missing_and_duplicates():
    r = rep()
    df = pd.DataFrame({"k": ["a", "b", "b", "c"], "v": [1, None, 2, " "]})
    D.missing(r, "f", df, ["k", "v", "zz"])
    D.duplicates(r, "f", df, ["k"])
    assert r.count("결측") == 2 and r.count("열 없음") == 1 and r.count("중복 행") == 1


def test_dates_holiday_weekend_future_order_and_bad_format():
    r = rep()
    df = pd.DataFrame({"d": ["2025-12-23", "2025-12-25", "2025-12-27", "2026-01-05", "2025-12-22", "nope", None]})
    D.unparseable_dates(r, "f", df, "d")
    D.non_trading(r, "f", df, "d")       # 12-25 성탄절, 12-27 토요일
    D.future(r, "f", df, "d", ASOF)      # 2026-01-05
    D.order(r, "f", df, "d")             # 12-22 가 앞 행들보다 이름
    assert (r.count("날짜 형식 오류"), r.count("휴장일 날짜"), r.count("미래 날짜"), r.count("날짜 역순")) == (1, 2, 1, 1)


def test_not_after_strict_and_loose():
    df = pd.DataFrame({"a": ["2025-01-06", "2025-01-07", "2025-01-08", None],
                       "b": ["2025-01-07", "2025-01-07", "2025-01-07", "2025-01-07"]})
    r = rep()
    D.not_after(r, "f", df, "a", "b")
    assert r.count() == 1                 # 01-08 > 01-07
    r = rep()
    D.not_after(r, "f", df, "a", "b", strict=True)
    assert r.count() == 2                 # 같은 날도 문제 (룩어헤드)


def test_numbers_positive_range_jumps():
    r = rep()
    df = pd.DataFrame({"p": [1.0, 0.0, -2, None], "s": [-5, 6, 2.5, 0], "ret": [10, -60, 51, 50]})
    D.positive(r, "f", df, ["p"])
    D.non_negative(r, "f", df, ["s"])
    D.in_range(r, "f", df, "s", -5, 5, integer=True)
    D.jumps(r, "f", df, ["ret"], limit=50)
    assert r.count("0·음수 가격") == 2 and r.count("음수") == 1
    assert r.count("범위 이탈[-5,5]") == 2                # 6 은 범위 밖, 2.5 는 정수 아님
    assert r.count("급변(절댓값>50%)") == 2


def test_price_jumps_by_key():
    df = pd.DataFrame({"d": ["2025-01-02", "2025-01-03", "2025-01-02", "2025-01-03"],
                       "t": ["A", "A", "B", "B"], "c": [10, 30, 10, 11]})
    r = rep()
    D.price_jumps(r, "f", df, "d", "t", "c", limit=50)
    assert r.count() == 1 and r.issues[0].samples == ["1"]


def test_session_gaps_and_trading_day_count():
    df = pd.DataFrame({"d": ["2025-12-22", "2025-12-23", "2025-12-26", "2025-12-30"]})
    r = rep()
    miss = D.session_gaps(r, "f", df, "d")
    assert miss == ["2025-12-24", "2025-12-29"]          # 12-25 휴장, 주말은 빠진 것으로 안 셈
    assert D.trading_days_between(date(2025, 12, 24), date(2025, 12, 29)) == 2


def test_stale_open_rows():
    df = pd.DataFrame({"d": ["2025-12-01", "2025-12-29", "2025-12-01"], "st": ["open", "open", "done"]})
    r = rep()
    D.stale_open(r, "f", df, "d", (df.st == "open").to_numpy(), ASOF, 5)
    assert r.count() == 1


def test_coverage_threshold():
    r = rep()
    assert D.coverage(r, "f", ["A", "B", "C", "D"], {"A", "B", "C"}, 70) == pytest.approx(75)
    assert r.count() == 0
    D.coverage(r, "f", ["A", "B", "C", "D"], {"A"}, 70)
    assert r.count() == 1


def test_markdown_lists_only_problems_and_has_no_values_beyond_samples():
    r = rep()
    D.duplicates(r, "f", pd.DataFrame({"k": ["a", "a"]}), ["k"])
    D.missing(r, "g", pd.DataFrame({"k": ["a"]}), ["k"])
    md = r.markdown()
    assert "| f | 중복 행 | k | 1 | 2 | 1 |" in md and "| g |" not in md


def test_datacheck_is_not_wired_into_any_workflow():
    """연결은 승인 대상이라 워크플로·도구에서 부르지 않는다 (수동 실행 전용)."""
    for d in (".github/workflows", "tools"):
        for f in os.listdir(os.path.join(ROOT, d)):
            p = os.path.join(ROOT, d, f)
            if os.path.isfile(p):
                assert "datacheck" not in open(p, encoding="utf-8", errors="ignore").read(), f


def test_cli_on_empty_folder_reports_missing_files(tmp_path):
    env = dict(os.environ, CORE_SAMPLE="1")
    env.pop("CORE_DIR", None)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "datacheck.py"), str(tmp_path), "--asof", "2025-12-31"],
                         env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "파일 없음" in out.stdout


# ───────── swing-lab 자료·결과 파일 검사 (가짜 폴더) ─────────
def write(tmp, rel, df):
    p = tmp / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def screener_file(tmp, day, rows):
    p = tmp / "results" / "screener"
    p.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(p / f"{day}.xlsx", engine="openpyxl") as w:
        (pd.DataFrame(rows).set_index("티커") if rows else pd.DataFrame({"결과": ["없음"]})).to_excel(w, sheet_name="후보")


def fake_repo(tmp):
    write(tmp, "data/universe_sp1500.csv", pd.DataFrame({"ticker": ["A", "B", "C", "D"]}))
    write(tmp, "data/earnings.csv", pd.DataFrame({"ticker": ["A", "A", "B", "C", "D"],
                                                  "date": ["2025-08-05", "2025-11-04", "2025-10-28", "2025-10-30", "2025-11-06"]}))
    for d in ("2025-12-08", "2025-12-09", "2025-12-10"):
        screener_file(tmp, d, [{"티커": "A", "종가": 10.0, "RSI2": 5.0, "ATR14": 0.3}])
    bt = tmp / "results" / "backtest"
    bt.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(bt / "2025-12-01_backtest.xlsx", engine="openpyxl") as w:
        pd.DataFrame([{"티커": "A", "진입일": pd.Timestamp("2025-11-03"), "청산일": pd.Timestamp("2025-11-06"),
                       "진입가": 10.0, "청산가": 10.5, "수익률(%)": 5.0}]).to_excel(w, sheet_name="거래내역", index=False)


def test_clean_fake_repo_has_no_problems(tmp_path):
    fake_repo(tmp_path)
    r = D.check_repo(str(tmp_path), date(2025, 12, 10))
    assert r.issues == [], r.markdown()


def test_fake_repo_problems_are_found(tmp_path):
    fake_repo(tmp_path)
    write(tmp_path, "data/universe_sp1500.csv", pd.DataFrame({"ticker": ["A", "B", "C", "D", "E", "E"]}))
    write(tmp_path, "data/earnings.csv", pd.DataFrame({"ticker": ["A", "A", "B", "C"],
                                                       "date": ["2025-11-04", "2025-11-04", "2025-11-08", "2025-03-01"]}))
    (tmp_path / "results" / "screener" / "2025-12-09.xlsx").unlink()                     # 빠진 회차
    screener_file(tmp_path, "2025-12-06", [{"티커": "B", "종가": 0.0, "RSI2": 120.0, "ATR14": 0.3}])   # 토요일 파일
    r = D.check_repo(str(tmp_path), date(2025, 12, 10))
    got = {(i.file, i.check): i.count for i in r.issues}
    E = "data/earnings.csv"
    assert got[("data/universe_sp1500.csv", "중복 행")] == 1
    assert got[(E, "중복 행")] == 1 and got[(E, "주말 실적일")] == 2       # 11-08 토, 03-01 토
    assert got[(E, "목록 종목이 캐시에 없음")] == 3                        # D, E, E
    assert got[(E, "실적일 커버리지<70%")] == 1                           # 3/5 = 60%
    assert got[(E, f"최근 {D.RECENT_DAYS}일 실적일 커버리지<70%")] == 1     # C 는 오래된 날짜뿐
    assert got[("results/screener", "휴장일 날짜")] == 1
    assert got[("results/screener", "빠진 거래일")] == 1
    assert got[("results/screener/2025-12-06.xlsx", "0·음수 가격")] == 1
    assert got[("results/screener/2025-12-06.xlsx", "범위 이탈[0,100]")] == 1


def test_coverage_threshold_matches_the_backtest_warning():
    src = open(os.path.join(ROOT, "backtest.py"), encoding="utf-8").read()
    assert f"coverage < {D.MIN_COVERAGE:g}" in src
