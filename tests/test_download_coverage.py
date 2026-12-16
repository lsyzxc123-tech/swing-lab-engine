"""가격 수집 범위 시험 — 지금 동작을 고정한다 (가짜 다운로드만, 네트워크·실제 수치 없음).

알려진 결함: 묶음 하나가 끝내 실패하거나 일부 종목 자료가 비어 오면, 그 종목들이 빠진 채 결과가 돌아오고
'받은 종목 수'를 어디에도 남기지 않는다. 묶음 실패는 경고 한 줄이 찍히지만 몇 종목이 빠졌는지는 없고,
성공한 묶음 안에서 빈 종목이 빠지는 경우에는 아무 말도 없다.

아래 'current' 시험은 그 동작을 그대로 고정한 것이다. 받은 종목 수 경고를 넣는 변경(매일 결과물이 바뀜 =
승인 대상)이 들어오면 이 시험들을 '고친 뒤 동작'으로 바꿔 쓴다.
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
import common  # noqa: E402


def fake_yf(fail=(), empty=()):
    """fail: 이 종목으로 시작하는 묶음은 매번 예외. empty: 이 종목 열은 전부 빈 값."""
    calls = []

    def download(batch, start, **kw):
        calls.append(list(batch))
        if batch[0] in fail:
            raise OSError("rate limit")
        idx = pd.date_range("2025-01-01", periods=3, tz="America/New_York")
        df = pd.DataFrame(1.0, index=idx, columns=pd.MultiIndex.from_product([common.FIELDS, batch]))
        for t in empty:
            if t in batch:
                df.loc[:, (slice(None), t)] = np.nan
        return df
    download.calls = calls
    return download


@pytest.fixture
def quiet(monkeypatch):
    monkeypatch.setattr(common.time, "sleep", lambda s: None)


def test_current_failed_batch_is_retried_then_dropped_and_result_still_returned(monkeypatch, quiet, capsys):
    """현재 동작(결함): 실패 묶음은 재시도 후 빠지고, 남은 종목으로 결과가 그대로 돌아온다."""
    dl = fake_yf(fail={"C"})
    monkeypatch.setattr(common.yf, "download", dl)
    p = common.download_prices(["A", "B", "C", "D", "E", "F"], "2025-01-01", chunk=2, retries=3)
    assert list(p["Close"].columns) == ["A", "B", "E", "F"]
    assert sum(1 for b in dl.calls if b[0] == "C") == 3          # 재시도 횟수만큼 시도
    out = capsys.readouterr().out
    assert "묶음 다운로드 실패" in out                             # 묶음 실패 경고는 있으나
    assert "4/6" not in out and "2개" not in out                   # 받은 수·빠진 수는 안 남긴다


def test_current_empty_ticker_in_good_batch_is_dropped_without_any_message(monkeypatch, quiet, capsys):
    """현재 동작(결함): 성공한 묶음 안의 빈 종목은 경고 없이 빠진다."""
    monkeypatch.setattr(common.yf, "download", fake_yf(empty={"B"}))
    p = common.download_prices(["A", "B", "C"], "2025-01-01", chunk=10)
    assert list(p["Close"].columns) == ["A", "C"]
    assert "경고" not in capsys.readouterr().out


def test_current_result_carries_no_coverage_information(monkeypatch, quiet):
    """현재 동작(결함): 반환값은 가격 표 5개뿐 — 호출한 쪽(스크리너·백테스트)이 빠진 종목을 알 방법이 없다."""
    monkeypatch.setattr(common.yf, "download", fake_yf(fail={"C"}))
    p = common.download_prices(["A", "B", "C", "D"], "2025-01-01", chunk=2)
    assert set(p) == set(common.FIELDS)
    assert not hasattr(common, "LAST_DOWNLOAD")


def test_current_majority_lost_still_returns_without_error(monkeypatch, quiet):
    """현재 동작(결함): 대부분을 잃어도 하나라도 받았으면 오류 없이 진행한다 (전부 실패일 때만 멈춤)."""
    monkeypatch.setattr(common.yf, "download", fake_yf(fail={"B", "D", "F"}))
    p = common.download_prices(["A", "B", "C", "D", "E", "F", "G"], "2025-01-01", chunk=1)
    assert list(p["Close"].columns) == ["A", "C", "E", "G"]


def test_full_success_keeps_order_and_drops_duplicates(monkeypatch, quiet):
    monkeypatch.setattr(common.yf, "download", fake_yf())
    p = common.download_prices(["B", "A", "B", "C"], "2025-01-01", chunk=2)
    cols = list(p["Close"].columns)
    assert sorted(cols) == ["A", "B", "C"] and len(cols) == 3       # 중복은 한 번만
    assert p["Close"].index.tz is None
