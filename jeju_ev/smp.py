"""제주 SMP: 불러오기, EPSIS 최근 자료 갱신, 저가일 라벨과 과거 가격 특징(Lg).

사용: python -m jeju_ev.smp --update [--days 40]
"""
import argparse
import datetime as dt
import http.cookiejar
import re
import urllib.parse
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .calendar import calendar_frame
from .config import LG_END, LG_START, MID_COLS, RAW, SMP_COLS, TZ

EPSIS_PAGE = "https://epsis.kpx.or.kr/epsisnew/selectEkmaSmpShdChart.do?menuId=040202"
EPSIS_AJAX = "https://epsis.kpx.or.kr/epsisnew/selectEkmaSmpShd.ajax"
UA = "Mozilla/5.0"


# ---------- 불러오기 ----------
def load_smp(raw_dir=RAW) -> pd.DataFrame:
    """제주 시간별 SMP(date 인덱스, c1~c24 열)를 불러온다.

    원본: ens_price.py 의 J:
          J = pd.read_csv('raw/smp_jeju.csv', parse_dates=['date']).set_index('date')
          Jr = pd.read_csv('raw/smp_recent.csv', parse_dates=['date']).set_index('date')
          J = pd.concat([J, Jr[Jr.index > J.index.max()]]).sort_index()[hc]
    smp_jeju 와 겹치는 날은 smp_jeju 를 쓴다(최근 자료는 smp_jeju 마지막 날 이후만 붙인다).
    """
    raw_dir = Path(raw_dir)
    j = pd.read_csv(raw_dir / "smp_jeju.csv", parse_dates=["date"]).set_index("date")
    rp = raw_dir / "smp_recent.csv"
    if rp.exists():
        jr = pd.read_csv(rp, parse_dates=["date"]).set_index("date")
        j = pd.concat([j, jr[jr.index > j.index.max()]])
    return j.sort_index()[SMP_COLS]


# ---------- 라벨과 과거 가격 특징 ----------
def daily_label_and_lags(smp: pd.DataFrame, start=LG_START, end=None, with_calendar: bool = True) -> pd.DataFrame:
    """날짜별 저가일 라벨 y 와 과거 가격 특징(smin4, smean14, cnt14)을 만든다.

    원본: ens_price.py 의 Lg:
          idx = pd.date_range('2024-01-01', '2027-12-31'); jr = J.reindex(idx)
          Lg['midmin'] = jr[c11..c16].min(axis=1)
          Lg['y'] = (Lg.midmin <= 0).astype(float).where(Lg.midmin.notna())
          Lg['smin4'] = Lg.midmin.shift(4)
          Lg['smean14'] = Lg.midmin.shift(4).rolling(14).mean()
          Lg['cnt14'] = Lg.y.shift(4).rolling(14).sum()          # min_periods 없음
          + 달력 열 dow, month, doy, holiday, offday
    shift·rolling 은 날짜가 빠짐없이 이어진 인덱스에서 위치 기준으로 계산하므로, 원본과 같은 값을 내려면
    시작일이 원본과 같아야 한다(기본 2024-01-01). 끝은 원본이 2027-12-31 로 고정돼 있어, 그 이후 날짜도
    다룰 수 있도록 max(2027-12-31, SMP 마지막 날 + 10일) 까지 늘린다. 끝을 늘려도 앞쪽 값은 변하지 않는다.
    육지 SMP 특징(lmin4 등)은 운영 분류기에 쓰지 않아 옮기지 않았다.
    """
    if end is None:
        last = smp.index.max() + pd.Timedelta(days=10) if len(smp) else pd.Timestamp(LG_END)
        end = max(pd.Timestamp(LG_END), last)
    idx = pd.date_range(start, end)
    jr = smp.reindex(idx)
    lg = pd.DataFrame(index=idx)
    lg["midmin"] = jr[MID_COLS].min(axis=1)
    lg["y"] = (lg.midmin <= 0).astype(float).where(lg.midmin.notna())
    lg["smin4"] = lg.midmin.shift(4)
    lg["smean14"] = lg.midmin.shift(4).rolling(14).mean()
    lg["cnt14"] = lg.y.shift(4).rolling(14).sum()
    if with_calendar:
        lg = lg.join(calendar_frame(idx)[["dow", "month", "doy", "holiday", "offday"]])
    return lg


# ---------- EPSIS 수집 ----------
def parse_epsis(text: str) -> pd.DataFrame:
    """EPSIS 응답(자바스크립트 텍스트)에서 날짜별 c1~c24 를 뽑는다.

    원본: 수집/smp_recent.py 의 정규식 루프(rows 만들기)를 그대로 옮겼다.
    """
    rows = []
    pat = r'((?:c\d+\s*=\s*textFormmat\("[^"]*",count\);\s*)+)(.*?)gridData\.push\(\{"Date":"(\d{4}/\d{2}/\d{2})"'
    for m in re.finditer(pat, text, re.S):
        v = dict((int(a), b) for a, b in re.findall(r'c(\d+)\s*=\s*textFormmat\("([^"]*)"', m.group(1)))
        rows.append((m.group(3), *[float(v[k]) for k in range(1, 25)]))
    d = pd.DataFrame(rows, columns=["date"] + SMP_COLS)
    d["date"] = pd.to_datetime(d.date)
    return d.sort_values("date").reset_index(drop=True)


def fetch_epsis(begin: dt.date, end: dt.date, timeout: int = 60) -> str:
    """EPSIS 제주 시간별 SMP 를 받아 원문 텍스트로 돌려준다.

    원본: 수집/smp_recent.py — 메뉴 페이지에서 쿠키를 받고 selectEkmaSmpShd.ajax 에
          beginDate, endDate, selKind=jeju 로 POST 한다. 원본은 시작일이 20261101 로 고정돼 있다.
    """
    jar = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    op.addheaders = [("User-Agent", UA)]
    op.open(EPSIS_PAGE, timeout=30).read()
    body = urllib.parse.urlencode(dict(beginDate=begin.strftime("%Y%m%d"), endDate=end.strftime("%Y%m%d"),
                                       selYear="", selMonth="", selKind="jeju", locale="")).encode()
    with op.open(urllib.request.Request(EPSIS_AJAX, data=body, method="POST"), timeout=timeout) as r:
        return r.read().decode("utf8", errors="replace")


def merge_recent(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """날짜 기준 병합. 같은 날은 새로 받은 값을 쓰고, 새 자료에 없는 기존 날짜는 그대로 둔다."""
    if old is None or old.empty:
        out = new.copy()
    else:
        out = pd.concat([old[~old.date.isin(new.date)], new])
    return out.sort_values("date").reset_index(drop=True)[["date"] + SMP_COLS]


def update_recent_smp(days: int = 40, raw_dir=RAW, today=None, fetch=fetch_epsis) -> pd.DataFrame:
    """최근 days 일의 SMP 를 받아 raw/smp_recent.csv 에 날짜 기준으로 병합한다.

    원본 수집/smp_recent.py 는 기간이 고정이고 파일 전체를 덮어쓴다. 이 함수는 기간을 인자로 받고 병합한다.
    today 를 주지 않으면 KST 오늘이다. 끝 날짜는 원본처럼 오늘 + 1일.
    기존 파일의 마지막 날이 days 일보다 오래됐으면 그 다음 날부터 받는다.
    """
    today = today or dt.datetime.now(ZoneInfo(TZ)).date()
    begin, end = today - dt.timedelta(days=days), today + dt.timedelta(days=1)
    path = Path(raw_dir) / "smp_recent.csv"
    old = pd.read_csv(path, parse_dates=["date"]) if path.exists() else None
    if old is not None and len(old):
        # 갱신이 days 일 넘게 끊겼으면 빈 구간부터 받는다(빠진 날이 생기지 않게)
        begin = min(begin, (old.date.max() + pd.Timedelta(days=1)).date())
    new = parse_epsis(fetch(begin, end))
    if new.empty:
        raise RuntimeError("EPSIS 응답에서 SMP 를 찾지 못함")
    out = merge_recent(old, new)
    out.assign(date=out.date.dt.strftime("%Y-%m-%d")).to_csv(path, index=False)
    return out


def _main(argv=None):
    ap = argparse.ArgumentParser(description="제주 SMP 최근 자료 갱신")
    ap.add_argument("--update", action="store_true", help="EPSIS 에서 받아 raw/smp_recent.csv 에 병합")
    ap.add_argument("--days", type=int, default=40)
    a = ap.parse_args(argv)
    if a.update:
        out = update_recent_smp(days=a.days)
        print("smp_recent.csv", len(out), "행, 마지막", out.date.max().date())
    else:
        j = load_smp()
        print("SMP 마지막 날", j.dropna(how="all").index.max().date())


if __name__ == "__main__":
    _main()
