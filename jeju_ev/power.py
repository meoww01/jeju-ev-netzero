"""제주 전력 자료 G: 시간별 수요·태양광·풍력·출력제어와 순부하.

시각은 "그 시간이 끝나는 시각"이다(전력거래소 h시 → 날짜 + h시간).
수요(dem)와 순부하(net_s = dem − solar)는 수요·순부하 모델의 학습 목표다.
"""
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar import calendar_frame
from .config import RAW, ROOT

WIND_END = pd.Timestamp("2024-06-01")   # 원본: grid_forecast.WIND_END (입찰 발전기 집계 제외로 풍력 단절)
G_START = "2020-01-01 01:00"            # 원본: grid_forecast.tsx 시작
G_END = "2026-11-01 00:00"              # 원본: grid_forecast.tsx 끝 (forecast_today 는 마지막 target 다음 날 00:00 으로 바꿔 끼움)


def find_csv(*keys, root=ROOT) -> Path:
    """파일 이름(경로)에 keys 가 모두 들어간 CSV 를 하나 찾는다.

    원본: grid_forecast.py 의 find(*k) — 저장소 전체 CSV 중 NFC 정규화한 경로에 키가 모두 있는 파일 1개.
    """
    hits = []
    for p in Path(root).rglob("*.csv"):
        if all(k in unicodedata.normalize("NFC", str(p)) for k in keys):
            hits.append(p)
    assert len(hits) == 1, (keys, hits)
    return hits[0]


def _kpx(path, name) -> pd.Series:
    """원본: grid_forecast.py 의 kpx(f, name) — 날짜 × '1시'~'24시' 표를 끝시각 시계열로."""
    d = pd.read_csv(path, encoding="cp949")
    d = d.melt(id_vars=d.columns[0], var_name="h", value_name=name)
    d["h"] = d.h.str.replace("시", "").astype(int)
    d["ts"] = pd.to_datetime(d[d.columns[0]]) + pd.to_timedelta(d.h, unit="h")
    return d.set_index("ts")[name]


def _curtail(d, numeric: bool) -> pd.Series:
    """원본: grid_forecast.py 의 cl(d, num) — 출력제어 표를 시각별 값(최댓값)으로."""
    hr = [f"{i}시" for i in range(1, 25)]
    x = d[["일자"] + hr].melt(id_vars="일자", var_name="h", value_name="v")
    x["h"] = x.h.str.replace("시", "").astype(int)
    x["ts"] = pd.to_datetime(x["일자"]) + pd.to_timedelta(x.h, unit="h")
    x["v"] = pd.to_numeric(x.v, errors="coerce").fillna(0) if numeric else (x.v == "출력제어").astype(float)
    return x.groupby("ts").v.max()


def load_power(end: str = G_END, start: str = G_START, raw_dir=RAW, root=ROOT) -> pd.DataFrame:
    """시간별 전력 표 G 를 만든다.

    원본: grid_forecast.py 의 '# ---------- 전력 데이터' 부분부터 OFF 정의까지:
      - solar, wind: data/발전량 한시간단위실적(~2023) 뒤에 raw/gen_jeju_2425.csv 를 이어 붙임
      - wind 는 2024-06-01 부터 NaN (집계 단절)
      - curt_solar(출력제어 여부), curt_wind(제어량), wind_pot = wind + curt_wind
      - dem: raw/demand_all.csv (MWh)
      - net = dem − solar − wind, net_s = dem − solar
      - date = (ts − 1h).normalize(), hour = 1..24, 달력 month, doy, dow, holiday, offday
    end: 마지막 시각. 원본 기본은 '2026-11-01 00:00'.
    """
    sol = _kpx(find_csv("한시간단위", "태양광", root=root), "solar")
    wnd = _kpx(find_csv("한시간단위", "풍력", root=root), "wind")
    j = pd.read_csv(Path(raw_dir) / "gen_jeju_2425.csv", parse_dates=["date"])
    j["ts"] = j.date + pd.to_timedelta(j.h, unit="h")
    s2 = j[j.fuel == "태양광"].groupby("ts").mwh.sum()
    w2 = j[j.fuel == "풍력"].groupby("ts").mwh.sum()
    cs = pd.read_csv(find_csv("출력제어횟수", "태양광", root=root), encoding="utf-8-sig")
    cw = pd.read_csv(find_csv("출력제어횟수", "풍력", root=root), encoding="cp949")
    cw.columns = cs.columns

    g = pd.DataFrame(index=pd.date_range(start, end, freq="h"))
    g["solar"] = pd.concat([sol, s2[s2.index > sol.index.max()]])
    g["wind"] = pd.concat([wnd, w2[w2.index > wnd.index.max()]])
    g.loc[g.index >= WIND_END, "wind"] = np.nan
    g["curt_solar"] = _curtail(cs, False)
    g["curt_wind"] = _curtail(cw, True)
    g[["curt_solar", "curt_wind"]] = g[["curt_solar", "curt_wind"]].fillna(0)
    g["wind_pot"] = g.wind + g.curt_wind
    dm = pd.read_csv(Path(raw_dir) / "demand_all.csv", parse_dates=["date"])
    dm = dm.melt(id_vars="date", var_name="h", value_name="dem")
    dm["ts"] = dm.date + pd.to_timedelta(dm.h.str[1:].astype(int), unit="h")
    g["dem"] = dm.set_index("ts").dem
    g["net"] = g.dem - g.solar - g.wind
    g["net_s"] = g.dem - g.solar
    g["date"] = (g.index - pd.Timedelta(hours=1)).normalize()
    g["hour"] = g.index.hour.where(g.index.hour != 0, 24)
    cal = calendar_frame(pd.DatetimeIndex(g.date.unique())).reindex(g.date)
    for c in ["month", "doy", "dow", "holiday", "offday"]:
        g[c] = cal[c].values
    return g
