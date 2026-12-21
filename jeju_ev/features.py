"""모델 입력 표 만들기: 시간별 4개 예보 평균(수요·순부하), 날짜별 예보 요약(분류기)."""
import pandas as pd

from .calendar import calendar_frame
from .config import CAL, DAILY_WX_HOURS, LAG, M4, M4_MIN_DATE, MODELS, START, VV
from .weather import hourly_dates


def daily_wx(w: pd.DataFrame, suffix: str, cols) -> pd.DataFrame:
    """시간별 예보를 날짜별 낮(10~16시 끝시각) 평균으로 줄인다. 열 이름 뒤에 suffix 를 붙인다.

    원본: ens_price.py 의 daily_wx(w, suf, cols):
          d = dates(w); m = d[d.hour.between(10, 16)]; g = m.groupby('date')[cols].mean()
          g.columns = [f'{c}{suf}' for c in cols]
    forecast_today 에서는 suffix=f'_{m}', cols=list(VARS.values()) 로 부른다.
    """
    d = hourly_dates(w)
    m = d[d.hour.between(*DAILY_WX_HOURS)]
    g = m.groupby("date")[list(cols)].mean()
    g.columns = [f"{c}{suffix}" for c in cols]
    return g


def m4_hourly(W: dict, lead: int, power: pd.DataFrame = None, min_date: str = M4_MIN_DATE) -> pd.DataFrame:
    """리드 L 의 4개 예보(M4) 평균 시간별 표: 기상 5개 + date, hour + 달력 (+ 전력 자료).

    원본: forecast_today.py 의 m4(L):
          d = dates(sum(W[L][m][vv] for m in M4) / 4).dropna(subset=['rad'])
          d = d.join(G[['net_s', 'dem', 'dow', 'offday', 'holiday', 'month', 'doy']], how='left')
          return d[d.date >= '2024-05-05']
    - 네 모델 평균은 인덱스 합집합 위에서 sum/4 이므로, 한 모델이라도 빠진 시각은 결측이 되고
      rad 가 결측인 행은 버린다.
    - 원본은 달력 열을 전력 표 G 에서 가져온다. G 의 달력은 date=(ts-1h) 기준 calendar_frame 과 같은 정의다.
      여기서는 calendar_frame 으로 직접 계산해 G 가 없는 미래 날짜에도 쓸 수 있게 했다.
    - power: 시각(끝시각) 인덱스에 dem, net_s 열이 있는 표(원본 G). 학습할 때만 넘긴다.
    """
    d = hourly_dates(sum(W[lead][m][VV] for m in M4) / 4).dropna(subset=["rad"])
    cal = calendar_frame(pd.DatetimeIndex(d.date.unique()))
    cal_cols = ["dow", "offday", "holiday", "month", "doy"]
    c = cal.reindex(d.date)[cal_cols]
    c.index = d.index
    if power is not None:
        d = d.join(power[["net_s", "dem"]], how="left")
    d = pd.concat([d, c], axis=1)
    return d[d.date >= min_date]


def classifier_frame(W: dict, lead: int, Lg: pd.DataFrame, models=MODELS, start: str = START):
    """리드 L 의 저가일 분류 표와 모델별 입력 열 목록을 만든다.

    원본: forecast_today.py 의 예측 루프:
          fr = {m: daily_wx(W[L][m], f'_{m}', list(VARS.values())) for m in MODELS}; Dx = Lg.copy()
          for m in MODELS: Dx = Dx.join(fr[m])
          Dx = Dx[Dx.index >= START]; lists = [list(fr[m].columns) + CAL + LAG for m in MODELS]
    반환: (Dx, {model: 입력 열 목록}) — 열 순서는 원본 lists 와 같다(daily_wx 5개 + CAL + LAG).
    """
    fr = {m: daily_wx(W[lead][m], f"_{m}", VV) for m in models}
    dx = Lg.copy()
    for m in models:
        dx = dx.join(fr[m])
    dx = dx[dx.index >= start]
    cols = {m: list(fr[m].columns) + CAL + LAG for m in models}
    return dx, cols
