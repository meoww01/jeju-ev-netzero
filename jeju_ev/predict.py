"""저장 모델로 기준일(issue)의 내일·모레·글피를 예측한다.

기준 구현: analysis/forecast_today.py 의 예측 루프 (model='4개 예보').
"""
import numpy as np
import pandas as pd

from . import config, features, models
from .decide import recommend, tier

DOW = "월화수목금토일"
CHECK_HOURS = (10, 22)   # 예측에 쓰는 시간(낮 10~16시 요약, 12~14시, 18~22시 피크)


def targets_of(issue) -> list:
    """issue + 1, 2, 3일과 리드 1, 2, 3."""
    issue = pd.Timestamp(issue)
    return [(issue + pd.Timedelta(days=L), L) for L in config.LEADS]


def missing_forecasts(W: dict, issue) -> list:
    """각 target·모델에서 리드 L 의 rad 예보가 10~22시에 비어 있는 경우를 찾는다.

    비어 있으면 Open-Meteo 에 아직 그 실행분이 없다는 뜻이다. 그날은 예측하지 않는다(STAGE0 3절 3단계).
    """
    bad = []
    for tgt, L in targets_of(issue):
        idx = pd.date_range(tgt + pd.Timedelta(hours=CHECK_HOURS[0]), tgt + pd.Timedelta(hours=CHECK_HOURS[1]), freq="h")
        for m in config.MODELS:
            w = W[L][m]
            if w.rad.reindex(idx).isna().any():
                bad.append((str(tgt.date()), L, m))
    return bad


def predict_issue(bundle: dict, W: dict, Lg: pd.DataFrame, issue, offday_of=None):
    """예측 표(3행)와 감사용 특징 표 두 개(시간별, 날짜별)를 돌려준다.

    원본: forecast_today.py
      c = F[L][F[L].date == ts]; cm = c[c.hour.isin([12,13,14])]; ev_ = c[c.hour.between(18, 22)]
      dem_mid = mean(md_.predict(cm)), dem_peak = max(md_.predict(ev_)), net_mid = mean(mn_.predict(cm))
      p = platt(mean_m clf(L, m).predict_proba(Dx.loc[[ts], x])[:, 1])
      cloud, ws(÷3.6), temp, rad = cm 평균, recommended = net_mid 최소
    추가: smp_stale = 그 날의 LAG(smin4, smean14, cnt14) 가운데 결측이 있으면 1.
    """
    rows, hourly, daily = [], [], []
    for tgt, L in targets_of(issue):
        F = features.m4_hourly(W, L)
        c = F[F.date == tgt]
        cm = c[c.hour.isin(config.WIN_MID)]
        ev = c[c.hour.between(*config.PEAK_HOURS)]
        dx, cols = features.classifier_frame(W, L, Lg)
        row = dx.loc[[tgt]]
        p_raw = np.mean([bundle["clf"][(L, m)].predict_proba(row[cols[m]])[:, 1] for m in config.MODELS], axis=0)
        p = float(models.apply_platt(bundle["platt"], p_raw)[0])
        stale = int(row[config.LAG].isna().any(axis=1).iloc[0])
        rows.append(dict(
            issue_date=str(pd.Timestamp(issue).date()), target=str(tgt.date()), lead=L, dow=DOW[tgt.weekday()],
            offday=int(c.offday.iloc[0]),
            dem_mid=round(float(bundle["dem"].predict(cm[config.XC4]).mean()), 1),
            dem_peak=round(float(bundle["dem"].predict(ev[config.XC4]).max()), 1),
            net_mid=round(float(bundle["net_s"].predict(cm[config.XC4]).mean()), 1),
            p_low=round(p, 3), tier=tier(p),
            cloud=round(float(cm.cloud.mean())), ws=round(float(cm.ws.mean()) / 3.6, 1),
            temp=round(float(cm.temp.mean()), 1), rad=round(float(cm.rad.mean())),
            smp_stale=stale, p_raw=round(float(p_raw[0]), 4)))
        hourly.append(c[["date", "hour"] + config.XC4].assign(lead=L))
        allc = list(dict.fromkeys(sum((cols[m] for m in config.MODELS), [])))
        daily.append(row[allc].assign(lead=L))
    P = pd.DataFrame(rows)
    P["recommended"] = recommend(P)
    return P, pd.concat(hourly), pd.concat(daily)
