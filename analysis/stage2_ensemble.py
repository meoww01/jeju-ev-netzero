"""2단계 3: 예보 모델 가중 앙상블 (net_s, 리드 2). 설계: docs/설계/stage2.md '추가' 절.

고정 net_s 모델에 M4 각 모델의 기상값을 넣어 모델별 예측을 내고, 최근 90일 MAE의 역수로 가중한다.
필요한 원자료: analysis/wx/ens/{M4}_2025-03-01 ~ 2025-12-01.json (python -m jeju_ev.weather --download).
"""
import os
import sys
import numpy as np
import pandas as pd

A = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(A); sys.path.insert(0, R)
from jeju_ev import config, features, models, weather  # noqa: E402
from stage2_uncertainty import dm, act, bci  # noqa: E402  (같은 실측 정의·통계 함수)

O = f'{A}/out_stage2'; E0, E1 = pd.Timestamp('2025-06-01'), pd.Timestamp('2025-12-31'); L = 2
B = models.load_bundle(f'{R}/models', strict=False); net = B['net_s']
W = weather.load_all(models=config.M4, leads=[L])


def daily_pred(Wx):
    F = features.m4_hourly(Wx, L); c = F[F.hour.isin(config.WIN_MID)].copy()
    c['p'] = net.predict(c[config.XC4]); g = c.groupby('date').p
    return g.mean().where(g.size() == 3)


base = daily_pred(W)  # 현행: 네 모델 기상값 평균 입력
pm = pd.DataFrame({m: daily_pred({L: {k: W[L][m] for k in config.M4}}) for m in config.M4})
ae = pm.sub(act, axis=0).abs()

rows = []
for d in pd.date_range(E0, E1):
    if d not in pm.index or pd.isna(act.get(d)) or pd.isna(base.get(d)) or pm.loc[d].isna().any(): continue
    h = ae[(ae.index <= d - pd.Timedelta(days=3)) & (ae.index > d - pd.Timedelta(days=93))].dropna()
    if len(h) < 60: continue
    w = 1 / h.mean(); w = w / w.sum()
    rows.append(dict(date=d, act=act[d], 현행=base[d], 단순평균=pm.loc[d].mean(), 가중=float((pm.loc[d] * w).sum()), **{f'w_{m}': w[m] for m in config.M4}))
T = pd.DataFrame(rows).set_index('date'); T.to_csv(f'{O}/ensemble_daily.csv', encoding='utf-8-sig')

out = []
eb = (T.act - T.현행).abs()
for k in ['현행', '단순평균', '가중'] + []:
    e = (T.act - T[k]).abs()
    out.append(dict(방식=k, 일수=len(T), MAE=round(e.mean(), 2), 현행대비=round(e.mean() - eb.mean(), 2),
                    차CI=[round(v, 2) for v in bci((e - eb).values)] if k != '현행' else '', DM=dm(e, eb) if k != '현행' else ''))
for m in config.M4:
    e = (T.act - pm.loc[T.index, m]).abs(); out.append(dict(방식=f'단일 {m}', 일수=len(T), MAE=round(e.mean(), 2), 현행대비=round(e.mean() - eb.mean(), 2)))
TE = pd.DataFrame(out); TE.to_csv(f'{O}/ensemble_compare.csv', index=False, encoding='utf-8-sig')
print('[3. 가중 앙상블, net_s 11~14시, 리드 2]', T.index.min().date(), '~', T.index.max().date()); print(TE.to_string(index=False))
print('평균 가중치', T[[f'w_{m}' for m in config.M4]].mean().round(3).to_dict())
