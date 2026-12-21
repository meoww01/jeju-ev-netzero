"""1단계 3: 비용 반영 할인일 임계값 (개발 구간 2025-06~2026-05, 리드 2).

오지정 비용 c_FP, 놓친 저가일 비용 c_FN. 비율 k = c_FN / c_FP.
- 비용 최소 임계값(베이즈 규칙): p_low ≥ 1 / (1 + k). p_low는 리드 2 원값과, 이전 달까지로 맞춘 Platt 보정값 둘 다 본다.
- 일수 제약(현행 K일): 날마다 기대비용을 줄이는 순서가 p_low 순서와 같아서, 일수를 고정하면 k와 관계없이 상위 K일이 된다.
  즉 일수를 현행과 같게 두면 비용 비율은 선택을 바꾸지 못한다. 이 점을 표로 확인한다.
결과: analysis/out_stage1/cost_threshold.csv
"""
import os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

A = os.path.dirname(os.path.abspath(__file__)); O = f'{A}/out_stage1'
DEV0, DEV1 = '2025-06-01', '2026-05-31'; KS = [1, 1.5, 2, 3, 5]; TIER_HIGH = 0.4
hc = [f'c{i}' for i in range(1, 25)]
J = pd.read_csv(f'{A}/raw/smp_jeju.csv', parse_dates=['date']).set_index('date'); Jr = pd.read_csv(f'{A}/raw/smp_recent.csv', parse_dates=['date']).set_index('date')
J = pd.concat([J, Jr[Jr.index > J.index.max()]]).sort_index()[hc]; J.columns = range(1, 25); MID = list(range(11, 17))
low = (J[MID].min(axis=1) <= 0).astype(float); smp_mid = J[MID].mean(axis=1)
P = pd.read_csv(f'{A}/out_price/ens_probs_by_lead.csv', index_col=0, parse_dates=True)['2']
D = pd.DataFrame({'p': P, 'y': low.reindex(P.index), 'smp': smp_mid.reindex(P.index)}).dropna()

lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))).reshape(-1, 1)
pc = pd.Series(np.nan, index=D.index)
for per in pd.period_range(DEV0, DEV1, freq='M'):  # 이전 달까지(2025-06부터)로 Platt 보정. 첫 3달은 보정 없이 원값
    t = D[D.index < per.start_time]; b = D[D.index.to_period('M') == per]
    if len(t) >= 90 and t.y.nunique() == 2: pc[b.index] = LogisticRegression(C=1e6).fit(lo(t.p.values), t.y.values).predict_proba(lo(b.p.values))[:, 1]
    else: pc[b.index] = b.p
D['pc'] = pc; D = D[DEV0:DEV1]
print('개발 구간', len(D), '일, 저가일', int(D.y.sum()), ' 평균 p 원값', round(D.p.mean(), 3), '보정', round(D.pc.mean(), 3), '실제', round(D.y.mean(), 3))
K = int((D.p >= TIER_HIGH).sum())

def ev(sel, k):
    s = sel.astype(bool); tp = int((s & (D.y == 1)).sum()); fp = int((s & (D.y == 0)).sum()); fn = int((~s & (D.y == 1)).sum())
    return dict(일수=int(s.sum()), 포착률=round(100 * tp / D.y.sum(), 1), 정밀도=round(100 * tp / max(s.sum(), 1), 1), 지정일SMP=round(D.smp[s].mean(), 2), FP=fp, FN=fn, 비용_cFP단위=round(fp + k * fn, 1))

rows = []
for k in KS:
    th = 1 / (1 + k)
    rows.append(dict(k=k, 방식=f'현행 (원값 ≥ 0.4)', **ev(D.p >= TIER_HIGH, k)))
    rows.append(dict(k=k, 방식=f'원값 ≥ {th:.3f}', **ev(D.p >= th, k)))
    rows.append(dict(k=k, 방식=f'보정값 ≥ {th:.3f}', **ev(D.pc >= th, k)))
    top = D.p.rank(ascending=False, method='first') <= K
    rows.append(dict(k=k, 방식=f'일수 고정 상위 {K}일', **ev(top, k)))
T = pd.DataFrame(rows); T.to_csv(f'{O}/cost_threshold.csv', index=False, encoding='utf-8-sig'); print(T.to_string(index=False))
