"""1단계 판단 통합: s = α·rank(net_s 예측, 3일 내) + (1−α)·p_low, 그리고 10~16시 최적 3시간 추천.

설계는 docs/설계/stage1.md 에 먼저 고정했다. 기존 결과 파일만 읽는다(재학습 없음).
개발 구간 2025-06-01~2026-05-31 만 본다. 확인 구간은 열지 않는다.
"""
import os
import numpy as np
import pandas as pd

A = os.path.dirname(os.path.abspath(__file__)); O = f'{A}/out_stage1'; os.makedirs(O, exist_ok=True)
DEV0, DEV1 = pd.Timestamp('2025-06-01'), pd.Timestamp('2026-05-31')
ALPHAS = [0, 0.25, 0.5, 0.75, 1]; TIER_HIGH = 0.4; WIN = [12, 13, 14]; MID = list(range(11, 17))
B_L, B_N = 21, 2000

# ---------- 입력 ----------
hc = [f'c{i}' for i in range(1, 25)]
J = pd.read_csv(f'{A}/raw/smp_jeju.csv', parse_dates=['date']).set_index('date'); Jr = pd.read_csv(f'{A}/raw/smp_recent.csv', parse_dates=['date']).set_index('date')
J = pd.concat([J, Jr[Jr.index > J.index.max()]]).sort_index()[hc]; J.columns = range(1, 25)
smp_win = J[WIN].mean(axis=1); smp_mid = J[MID].mean(axis=1); low = (J[MID].min(axis=1) <= 0).astype(float).where(J[MID].notna().all(axis=1))

P = pd.read_csv(f'{A}/out_price/ens_probs_by_lead.csv', index_col=0, parse_dates=True); P.columns = [int(c) for c in P.columns]
H = pd.read_csv(f'{A}/out_grid/hourly_d2.csv', index_col=0, parse_dates=True)
H['date'] = (H.index - pd.Timedelta(hours=1)).normalize(); H['hour'] = np.where(H.index.hour == 0, 24, H.index.hour)
H['p_net_s'] = H.p_dem - H.p_solar
pn = H[H.hour.isin(WIN)].groupby('date').p_net_s.mean()  # 리드 2 net_s 예측 (설계: 세 날 모두 리드 2 사용)

HP = {L: pd.read_csv(f'{A}/out_price/hourly_pred_d{L}.csv', parse_dates=['date']).pivot_table(index='date', columns='hour', values='p') for L in (1, 2, 3)}

# ---------- 묶음 ----------
rows = []
for t in pd.date_range(DEV0 - pd.Timedelta(days=1), DEV1 - pd.Timedelta(days=3)):
    B = [t + pd.Timedelta(days=L) for L in (1, 2, 3)]
    if not all(d in pn.index and pd.notna(pn[d]) and d in P.index and pd.notna(low.get(d)) for d in B): continue
    netp = np.array([pn[d] for d in B]); pl = np.array([P.at[d, L] for d, L in zip(B, (1, 2, 3))])
    r = (3 - pd.Series(netp).rank(method='average').values) / 2
    rows.append(dict(t=t, B=B, r=r, pl=pl))
print('개발 구간 묶음 수', len(rows))

def pick(s): return int(np.argmax(s))  # 동점이면 앞쪽(가까운 날)

# ---------- A. 충전 추천 ----------
rec = {}
for a in ALPHAS:
    out = []
    for R in rows:
        s = a * R['r'] + (1 - a) * R['pl']; i = pick(s); d = R['B'][i]
        high = R['pl'] >= TIER_HIGH
        out.append(dict(t=R['t'], day=d, lead=i + 1, smp=smp_win[d], low=low[d], mismatch=float(high.any() and not high[i])))
    rec[a] = pd.DataFrame(out).set_index('t')
perfect = pd.Series([min(smp_win[d] for d in R['B']) for R in rows], index=[R['t'] for R in rows])
first = pd.Series([smp_win[R['B'][0]] for R in rows], index=perfect.index)

def bci(u, v, L=B_L):
    u, v = np.asarray(u, float), np.asarray(v, float); n = len(u); rng = np.random.default_rng(0); o = []
    for _ in range(B_N):
        st = rng.integers(0, n, n // L + 1); i = np.concatenate([(x + np.arange(L)) % n for x in st])[:n]; o.append(np.nanmean(u[i]) - np.nanmean(v[i]))
    return [round(float(x), 2) for x in np.percentile(o, [2.5, 97.5])]

def dm(e1, e2, lag=7):
    """두 손실 시계열의 평균 차이에 대한 DM 통계량(Newey-West). 반환 (통계량, 양측 p)."""
    from math import erf, sqrt
    d = np.asarray(e1, float) - np.asarray(e2, float); d = d[~np.isnan(d)]; n = len(d); m = d.mean(); x = d - m
    g = [x @ x / n] + [x[k:] @ x[:-k] / n for k in range(1, lag + 1)]
    v = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1)); z = m / np.sqrt(v / n)
    return round(float(z), 2), round(float(2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))), 4)

base = rec[1]; ta = []
for a in ALPHAS:
    R_ = rec[a]
    ta.append(dict(α=a, 묶음=len(R_), 평균SMP=round(R_.smp.mean(), 2), 현행대비차=round(R_.smp.mean() - base.smp.mean(), 2), 차CI=bci(R_.smp, base.smp),
                   DM=dm(R_.smp, base.smp), 저가일포착=round(100 * R_.low.mean(), 1), 엇갈린안내=round(100 * R_.mismatch.mean(), 1),
                   엇갈림차CI=bci(R_.mismatch * 100, base.mismatch * 100), 첫날과다른날=round(100 * (R_.lead != 1).mean(), 1)))
ta.append(dict(α='첫날 고정', 묶음=len(first), 평균SMP=round(first.mean(), 2))); ta.append(dict(α='완벽한 예측', 묶음=len(perfect), 평균SMP=round(perfect.mean(), 2)))
TA = pd.DataFrame(ta); TA.to_csv(f'{O}/recommend_alpha.csv', index=False, encoding='utf-8-sig')
print('\n[A. 충전 추천, 11~14시 실제 SMP]'); print(TA.to_string(index=False))

# ---------- B. 할인일 지정 (리드 2 점수, 일수 고정) ----------
day = {}
for R in rows: day[R['B'][1]] = (R['r'][1], R['pl'][1])
D = pd.DataFrame(day, index=['r', 'pl']).T.sort_index(); D['low'] = low.reindex(D.index); D['smp'] = smp_mid.reindex(D.index)
K = int((D.pl >= TIER_HIGH).sum()); print('\n할인일 수 K (α=0, p_low≥0.4) =', K, '/', len(D), '일, 저가일', int(D.low.sum()))
tb = []; sel = {}
for a in ALPHAS:
    s = a * D.r + (1 - a) * D.pl; z = pd.Series(0.0, index=D.index); z[s.sort_values(ascending=False, kind='mergesort').index[:K]] = 1; sel[a] = z
for a in ALPHAS:
    z = sel[a]; hit = (z * D.low); b0 = sel[0]
    # 날짜별 지표 시계열로 블록 부트스트랩: 정밀도·평균SMP 차이
    tb.append(dict(α=a, 일수=int(z.sum()), 포착률=round(100 * hit.sum() / D.low.sum(), 1), 정밀도=round(100 * hit.sum() / z.sum(), 1),
                   지정일SMP=round(D.smp[z == 1].mean(), 2),
                   적중일수차CI=bci(hit.values, (b0 * D.low).values), SMP차CI=bci(np.where(z == 1, D.smp, np.nan), np.where(b0 == 1, D.smp, np.nan))))
TB = pd.DataFrame(tb); TB.to_csv(f'{O}/discount_alpha.csv', index=False, encoding='utf-8-sig')
print('\n[B. 할인일 지정, 11~16시]'); print(TB.to_string(index=False))

# ---------- C. 시간 단위 추천 (10~16시 중 3시간) ----------
STARTS = [10, 11, 12, 13]  # 창 = start~start+3시, 끝시각 라벨 start+1..start+3
def wmean(tab, d, s): return np.mean([tab.at[d, h] for h in range(s + 1, s + 4)])
tc = []
for a in ALPHAS:
    o = []
    for t, x in rec[a].iterrows():
        d, L = x.day, int(x.lead)
        if d not in HP[L].index or d not in J.index or J.loc[d, list(range(11, 17))].isna().any(): continue
        sp = min(STARTS, key=lambda s: wmean(HP[L], d, s)); sb = min(STARTS, key=lambda s: wmean(J, d, s))
        o.append(dict(t=t, model=wmean(J, d, sp), fixed=wmean(J, d, 11), best=wmean(J, d, sb), start=sp))
    C = pd.DataFrame(o)
    tc.append(dict(α=a, 일수=len(C), 고정11_14=round(C.fixed.mean(), 2), 모델창=round(C.model.mean(), 2), 완벽창=round(C.best.mean(), 2),
                   고정대비차CI=bci(C.model, C.fixed), DM=dm(C.model, C.fixed),
                   달성률=round(100 * (C.fixed.mean() - C.model.mean()) / (C.fixed.mean() - C.best.mean()), 1) if C.fixed.mean() != C.best.mean() else None,
                   창분포={f'{s}~{s + 3}시': int((C.start == s).sum()) for s in STARTS}))
TC = pd.DataFrame(tc); TC.to_csv(f'{O}/hour_window.csv', index=False, encoding='utf-8-sig')
print('\n[C. 추천일 안 3시간 창]'); print(TC.to_string(index=False))
