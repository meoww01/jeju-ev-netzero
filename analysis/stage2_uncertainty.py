"""2단계 불확실성: net_s 90% split conformal 구간, 확실한 날 적중률.

설계는 docs/설계/stage2.md 에 먼저 고정했다. 기존 결과 파일만 읽는다(재학습 없음).
"""
import os
import numpy as np
import pandas as pd

A = os.path.dirname(os.path.abspath(__file__)); O = f'{A}/out_stage2'; os.makedirs(O, exist_ok=True)
DEV0, DEV1 = pd.Timestamp('2025-06-01'), pd.Timestamp('2026-05-31')
WIN = [12, 13, 14]; MID = list(range(11, 17)); B_L, B_N = 21, 2000

# ---------- 입력 ----------
H = pd.read_csv(f'{A}/out_grid/hourly_d2.csv', index_col=0, parse_dates=True)
H['date'] = (H.index - pd.Timedelta(hours=1)).normalize(); H['hour'] = np.where(H.index.hour == 0, 24, H.index.hour)
W = H[H.hour.isin(WIN)].groupby('date')
pred = W.apply(lambda g: (g.p_dem - g.p_solar).mean() if len(g) == 3 else np.nan)
act = W.apply(lambda g: (g.dem - g.solar).mean() if len(g) == 3 and g[['dem', 'solar']].notna().all().all() else np.nan)
err = (act - pred).dropna()
print('오차 기간', err.index.min().date(), '~', err.index.max().date(), len(err), '일')

hc = [f'c{i}' for i in range(1, 25)]
J = pd.read_csv(f'{A}/raw/smp_jeju.csv', parse_dates=['date']).set_index('date'); Jr = pd.read_csv(f'{A}/raw/smp_recent.csv', parse_dates=['date']).set_index('date')
J = pd.concat([J, Jr[Jr.index > J.index.max()]]).sort_index()[hc]; J.columns = range(1, 25)
smp_win = J[WIN].mean(axis=1); low = (J[MID].min(axis=1) <= 0).astype(float).where(J[MID].notna().all(axis=1))
P = pd.read_csv(f'{A}/out_price/ens_probs_by_lead.csv', index_col=0, parse_dates=True); P.columns = [int(c) for c in P.columns]


def bci(x, L=B_L):
    """평균의 21일 블록 부트스트랩 95% CI."""
    x = np.asarray(x, float); n = len(x); rng = np.random.default_rng(0); o = []
    for _ in range(B_N):
        st = rng.integers(0, n, n // L + 1); i = np.concatenate([(s + np.arange(L)) % n for s in st])[:n]; o.append(np.nanmean(x[i]))
    return [round(float(v), 3) for v in np.percentile(o, [2.5, 97.5])]


def dm(e1, e2, lag=7):
    """두 손실 시계열의 평균 차이에 대한 DM 통계량(Newey-West). 반환 (통계량, 양측 p). stage1과 같다."""
    from math import erf, sqrt
    d = np.asarray(e1, float) - np.asarray(e2, float); d = d[~np.isnan(d)]; n = len(d); m = d.mean(); x = d - m
    g = [x @ x / n] + [x[k:] @ x[:-k] / n for k in range(1, lag + 1)]
    v = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1)); z = m / np.sqrt(v / n)
    return round(float(z), 2), round(float(2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))), 4)


def window(d, days):
    """날 d(목표일) 구간에 쓸 오차: 발표일 d−2 기준 d−3 이전, 최근 days일."""
    end = d - pd.Timedelta(days=3); return err[(err.index <= end) & (err.index > end - pd.Timedelta(days=days))]


# ---------- 1. 90% 구간 ----------
METH = {'A_365_비대칭': (365, 300, 'q'), 'B_365_대칭': (365, 300, 'abs'), 'C_90_비대칭': (90, 80, 'q')}
rows = []
for d in pred.dropna().index:
    r = dict(date=d, pred=pred[d], act=act.get(d, np.nan))
    for k, (days, nmin, how) in METH.items():
        e = window(d, days).values
        if len(e) < nmin: r[f'{k}_lo'] = r[f'{k}_hi'] = np.nan; continue
        if how == 'q': lo, hi = np.quantile(e, 0.05), np.quantile(e, 0.95)
        else:
            n = len(e); q = np.sort(np.abs(e))[min(n - 1, int(np.ceil((n + 1) * 0.9)) - 1)]; lo, hi = -q, q
        r[f'{k}_lo'], r[f'{k}_hi'] = pred[d] + lo, pred[d] + hi
    e365 = window(d, 365).values; r['mad365'] = np.median(np.abs(e365)) if len(e365) >= 300 else np.nan
    rows.append(r)
I = pd.DataFrame(rows).set_index('date'); I.to_csv(f'{O}/interval_daily.csv', encoding='utf-8-sig')

per = {'전체(실측 있는 날)': (None, None), '개발 이전 ~2025-05': (None, DEV0 - pd.Timedelta(days=1)), '개발 2025-06~': (DEV0, DEV1)}
tb = []
for k in METH:
    for pn, (a, b) in per.items():
        x = I.dropna(subset=['act', f'{k}_lo'])
        if a is not None: x = x[x.index >= a]
        if b is not None: x = x[x.index <= b]
        cov = ((x.act >= x[f'{k}_lo']) & (x.act <= x[f'{k}_hi'])).astype(float)
        tb.append(dict(방식=k, 기간=pn, 일수=len(x), 시작=x.index.min().date(), 끝=x.index.max().date(), 포함률=round(100 * cov.mean(), 1),
                       포함률CI=[round(100 * v, 1) for v in bci(cov)], 아래로벗어남=round(100 * (x.act < x[f'{k}_lo']).mean(), 1),
                       위로벗어남=round(100 * (x.act > x[f'{k}_hi']).mean(), 1), 평균폭MW=round((x[f'{k}_hi'] - x[f'{k}_lo']).mean(), 1)))
TI = pd.DataFrame(tb); TI.to_csv(f'{O}/interval_coverage.csv', index=False, encoding='utf-8-sig')
print('\n[1. 90% 구간 포함률]'); print(TI.to_string(index=False))

x = I.dropna(subset=['act', 'A_365_비대칭_lo']).copy(); x['cov'] = (x.act >= x['A_365_비대칭_lo']) & (x.act <= x['A_365_비대칭_hi'])
TM = x.groupby(x.index.to_period('M')).agg(일수=('cov', 'size'), 포함률=('cov', lambda c: round(100 * c.mean(), 1)))
TM['평균폭MW'] = (x['A_365_비대칭_hi'] - x['A_365_비대칭_lo']).groupby(x.index.to_period('M')).mean().round(1)
TM.to_csv(f'{O}/interval_monthly_A.csv', encoding='utf-8-sig'); print('\n[방식 A 월별]'); print(TM.T.to_string())

# ---------- 2-1. 충전 추천: 확실한 묶음 ----------
rb = []
for t in pd.date_range(DEV0 - pd.Timedelta(days=1), DEV1 - pd.Timedelta(days=3)):
    B = [t + pd.Timedelta(days=L) for L in (1, 2, 3)]
    if not all(pd.notna(pred.get(d)) and pd.notna(smp_win.get(d)) for d in B): continue
    p = np.array([pred[d] for d in B]); o = np.argsort(p, kind='stable'); i = int(o[0]); g = p[o[1]] - p[o[0]]
    m = I.at[B[0], 'mad365'] if B[0] in I.index else np.nan  # B[0]=t+1의 보정 창 끝 = t−2 (발표일 이전)
    s = np.array([smp_win[d] for d in B]); a = np.array([act.get(d, np.nan) for d in B])
    rb.append(dict(t=t, 추천리드=i + 1, 차이g=g, 기준m=m, 확실=bool(g >= m), 적중SMP=float(s[i] == s.min()),
                   적중net=float(a[i] == np.nanmin(a)) if not np.isnan(a).any() else np.nan, 추천SMP=s[i]))
R = pd.DataFrame(rb).set_index('t'); R.to_csv(f'{O}/certain_recommend.csv', encoding='utf-8-sig')

def cmp(df, hit, flag):
    x = df.dropna(subset=[hit]); h = x[hit].values; c = x[flag].values.astype(bool)
    diff = np.where(c, h - h.mean(), np.nan) / max(c.mean(), 1e-9)  # 확실 적중률 − 전체 적중률의 부트스트랩용
    def boot():
        n = len(h); rng = np.random.default_rng(0); o = []
        for _ in range(B_N):
            st = rng.integers(0, n, n // B_L + 1); j = np.concatenate([(s + np.arange(B_L)) % n for s in st])[:n]
            o.append(h[j][c[j]].mean() - h[j].mean())
        return [round(100 * float(v), 1) for v in np.percentile(o, [2.5, 97.5])]
    return dict(지표=hit, 표본=len(h), 확실수=int(c.sum()), 확실비율=round(100 * c.mean(), 1), 전체적중=round(100 * h.mean(), 1),
                확실적중=round(100 * h[c].mean(), 1), 애매적중=round(100 * h[~c].mean(), 1), 확실_전체_차=round(100 * (h[c].mean() - h.mean()), 1), 차CI=boot())

tc = [dict(판단='충전 추천', **cmp(R, '적중SMP', '확실')), dict(판단='충전 추천', **cmp(R, '적중net', '확실'))]
print('\n확실 묶음 평균 SMP', round(R[R.확실].추천SMP.mean(), 2), '애매', round(R[~R.확실].추천SMP.mean(), 2))

# ---------- 2-2. 할인일: 확실한 날 ----------
D = pd.DataFrame({'p': P[2], 'low': low}).dropna(); D = D[(D.index >= DEV0) & (D.index <= DEV1)]
D['적중'] = ((D.p >= 0.4).astype(float) == D.low).astype(float); D['확실'] = (D.p >= 0.7) | (D.p <= 0.05)
D.to_csv(f'{O}/certain_discount.csv', encoding='utf-8-sig')
tc.append(dict(판단='할인일(p_low 리드2)', **cmp(D, '적중', '확실')))
x = D[D.p >= 0.4]; tc.append(dict(판단='할인일, 지정한 날만 정밀도', 지표='저가일', 표본=len(x), 확실수=int((x.p >= 0.7).sum()),
                                   전체적중=round(100 * x.low.mean(), 1), 확실적중=round(100 * x[x.p >= 0.7].low.mean(), 1), 애매적중=round(100 * x[x.p < 0.7].low.mean(), 1)))
TC = pd.DataFrame(tc); TC.to_csv(f'{O}/certain_hit.csv', index=False, encoding='utf-8-sig')
print('\n[2. 확실한 날 적중률, 개발 구간]'); print(TC.to_string(index=False))

# ---------- 웹용 고정값: 방식 A, 실측 마지막 날 기준 최근 365일 ----------
import json  # noqa: E402
e = err[err.index > err.index.max() - pd.Timedelta(days=365)].values
json.dump(dict(방식='A_365_비대칭', 기준끝=str(err.index.max().date()), 일수=len(e), lo=round(float(np.quantile(e, 0.05)), 1),
               hi=round(float(np.quantile(e, 0.95)), 1), sure_hi=0.7, sure_lo=0.05),
          open(f'{O}/interval_params.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1)
