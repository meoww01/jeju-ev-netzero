"""2단계 4번: 추정 풍력으로 순부하 복원(net_w = 수요 − 태양광 − 추정 풍력)과 net_s 비교.

robustness2.py [c]와 같은 방식(설비 규모로 정규화한 풍력 가능량을 기상으로 학습, 단절 직전 설비 규모로 되돌림)을 쓰되
입력을 ERA5 대신 2일 전 예보(wx/ch/d2)로 바꿨다. ERA5 API(archive-api.open-meteo.com)는 이 환경에서 막혀 있고,
예보 입력이면 운영(매일 예측)에도 그대로 쓸 수 있다. ERA5판은 robustness2.py가 남긴 out_grid/label_check_era.csv(2024-06~2025-12)로 함께 비교한다.

비교(결과 보기 전 고정)
- 대상 시간: 12~14시 끝시각(11~14시) 평균. 저가일 y = 11~14시 중 SMP 0원 이하가 있는 날(ens_price.Lg.y).
- 지표: (1) 저가일 AUC(-net), (2) 일별 SMP와의 스피어만 상관, (3) 3일 묶음에서 순부하 최소일을 골랐을 때 SMP·저가일 비율,
  (4) 출력제어일(11~14시 풍력 제어>0) AUC, 2024-01~05 표본 외(단절 전 마지막 구간, 실제 풍력과 함께 비교 가능).
- 불확실성: 21일 블록 부트스트랩 2000회, 차이(net_w − net_s)의 95% CI.
"""
import os
A0_ = os.path.dirname(os.path.abspath(__file__))
src = open(f'{A0_}/grid_forecast.py', encoding='utf8').read().split('\nT0, TD = ')[0]
src = src.replace("A_ = os.path.dirname(os.path.abspath(__file__))", "A_ = " + repr(A0_))
exec(src)
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
OUT = f'{A0_}/out_stage2'; os.makedirs(OUT, exist_ok=True)
HRS = [12, 13, 14]; L_BLK = 21; NB = 2000

W2 = load_wx(2); XW = [c for c in WS if c in W2.columns] + ['hour', 'month', 'doy']
Gx = G.join(W2, how='inner'); capW_ = G.wind_pot.rolling('365D').quantile(.995).shift(24); Gx['cap_w'] = capW_.reindex(Gx.index); Gx['wind_n'] = Gx.wind_pot / Gx.cap_w
ok = Gx.date < WIND_END; tw = Gx[ok].dropna(subset=['wind_n'])
print('학습 기간', tw.date.min().date(), '~', tw.date.max().date(), len(tw), '시간')
# 품질: 2023 말까지 학습, 2024-01~05 표본 외
m0 = hgb(tw[tw.date < '2024-01-01'], XW, 'wind_n'); te = Gx[(Gx.date >= '2024-01-01') & (Gx.date < WIND_END)].dropna(subset=['wind_pot', 'cap_w', 'wind', 'solar', 'dem']).copy()
te['wnd_f'] = np.clip(m0.predict(te[XW]), 0, None) * te.cap_w
q = dict(R2_시간=round(r2_score(te.wind_pot, te.wnd_f), 3), R2_기록풍력=round(r2_score(te.wind, te.wnd_f), 3), MAE=round(float((te.wind_pot - te.wnd_f).abs().mean()), 1), 평균_실제=round(float(te.wind_pot.mean()), 1), 평균_추정=round(float(te.wnd_f.mean()), 1))
print('표본 외 품질 2024-01~05', q)
mw = hgb(tw, XW, 'wind_n'); capW0 = capW_[:'2024-05-31'].dropna().iloc[-1]; print('고정 설비 규모(MW)', round(capW0))
Px = Gx[Gx.date >= WIND_END].copy(); Px['wnd_f'] = np.clip(mw.predict(Px[XW]), 0, None) * capW0
Px['net_w'] = Px.dem - Px.solar - Px.wnd_f
Px[['dem', 'solar', 'wnd_f', 'net_s', 'net_w']].round(2).to_csv(f'{OUT}/net_w_hourly.csv', encoding='utf-8-sig')

def day(df, cols): return df[df.hour.isin(HRS)].groupby('date')[cols].mean()
D = day(Px, ['dem', 'solar', 'wnd_f', 'net_s', 'net_w'])
D['y'] = Lg.y.reindex(D.index); D['smp'] = J.reindex(D.index)[[f'c{h}' for h in HRS]].mean(axis=1)
E = pd.read_csv(f'{OG}/label_check_era.csv', index_col=0, parse_dates=True); D['net_e'] = E.net_e.reindex(D.index)
D = D.dropna(subset=['y', 'smp', 'net_s', 'net_w']); D.round(2).to_csv(f'{OUT}/net_w_daily.csv', encoding='utf-8-sig')
print('일수', len(D), D.index.min().date(), '~', D.index.max().date(), '저가일', int(D.y.sum()))

def blocks(n, rng): return np.concatenate([(x + np.arange(L_BLK)) % n for x in rng.integers(0, n, n // L_BLK + 1)])[:n]
def boot(fn, d, B=NB):
    rng = np.random.default_rng(0); o = []
    for _ in range(B):
        s = d.iloc[blocks(len(d), rng)]
        try: o.append(fn(s))
        except ValueError: pass
    return np.round(np.nanpercentile(o, [2.5, 97.5]), 3).tolist()
auc = lambda d, c, y='y': float(roc_auc_score(d[y], -d[c]))
sp = lambda d, c: float(spearmanr(d[c], d.smp).correlation)
rows = []
for nm, a, b in [('2024.06~12', '2024-06-01', '2024-12-31'), ('2025', '2025-01-01', '2025-12-31'), ('전체 2024.06~2025.12', '2024-06-01', '2025-12-31')]:
    d = D[a:b]; r = dict(구간=nm, 일수=len(d), 저가일=int(d.y.sum()))
    r.update(AUC_net_s=round(auc(d, 'net_s'), 3), AUC_net_w=round(auc(d, 'net_w'), 3), AUC차_CI=boot(lambda s: auc(s, 'net_w') - auc(s, 'net_s'), d))
    r.update(rho_net_s=round(sp(d, 'net_s'), 3), rho_net_w=round(sp(d, 'net_w'), 3), rho차_CI=boot(lambda s: sp(s, 'net_w') - sp(s, 'net_s'), d))
    de = d.dropna(subset=['net_e'])
    if len(de) > 50: r.update(ERA5_일수=len(de), AUC_net_e=round(auc(de, 'net_e'), 3), AUC_e차_CI=boot(lambda s: auc(s, 'net_e') - auc(s, 'net_s'), de), rho_net_e=round(sp(de, 'net_e'), 3), corr_wnd_f_e=round(float(d.wnd_f.corr(E.wnd_e.reindex(d.index))), 3))
    rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/wind_label_compare.csv', index=False, encoding='utf-8-sig')

# 3일 묶음: 순부하 최소일 선택 → 그날 SMP, 저가일 여부
pk = []
ds = list(D.index)
for i in range(len(ds) - 2):
    Bk = ds[i:i + 3]
    if (Bk[2] - Bk[0]).days != 2: continue
    sel = {k: min(Bk, key=lambda x: D.loc[x, k]) for k in ['net_s', 'net_w']}; sel['첫날'] = Bk[0]; sel['완벽'] = min(Bk, key=lambda x: D.loc[x, 'smp'])
    pk.append(dict(start=Bk[0], **{f'smp_{k}': D.loc[v, 'smp'] for k, v in sel.items()}, **{f'low_{k}': D.loc[v, 'y'] for k, v in sel.items()}, 같은날=sel['net_s'] == sel['net_w']))
Pk = pd.DataFrame(pk).set_index('start'); Pk.to_csv(f'{OUT}/wind_pick_3day.csv', encoding='utf-8-sig')
pr = []
for nm, a, b in [('2024.06~12', '2024-06-01', '2024-12-31'), ('2025', '2025-01-01', '2025-12-31'), ('전체 2024.06~2025.12', '2024-06-01', '2025-12-31')]:
    p = Pk[a:b]; dd = (p.smp_net_s - p.smp_net_w); dl = 100 * (p.low_net_w - p.low_net_s)
    pr.append(dict(구간=nm, 묶음=len(p), 같은날비율=round(100 * p.같은날.mean(), 1), SMP_첫날=round(p.smp_첫날.mean(), 1), SMP_net_s=round(p.smp_net_s.mean(), 1), SMP_net_w=round(p.smp_net_w.mean(), 1), SMP_완벽=round(p.smp_완벽.mean(), 1),
                   SMP절감_w대비s=round(dd.mean(), 2),
                   저가일_net_s=round(100 * p.low_net_s.mean(), 1), 저가일_net_w=round(100 * p.low_net_w.mean(), 1)))
    pr[-1]['SMP절감_CI'] = boot(lambda s: s.v.mean(), pd.DataFrame({'v': dd.values})); pr[-1]['저가일차_CI'] = boot(lambda s: s.v.mean(), pd.DataFrame({'v': dl.values}))
    print(pr[-1], flush=True)
pd.DataFrame(pr).to_csv(f'{OUT}/wind_pick_compare.csv', index=False, encoding='utf-8-sig')

# 출력제어일 포착: 2024-01~05 표본 외(실제 풍력이 있는 마지막 구간)
te['net_w'] = te.dem - te.solar - te.wnd_f; te['net'] = te.dem - te.solar - te.wind
C = day(te, ['net_s', 'net_w', 'net', 'curt_wind']); C['cday'] = (C.curt_wind > 0).astype(int)
c = dict(일수=len(C), 제어일=int(C.cday.sum()), AUC_net_s=round(auc(C, 'net_s', 'cday'), 3), AUC_net_w=round(auc(C, 'net_w', 'cday'), 3), AUC_실제net=round(auc(C, 'net', 'cday'), 3),
         AUC차_CI=boot(lambda s: auc(s, 'net_w', 'cday') - auc(s, 'net_s', 'cday'), C, B=1000))
print('출력제어일 2024-01~05', c)
pd.DataFrame([dict(q, **c)]).to_csv(f'{OUT}/wind_curtail_check.csv', index=False, encoding='utf-8-sig')
print('done')
