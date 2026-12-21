"""3단계: 효과 추정 현실화. 설계는 docs/설계/stage3.md (결과를 보기 전에 고정).

참여율별 충전 부하를 추천일 낮 순부하에 더해 다시 시뮬레이션하고,
출력제어 회피분 기준 CO2와 SMP 구매비용 절감을 보수·낙관 범위로 낸다.
재학습·재다운로드 없이 out_grid/hourly_d2.csv, raw/smp_jeju.csv, 풍력 출력제어량만 쓴다.
실행: python analysis/stage3_impact.py  (약 1분)
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

A = os.path.dirname(os.path.abspath(__file__))
PRJ = os.path.dirname(A)
OUT = f'{A}/out_stage3'
os.makedirs(OUT, exist_ok=True)

# ---- 가정 (grid_forecast.py §6과 같음) ----
EV, KWH, HOURS = 49335, 43.0 / 5, 3
COMPLY = {'보수': 0.3, '기준': 0.5, '낙관': 0.7}
PARTS = [0.01, 0.05, 0.10, 0.20, 0.50]
GRID = np.round(np.arange(0.005, 1.0001, 0.005), 3)
EF_MARG = {'보수': 0.36, '낙관': 0.45}      # 저녁 한계 발전 배출계수(tCO2/MWh), 가정
EF_AVG = 0.4173                           # 국가 평균 배출계수 (기존 impact.py 비교용)
UNABS_SPREAD = {'보수': 0.0, '낙관': 0.5}   # 흡수 못 한 이동분에 인정하는 SMP 차이 비율
DISCOUNT = [50, 100]                      # 할인 단가 (원/kWh)
KEEP = 0.8                                # 효과 유지 = a(p) >= 0.8 * a(0.5%)
B, BL = 2000, 21                          # 부트스트랩 횟수, 블록 길이(일)
WIN = [12, 13, 14]                        # 11~14시 (시간 끝 시각)


def delta_mw(p, c):
    """참여율 p, 이행률 c일 때 11~14시에 더해지는 평균 부하(MW)."""
    return EV * p * KWH * c / 1000 / HOURS


# ---- 자료 ----
h = pd.read_csv(f'{A}/out_grid/hourly_d2.csv', index_col=0, parse_dates=True)
h['date'] = (h.index - pd.Timedelta(hours=1)).normalize()
h['hour'] = np.where(h.index.hour == 0, 24, h.index.hour)
hw = h[h.hour.isin(WIN)]
day = pd.DataFrame({
    'net_s': (hw.dem - hw.solar).groupby(hw.date).mean(),
    'pred': (hw.p_dem - hw.p_solar).groupby(hw.date).mean(),
})
cnt = hw.groupby('date').size()
day = day[cnt.reindex(day.index) == 3]

s = pd.read_csv(f'{A}/raw/smp_jeju.csv', parse_dates=['date']).set_index('date')
day['smp_day'] = s[[f'c{i}' for i in WIN]].mean(axis=1)
day['smp_eve'] = s[[f'c{i}' for i in range(19, 23)]].mean(axis=1)
day['y'] = (s[[f'c{i}' for i in range(11, 17)]].min(axis=1) <= 0).astype(float).where(s.c11.notna())

cw = pd.read_csv(f'{PRJ}/data/출력제어량/제주 풍력 출력제어횟수 및 제어량.csv', encoding='cp949')
cw = cw.rename(columns={cw.columns[0]: 'date'})
cw['date'] = pd.to_datetime(cw.date)
curt = cw.set_index('date')[[f'{i}시' for i in WIN]].apply(pd.to_numeric, errors='coerce').fillna(0).sum(axis=1).groupby(level=0).sum()
CURT_END = cw.date.max()


def pick(a, b):
    """겹치지 않는 3일 묶음마다 예측 net_s가 가장 낮은 날. 묶음 안 다른 날 실측 최솟값도 같이 돌려준다."""
    d = day[a:b].dropna(subset=['net_s', 'pred'])
    days = list(d.index)
    rows, i = [], 0
    while i + 2 < len(days):
        bb = days[i:i + 3]
        if (bb[2] - bb[0]).days != 2:
            i += 1
            continue
        r = min(bb, key=lambda x: d.pred[x])
        others = [x for x in bb if x != r]
        rows.append(dict(date=r, net_s=d.net_s[r], other_min=d.net_s[others].min(), first=d.net_s[bb[0]],
                         smp_day=d.smp_day[r], smp_eve=d.smp_eve[r]))
        i += 3
    return pd.DataFrame(rows).set_index('date')


def theta(d):
    """저가일 확률 0.5가 되는 net_s (MW). 로지스틱 회귀."""
    d = d.dropna(subset=['net_s', 'y'])
    x = d.net_s.values.reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit((x - 600) / 100, d.y.values)
    return 600 - 100 * m.intercept_[0] / m.coef_[0, 0]


def absorb(H, dmw):
    """흡수율 a = Σmin(Δ,H) / (Δ·n)."""
    return np.minimum(dmw, H).sum() / (dmw * len(H))


def x_keep(H):
    """효과 유지 참여율 X (기준·보수·낙관 이행률별)."""
    o = {}
    for k, c in COMPLY.items():
        a0 = absorb(H, delta_mw(GRID[0], c))
        ok = [p for p in GRID if absorb(H, delta_mw(p, c)) >= KEEP * a0] if a0 > 0 else []
        # a(p)는 p에 대해 감소하므로 처음으로 기준을 깨기 직전 값
        bad = [p for p in GRID if absorb(H, delta_mw(p, c)) < KEEP * a0]
        o[k] = (bad[0] - 0.005) if bad else 1.0
        if not ok:
            o[k] = 0.0
    return o


def blocks(n, rng):
    st = rng.integers(0, n, n // BL + 1)
    return np.concatenate([(x + np.arange(BL)) % n for x in st])[:n]


# ---- 1. 주 구간: 2024-03 ~ 2025-12 ----
A0, B0 = '2024-03-01', '2025-12-31'
R = pick(A0, B0)
base = day[A0:B0].dropna(subset=['net_s', 'y'])
TH = theta(base)
R['H'] = (TH - R.net_s).clip(lower=0)
years = (pd.Timestamp(B0) - pd.Timestamp(A0)).days / 365.25
n_rec = len(R)
print(f'[주 구간] {A0}~{B0}, 추천일 {n_rec}일 ({n_rec / years:.0f}일/년), θ={TH:.1f} MW, 여유 있는 추천일 {int((R.H > 0).sum())}일')

rng = np.random.default_rng(0)
boot_x, boot_a, boot_th = [], [], []
nb = len(base)
for _ in range(B):
    th_b = theta(base.iloc[blocks(nb, rng)])
    Rb = R.iloc[blocks(n_rec, rng)]
    Hb = (th_b - Rb.net_s).clip(lower=0).values
    boot_th.append(th_b)
    boot_x.append(x_keep(Hb))
    boot_a.append({(k, p): absorb(Hb, delta_mw(p, c)) for k, c in COMPLY.items() for p in PARTS})

X0 = x_keep(R.H.values)
xrow = []
for k in COMPLY:
    v = np.array([b[k] for b in boot_x])
    xrow.append({'이행률': f'{k} ({COMPLY[k]})', 'X 효과유지 참여율(%)': round(100 * X0[k], 1),
                 '95% 구간': [round(100 * np.percentile(v, 2.5), 1), round(100 * np.percentile(v, 97.5), 1)],
                 'X에서 추가부하(MW)': round(delta_mw(X0[k], COMPLY[k]), 1)})
xt = pd.DataFrame(xrow)
print('\n[효과 유지 참여율 X: 흡수율이 소규모 참여의 80% 이상]')
print(xt.to_string(index=False))
print(' θ 95% 구간', np.round(np.percentile(boot_th, [2.5, 97.5]), 1).tolist())

rows = []
for p in PARTS:
    for k, c in COMPLY.items():
        dmw = delta_mw(p, c)
        absorbed = np.minimum(dmw, R.H.values)                 # MW, 추천일별
        shift_mwh = dmw * HOURS * n_rec / years                 # 년간 이동량
        abs_mwh = absorbed.sum() * HOURS / years
        unabs = dmw - absorbed
        spread = (R.smp_eve - R.smp_day).fillna(0).values              # 원/kWh
        won_abs = (absorbed * spread).sum() * HOURS * 1000 / years / 1e6
        ab = np.array([b[(k, p)] for b in boot_a])
        rec = {'참여율(%)': int(round(100 * p)), '이행률': k, '추가부하(MW)': round(dmw, 1),
               '이동량(MWh/년)': round(shift_mwh), '흡수량(MWh/년)': round(abs_mwh),
               '흡수율(%)': round(100 * absorb(R.H.values, dmw), 1),
               '흡수율 95%': [round(100 * np.percentile(ab, 2.5), 1), round(100 * np.percentile(ab, 97.5), 1)],
               '순위 뒤집힘(%)': round(100 * float(((R.net_s + dmw) > R.other_min).mean()), 1),
               '추천일 net_s+Δ (MW)': round(float((R.net_s + dmw).mean()), 1)}
        for e, ef in EF_MARG.items():
            rec[f'CO2 한계_{e}(t/년)'] = round(abs_mwh * ef)
        rec['CO2 평균계수 기존식(t/년)'] = round(shift_mwh * EF_AVG)
        for e, f in UNABS_SPREAD.items():
            won = won_abs + f * (unabs * spread).sum() * HOURS * 1000 / years / 1e6
            rec[f'SMP절감_{e}(백만원/년)'] = round(won, 1)
        rec['SMP차 평균(원/kWh)'] = round(float(spread.mean()), 1)
        rows.append(rec)
T = pd.DataFrame(rows)
print('\n[참여율별 결과]')
print(T.to_string(index=False))

# ---- 보수·낙관 요약: 연간 CO2·절감액은 이행률 0.3 + 보수 계수 vs 이행률 0.7 + 낙관 계수 ----
summ = []
for p in PARTS:
    lo = T[(T['참여율(%)'] == int(round(100 * p))) & (T.이행률 == '보수')].iloc[0]
    hi = T[(T['참여율(%)'] == int(round(100 * p))) & (T.이행률 == '낙관')].iloc[0]
    shift_lo, shift_hi = lo['이동량(MWh/년)'], hi['이동량(MWh/년)']
    r = {'참여율(%)': int(round(100 * p)), '흡수량(MWh/년)': f"{lo['흡수량(MWh/년)']}~{hi['흡수량(MWh/년)']}",
         'CO2(t/년)': f"{lo['CO2 한계_보수(t/년)']}~{hi['CO2 한계_낙관(t/년)']}",
         'SMP 절감(백만원/년)': f"{lo['SMP절감_보수(백만원/년)']}~{hi['SMP절감_낙관(백만원/년)']}",
         '기존식 CO2(t/년)': f"{lo['CO2 평균계수 기존식(t/년)']}~{hi['CO2 평균계수 기존식(t/년)']}"}
    for dc in DISCOUNT:
        r[f'절감/할인비({dc}원)'] = f"{lo['SMP절감_보수(백만원/년)'] / (shift_lo * dc / 1e3):.2f}~{hi['SMP절감_낙관(백만원/년)'] / (shift_hi * dc / 1e3):.2f}"
    summ.append(r)
S = pd.DataFrame(summ)
print('\n[보수~낙관 요약]')
print(S.to_string(index=False))

# ---- 교차 확인: 풍력 출력제어량이 있는 2023-07 ~ 2024-05 ----
A1, B1 = '2023-07-01', str(CURT_END.date())
R1 = pick(A1, B1)
R1['curt'] = curt.reindex(R1.index).fillna(0)                  # MWh, 11~14시
R1['H'] = R1.curt / HOURS
yrs1 = (pd.Timestamp(B1) - pd.Timestamp(A1)).days / 365.25
th1 = theta(day[A1:B1].dropna(subset=['net_s', 'y'])) if day[A1:B1].y.sum() >= 5 else np.nan
R1['H_theta'] = (th1 - R1.net_s).clip(lower=0) if np.isfinite(th1) else np.nan
cross = []
for p in PARTS:
    dmw = delta_mw(p, COMPLY['기준'])
    cross.append({'참여율(%)': int(round(100 * p)), '추가부하(MW)': round(dmw, 1),
                  '흡수율_실제제어량(%)': round(100 * absorb(R1.H.values, dmw), 1),
                  '흡수율_θ방식(%)': round(100 * absorb(R1.H_theta.values, dmw), 1) if np.isfinite(th1) else None,
                  '흡수량_실제제어량(MWh/년)': round(np.minimum(dmw, R1.H.values).sum() * HOURS / yrs1)})
C = pd.DataFrame(cross)
X1 = x_keep(R1.H.values)
print(f'\n[교차 확인] {A1}~{B1}, 추천일 {len(R1)}, 제어 있는 추천일 {int((R1.curt > 0).sum())}, θ={th1:.1f}')
print(C.to_string(index=False))

# 실제 제어량 기준 X의 부트스트랩 구간과 연간 CO2·SMP (설계의 교차 확인을 같은 방식으로 확장)
rng = np.random.default_rng(1)
bx1 = [x_keep(R1.H.values[blocks(len(R1), rng)]) for _ in range(B)]
x1rows = []
for k in COMPLY:
    v = np.array([b[k] for b in bx1])
    x1rows.append({'이행률': f'{k} ({COMPLY[k]})', 'X 효과유지 참여율(%)': round(100 * X1[k], 1),
                   '95% 구간': [round(100 * np.percentile(v, 2.5), 1), round(100 * np.percentile(v, 97.5), 1)],
                   'X에서 추가부하(MW)': round(delta_mw(X1[k], COMPLY[k]), 1)})
x1t = pd.DataFrame(x1rows)
print('\n[실제 풍력 제어량 기준 효과 유지 참여율 X]')
print(x1t.to_string(index=False))
sp1 = (R1.smp_eve - R1.smp_day).fillna(0).values   # SMP 빠진 1일(2024-03)은 차이 0
c1rows = []
for p in PARTS:
    r = {'참여율(%)': int(round(100 * p))}
    for k, c, e in [('보수', COMPLY['보수'], '보수'), ('낙관', COMPLY['낙관'], '낙관')]:
        dmw = delta_mw(p, c); ab = np.minimum(dmw, R1.H.values)
        mwh = ab.sum() * HOURS / yrs1; shift = dmw * HOURS * len(R1) / yrs1
        won = ((ab * sp1).sum() + UNABS_SPREAD[e] * ((dmw - ab) * sp1).sum()) * HOURS * 1000 / yrs1 / 1e6
        r[f'이동량_{k}'] = round(shift); r[f'흡수량_{k}'] = round(mwh); r[f'흡수율_{k}(%)'] = round(100 * ab.sum() / (dmw * len(R1)), 1)
        r[f'CO2_{k}(t/년)'] = round(mwh * EF_MARG[e]); r[f'SMP절감_{k}(백만원/년)'] = round(won, 1)
        r[f'절감/할인비50_{k}'] = round(won / (shift * 50 / 1e3), 2)
    c1rows.append(r)
C1 = pd.DataFrame(c1rows)
print('\n[실제 풍력 제어량 기준 보수(이행 0.3·계수 0.36·미흡수 0)~낙관(이행 0.7·계수 0.45·미흡수 50%)]')
print(C1.to_string(index=False))
print(' 추천일 SMP차(저녁-낮) 평균', round(float(np.mean(sp1)), 1), '원/kWh, 제어일', round(float(sp1[R1.curt.values > 0].mean()), 1))
x1t.to_csv(f'{OUT}/keep_threshold_curtail.csv', index=False, encoding='utf-8-sig')
C1.to_csv(f'{OUT}/summary_range_curtail.csv', index=False, encoding='utf-8-sig')
R1.to_csv(f'{OUT}/rec_days_curtail.csv', encoding='utf-8-sig')

# ---- 저장 ----
T.to_csv(f'{OUT}/participation.csv', index=False, encoding='utf-8-sig')
S.to_csv(f'{OUT}/summary_range.csv', index=False, encoding='utf-8-sig')
xt.to_csv(f'{OUT}/keep_threshold.csv', index=False, encoding='utf-8-sig')
C.to_csv(f'{OUT}/cross_curtail.csv', index=False, encoding='utf-8-sig')
R.to_csv(f'{OUT}/rec_days.csv', encoding='utf-8-sig')
# 웹 슬라이더용: 참여율 1~100%별 보수~낙관 범위. 주 방식(θ)은 잉여를 거의 못 잡아서 실제 풍력 제어량 기준을 쓴다.
web = {'basis': f'{A1}~{B1} 풍력 출력제어량', 'rec_days_per_year': round(len(R1) / yrs1), 'ev': EV, 'kwh': KWH, 'grid': []}
for p in [x / 100 for x in range(1, 101)]:
    g = {'p': round(100 * p)}
    for k, c in COMPLY.items():
        dmw = delta_mw(p, c); ab = np.minimum(dmw, R1.H.values)
        mwh = ab.sum() * HOURS / yrs1
        g[k] = dict(mw=round(dmw, 1), absorb=round(100 * ab.sum() / (dmw * len(R1)), 1), mwh=round(mwh),
                    shift=round(dmw * HOURS * len(R1) / yrs1),
                    won={e: round(((ab * sp1).sum() + f * ((dmw - ab) * sp1).sum()) * HOURS * 1000 / yrs1 / 1e6, 1) for e, f in UNABS_SPREAD.items()},
                    co2={e: round(mwh * ef) for e, ef in EF_MARG.items()})
    web['grid'].append(g)
web['keep'] = {k: {'x': round(100 * X1[k], 1), 'ci': x1t.loc[i, '95% 구간']} for i, k in enumerate(COMPLY)}
json.dump(web, open(f'{OUT}/impact_grid.json', 'w'), ensure_ascii=False)
print('done')
