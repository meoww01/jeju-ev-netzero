"""4단계 모니터링 페이지(monitor.html) 자료 만들기.

자료
- 실시간: predictions.csv (운영 모델, 실측 SMP 가 나온 날만 채점). 실측 정의는 site.score_log 와 같다.
- 표본 외 참고: site.oos_calibrated (2025-12~2026-11 월별 표본 외 보정, 리드 2).
- 예보 모델별 오차: analysis/out_stage2/ensemble_compare.csv, ensemble_daily.csv (2단계, net_s 11~14시, 리드 2).
- 예측 구간: analysis/out_stage2/interval_coverage.csv.
누적 적중률과 최근 30일은 표본 외 결과 뒤에 실시간 리드 2 기록을 이어 붙인다(겹치는 날은 표본 외를 쓴다, 시연 페이지와 같은 규칙).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import site
from .config import DEMO_DIR, MODEL_NAME, ROOT

OUT2 = ROOT / "analysis" / "out_stage2"
MONITOR_HTML = ROOT / "monitor.html"
TIERS = ["높음", "보통", "낮음"]


def _tier_table(df: pd.DataFrame) -> dict:
    return {k: dict(days=int(len(g)), hit=int(g.y.sum()), rate=round(float(g.y.mean()), 3) if len(g) else None)
            for k, g in df.groupby("tier")}


def _num(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


def build_monitor_json(log: pd.DataFrame, smp: pd.DataFrame, Lg: pd.DataFrame, generated_at: str) -> dict:
    scored = site.score_log(log, smp, Lg)
    mine = scored[scored.model == MODEL_NAME]
    done = mine.dropna(subset=["actual_low"])

    # 실시간 채점: 리드별, 등급별
    by_lead = []
    for L, g in done.groupby("lead"):
        h = g[g.tier == "높음"]
        by_lead.append(dict(lead=int(L), days=int(len(g)), high_days=int(len(h)),
                            high_hit=round(float(h.actual_low.mean()), 3) if len(h) else None,
                            low_days=int(g.actual_low.sum()),
                            caught=round(float((g[g.actual_low == 1].tier == "높음").mean()), 3) if g.actual_low.sum() else None))
    # 추천일 적중: 같은 기준일의 3일 중 실측 11~14시 SMP 가 가장 낮은 날을 골랐나
    rec_rows = []
    for iss, g in mine.dropna(subset=["actual_mid"]).groupby("issue_date"):
        if len(g) == 3 and (g.recommended == 1).sum() == 1:
            rec_rows.append(int(g.loc[g.recommended == 1, "actual_mid"].iloc[0] <= g.actual_mid.min() + 1e-9))

    # 표본 외 + 실시간(리드 2) 이어 붙이기
    oos = site.oos_calibrated(Lg)
    sm = smp.copy()
    sm.columns = range(1, 25)
    mid = sm[[12, 13, 14]].mean(axis=1)
    live = done[done.lead == 2].copy()
    live.index = pd.to_datetime(live.target)
    live = live[~live.index.isin(oos.index)]
    A = pd.concat([oos.assign(src="표본 외"),
                   pd.DataFrame({"p": live.p_low, "tier": live.tier, "y": live.actual_low, "src": "실시간"})]).sort_index()
    A["mid"] = mid.reindex(A.index).values

    hi = (A.tier == "높음").astype(int)
    cum = pd.DataFrame({"date": A.index.strftime("%Y-%m-%d"),
                        "precision": (hi * A.y).cumsum() / hi.cumsum().replace(0, np.nan),
                        "recall": (hi * A.y).cumsum() / A.y.cumsum().replace(0, np.nan)})
    cum = [dict(date=r.date, precision=_num(r.precision), recall=_num(r.recall)) for r in cum.itertuples()]

    # 등급별 신뢰도: 확률 구간별 실제 저가일 비율
    bins = [0, .1, .2, .3, .5, .7, 1.0001]
    A["bin"] = pd.cut(A.p, bins, right=False)
    rel = [dict(lo=float(b.left), hi=min(float(b.right), 1.0), n=int(len(g)), pred=_num(g.p.mean()), obs=_num(g.y.mean()))
           for b, g in A.groupby("bin", observed=True)]

    recent = A.tail(30)
    recent30 = [dict(date=str(i.date()), p=_num(r.p), tier=r.tier, actual=int(r.y), mid=_num(r.mid), src=r.src)
                for i, r in recent.iterrows()]

    # 예보 모델별 오차 (2단계 결과 파일)
    models_err, monthly, cover = [], [], None
    p = OUT2 / "ensemble_compare.csv"
    if p.exists():
        E = pd.read_csv(p)
        models_err = [dict(name=r.방식, days=int(r.일수), mae=float(r.MAE), diff=float(r.현행대비)) for r in E.itertuples()]
    p = OUT2 / "ensemble_daily.csv"
    if p.exists():
        D = pd.read_csv(p, index_col=0, parse_dates=True)
        m = D.assign(e_cur=(D.act - D.현행).abs(), e_avg=(D.act - D.단순평균).abs(), e_w=(D.act - D.가중).abs())
        g = m.groupby(m.index.to_period("M"))
        monthly = [dict(month=str(k), days=int(len(v)), 현행=_num(v.e_cur.mean()), 단순평균=_num(v.e_avg.mean()),
                        가중=_num(v.e_w.mean())) for k, v in g]
    p = OUT2 / "interval_coverage.csv"
    if p.exists():
        C = pd.read_csv(p)
        C = C[C.방식 == C.방식.iloc[0]]  # 첫 방식 = 채택한 A_365_비대칭 (interval_params.json)
        cover = [dict(기간=r.기간, 일수=int(r.일수), 포함률=float(r.포함률), CI=r.포함률CI, 폭=float(r.평균폭MW)) for r in C.itertuples()]

    return dict(
        generated_at=generated_at,
        model=MODEL_NAME,
        smp_last=str(smp.dropna(how="all").index.max().date()),
        live=dict(issues=int(mine.issue_date.nunique()), rows=int(len(mine)), scored=int(len(done)),
                  first=str(mine.issue_date.min()) if len(mine) else None,
                  tiers=_tier_table(done[done.lead == 2].rename(columns={"actual_low": "y"})),
                  by_lead=by_lead, rec_days=len(rec_rows), rec_hit=sum(rec_rows)),
        oos=dict(start=str(oos.index.min().date()), end=str(oos.index.max().date()), days=int(len(oos)),
                 tiers=_tier_table(oos)),
        combined_tiers=_tier_table(A),
        cumulative=cum,
        reliability=rel,
        recent30=recent30,
        model_errors=models_err,
        model_err_monthly=monthly,
        interval_coverage=cover,
    )


def render_monitor(data: dict, demo_dir=DEMO_DIR, out=MONITOR_HTML) -> Path:
    html = (Path(demo_dir) / "monitor_template.html").read_text(encoding="utf8").replace(
        "__DATA__", json.dumps(data, ensure_ascii=False))
    Path(out).write_text(html, encoding="utf8")
    return Path(out)
