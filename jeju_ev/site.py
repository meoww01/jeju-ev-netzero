"""시연 페이지 자료(demo_data.json)와 index.html 만들기."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import models
from .config import DEMO_DIR, INDEX_HTML, MODEL_NAME, OUT_GRID, OUT_PRICE, WIN_MID
from .decide import tier

OOS_MONTHS = ("2025-12", "2026-11")     # 원본: forecast_today 의 pd.period_range('2025-12', '2026-11', freq='M')
HISTORY_FROM = "2026-09-01"             # 원본: forecast_today 의 pc['2026-09-01':]


def oos_calibrated(Lg: pd.DataFrame) -> pd.Series:
    """월별 표본 외 Platt 보정 확률(2025-12~2026-11). 각 월을 그 이전 자료로만 보정한다.

    원본: forecast_today.py '# 등급 신뢰도' 부분의 oos / pc.
    """
    saved = pd.read_csv(OUT_PRICE / "ens_probs_by_lead.csv", index_col=0, parse_dates=True)
    saved.columns = [1, 2, 3]
    cal2 = saved[2].dropna()
    ycal = Lg.y.reindex(cal2.index).astype(int)
    oos = []
    for per in pd.period_range(*OOS_MONTHS, freq="M"):
        tr = cal2[cal2.index < per.start_time]
        te = cal2[cal2.index.to_period("M") == per]
        if len(te):
            pl = models.fit_platt(tr.values, ycal.reindex(tr.index).values)
            oos.append(pd.Series(models.apply_platt(pl, te.values), index=te.index))
    pc = pd.concat(oos)
    return pd.DataFrame({"p": pc, "tier": pc.map(tier), "y": ycal.reindex(pc.index)})


def score_log(log: pd.DataFrame, smp: pd.DataFrame, Lg: pd.DataFrame) -> pd.DataFrame:
    """기록에 실측(actual_low, actual_mid)을 붙인다. predictions.csv 는 고치지 않는다.

    원본: forecast_today.py '# 시연 자료' 첫 줄의 log['actual_mid'], log['actual_low'].
    actual_mid = 11~14시(끝시각 12,13,14) 평균 SMP, actual_low = 저가일 라벨 y.
    """
    sm = smp.copy()
    sm.columns = range(1, 25)
    mid = sm[WIN_MID].mean(axis=1)
    log = log.copy()
    log["actual_mid"] = [float(mid.get(pd.Timestamp(x), np.nan)) for x in log.target]
    log["actual_low"] = [float(Lg.y.get(pd.Timestamp(x), np.nan)) for x in log.target]
    return log


INTERVAL_PARAMS = OUT_GRID.parent / "out_stage2" / "interval_params.json"


def add_uncertainty(f: pd.DataFrame, params_path=INTERVAL_PARAMS) -> pd.DataFrame:
    """2단계: net_mid 90% 구간(net_lo, net_hi)과 확실/애매(sure) 열을 더한다.

    구간: split conformal 방식 A(최근 365일 오차의 5%·95% 분위수, analysis/stage2_uncertainty.py).
    확실: p_low 원값(p_raw, 없으면 p_low) ≥ 0.7 또는 ≤ 0.05. 개발 구간에서 할인일 판단에만 통과했다(docs/설계/stage2_결과.md).
    파일이 없으면 그대로 돌려준다.
    """
    p = Path(params_path)
    if not p.exists() or "net_mid" not in f:
        return f
    q = json.loads(p.read_text(encoding="utf8"))
    f = f.copy()
    f["net_lo"] = (f.net_mid + q["lo"]).round(1)
    f["net_hi"] = (f.net_mid + q["hi"]).round(1)
    pr = f["p_raw"] if "p_raw" in f else f["p_low"]
    f["sure"] = ((pr >= q["sure_hi"]) | (pr <= q["sure_lo"])).astype(int)
    return f


def build_demo_json(issue: str, forecasts: pd.DataFrame, log: pd.DataFrame, smp: pd.DataFrame, Lg: pd.DataFrame,
                    generated_at: str, smp_stale: int, status: str = "ok", freeze: str = None,
                    extra_keep=("model",)) -> dict:
    """demo_data.json 내용을 만든다.

    원본: forecast_today.py 의 json.dump(dict(asof, freeze, smp_last, forecasts, tiers, history, op_eval,
          discount, log_scored, log_days), ...). 템플릿이 쓰는 asof, forecasts, tiers, history 는 그대로 두고
          generated_at, smp_stale, status 를 더한다.
    tiers, history: 원본(2025-12~ 월별 표본 외 보정)에 실시간으로 채점된 2일 전 예측(model='4개 예보')을 이어 붙인다.
    """
    scored = score_log(log, smp, Lg).dropna(subset=["actual_low"])
    oos = oos_calibrated(Lg)
    live = scored[(scored.lead == 2) & (scored.model == MODEL_NAME)]
    live = live[~pd.to_datetime(live.target).isin(oos.index)]
    t_all = pd.concat([oos[["tier", "y"]],
                       pd.DataFrame({"tier": live.tier.values, "y": live.actual_low.values},
                                    index=pd.to_datetime(live.target))])
    tiers = {k: dict(days=len(g), hit=int(g.y.sum()), rate=round(float(g.y.mean()), 3)) for k, g in t_all.groupby("tier")}
    hist = [dict(date=str(i.date()), tier=r.tier, actual=int(r.y)) for i, r in oos.loc[HISTORY_FROM:].iterrows()]
    hist += [dict(date=str(t), tier=tr, actual=int(a)) for t, tr, a in zip(live.target, live.tier, live.actual_low)]

    fc25 = pd.read_csv(OUT_GRID / "final_charge_2025.csv", index_col=0).net
    op_eval = [dict(구간="확인", 묶음=363, 첫날=fc25["첫날 고정"], 주말=fc25["주말 우선"], 일사=fc25["맑은 날 규칙"],
                    운영모델=fc25["운영 모델"], 완벽=fc25["완벽한 선택"], 달성률=79.0)]
    disc = pd.read_csv(OUT_GRID / "final_discount_2026.csv").to_dict("records")
    keep = ["issue_date", "target", "lead", "tier", "recommended", "actual_low", "actual_mid"] + [c for c in extra_keep if c in log]
    f = add_uncertainty(forecasts.drop(columns=[c for c in ("smp_stale",) if c in forecasts], errors="ignore"))
    return dict(
        asof=issue,
        freeze=freeze,
        smp_last=str(smp.dropna(how="all").index.max().date()),
        forecasts=json.loads(f.to_json(orient="records", force_ascii=False)),
        tiers=tiers,
        history=hist,
        op_eval=op_eval,
        discount=disc,
        log_scored=json.loads(scored[keep].to_json(orient="records", force_ascii=False)),
        log_days=int(log[log.model == MODEL_NAME].issue_date.nunique()),
        generated_at=generated_at,
        smp_stale=int(smp_stale),
        status=status,
    )


def write_demo_json(data: dict, demo_dir=DEMO_DIR) -> Path:
    p = Path(demo_dir) / "demo_data.json"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")
    return p


IMPACT_GRID = OUT_GRID.parent / "out_stage3" / "impact_grid.json"


def impact_slider(path=IMPACT_GRID) -> dict | None:
    """3단계 참여율 슬라이더 자료. 보수(lo) = 이행 0.3·한계계수 0.36·미흡수 0, 낙관(hi) = 이행 0.7·0.45·미흡수 50%.

    효과 유지 X는 보수적 값(이행 0.7) ~ 낙관적 값(이행 0.3). 원본: analysis/stage3_impact.py.
    """
    path = Path(path)
    if not path.exists():
        return None
    g = json.loads(path.read_text(encoding="utf8"))
    grid = [{"p": x["p"],
             "lo": {"mw": x["보수"]["mw"], "absorb": x["보수"]["absorb"], "co2": x["보수"]["co2"]["보수"], "won": x["보수"]["won"]["보수"]},
             "hi": {"mw": x["낙관"]["mw"], "absorb": x["낙관"]["absorb"], "co2": x["낙관"]["co2"]["낙관"], "won": x["낙관"]["won"]["낙관"]}}
            for x in g["grid"]]
    return {"ev": g["ev"], "keep": {"lo": round(g["keep"]["낙관"]["x"]), "hi": round(g["keep"]["보수"]["x"])}, "grid": grid}


def render_index(demo_dir=DEMO_DIR, out=INDEX_HTML) -> Path:
    """template.html 의 __DATA__ 를 demo_data.json 으로 바꿔 저장소 루트 index.html 에 쓴다.

    원본: 시연/build_demo.py (원본은 analysis/시연/index.html 에 쓰고, 루트로 손으로 복사했다).
    """
    demo_dir = Path(demo_dir)
    html = (demo_dir / "template.html").read_text(encoding="utf8").replace(
        "__DATA__", (demo_dir / "demo_data.json").read_text(encoding="utf8"))
    html = html.replace("__IMPACT__", json.dumps(impact_slider(), ensure_ascii=False, separators=(",", ":")))
    Path(out).write_text(html, encoding="utf8")
    return Path(out)
