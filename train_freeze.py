"""고정 모델 학습·저장 (0단계 PR 2). 원자료(analysis/wx/ens/)가 있는 컴퓨터에서 한 번 실행한다.

사용: python train_freeze.py [--out models] [--wx analysis/wx/ens]

기준 구현: analysis/forecast_today.py (model='4개 예보'). 학습 조건은 원본과 같다.
  - dem.joblib        m4_hourly(W, 2), 2024-05-05 ≤ date ≤ 2026-09-30, dem 결측 제외, 입력 XC4
  - net_s.joblib      같은 표, date ≤ 2025-12-31, net_s 결측 제외
  - clf_L{L}_{m}.joblib ×15  리드 L 분류 표, START ≤ date ≤ 2026-11-07, y 결측 제외,
                      입력 daily_wx(m) 5개 + CAL + LAG (리드마다 따로 학습)
  - platt.joblib      out_price/ens_probs_by_lead.csv 의 리드 2 열과 y, LogisticRegression(C=1e6)
  - meta.json         고정일, 열 목록, sklearn 버전, 학습 행 수, git 커밋, 생성 시각, 자료 범위
고정일·하이퍼파라미터는 jeju_ev.config 에 고정돼 있다. 바꾸지 않는다.
"""
import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import sklearn

from jeju_ev import config, features, models, power, smp, weather


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=config.ROOT, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(config.MODELS_DIR))
    ap.add_argument("--wx", default=str(config.ENS_DIR))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print("예보 원자료 불러오기", a.wx)
    W = weather.load_all(ens_dir=a.wx)
    G = power.load_power()
    Lg = smp.daily_label_and_lags(smp.load_smp())
    rows, cover = {}, {}
    for L in config.LEADS:
        cover[L] = {m: [str(W[L][m].index.min()), str(W[L][m].index.max())] for m in config.MODELS}

    # ---------- 수요·순부하 (원본: forecast_today md_, mn_) ----------
    F2 = features.m4_hourly(W, 2, power=G)
    t_dem = F2[(F2.date <= config.FREEZE_DEM) & F2.dem.notna()]
    t_net = F2[(F2.date <= config.FREEZE_NET_S) & F2.net_s.notna()]
    models.save_model(models.fit_hgb(t_dem, config.XC4, "dem"), out / "dem.joblib")
    models.save_model(models.fit_hgb(t_net, config.XC4, "net_s"), out / "net_s.joblib")
    rows["dem"] = dict(n=len(t_dem), first=str(t_dem.date.min().date()), last=str(t_dem.date.max().date()))
    rows["net_s"] = dict(n=len(t_net), first=str(t_net.date.min().date()), last=str(t_net.date.max().date()))
    print("dem", rows["dem"], "net_s", rows["net_s"])

    # ---------- 저가일 분류기 (원본: forecast_today 예측 루프의 clf(t, x)) ----------
    clf_cols = {}
    for L in config.LEADS:
        dx, cols = features.classifier_frame(W, L, Lg)
        t = dx[(dx.index <= config.FREEZE_CLF) & dx.y.notna()]
        for m in config.MODELS:
            models.save_model(models.fit_clf(t, cols[m]), out / models.clf_name(L, m))
            clf_cols[m] = cols[m]
        rows[f"clf_L{L}"] = dict(n=len(t), pos=int(t.y.sum()), first=str(t.index.min().date()), last=str(t.index.max().date()))
        print(f"clf L{L}", rows[f"clf_L{L}"])

    # ---------- Platt 보정 (원본: forecast_today platt) ----------
    saved = pd.read_csv(config.OUT_PRICE / "ens_probs_by_lead.csv", index_col=0, parse_dates=True)
    saved.columns = [1, 2, 3]
    cal2 = saved[2].dropna()
    ycal = Lg.y.reindex(cal2.index).astype(int)
    platt = models.fit_platt(cal2.values, ycal.values)
    models.save_model(platt, out / "platt.joblib")
    rows["platt"] = dict(n=len(cal2), first=str(cal2.index.min().date()), last=str(cal2.index.max().date()))

    meta = dict(
        model=config.MODEL_NAME,
        freeze=config.FREEZE,
        start=config.START,
        m4_min_date=config.M4_MIN_DATE,
        leads=list(config.LEADS),
        clf_models=config.MODELS,
        m4_models=config.M4,
        columns=dict(dem=config.XC4, net_s=config.XC4, clf=clf_cols),
        hgb_params=config.HGB_PARAMS,
        clf_params=config.CLF_PARAMS,
        platt=dict(C=config.PLATT_C, source="out_price/ens_probs_by_lead.csv 열 2", coef=platt.coef_.ravel().tolist(),
                   intercept=platt.intercept_.tolist()),
        tier=dict(high=config.TIER_HIGH, mid=config.TIER_MID),
        rows=rows,
        wx_cover=cover,
        smp_last=str(smp.load_smp().dropna(how="all").index.max().date()),
        sklearn=sklearn.__version__,
        pandas=pd.__version__,
        git_commit=git_commit(),
        created_at=dt.datetime.now(ZoneInfo(config.TZ)).isoformat(timespec="seconds"),
    )
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf8")
    n = len(list(out.glob("*.joblib")))
    print(f"저장 {n}개 모델 + meta.json → {out}")
    assert n == 18, n


if __name__ == "__main__":
    main()
