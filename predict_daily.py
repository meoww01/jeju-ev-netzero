"""매일 예측·기록·페이지 생성 (0단계 PR 3). GitHub Actions 가 매일 실행한다.

사용: python predict_daily.py [--issue YYYY-MM-DD] [--dry] [--skip-smp] [--status-only] [--wx DIR]

처리 순서 (docs/STAGE0.md 3절)
1. SMP 갱신 (--skip-smp 가 아니면): EPSIS 최근 40일 → raw/smp_recent.csv 날짜 기준 병합. 실패해도 계속.
2. 예보 수집: 5개 모델, issue−2일 ~ issue+3일, Previous Runs API.
3. 검증: target·모델마다 리드 L 의 rad 예보가 있는지. 없으면 종료 코드 2 (페이지는 지연 상태로 갱신).
4. 예측: 저장 모델(models/)로 내일·모레·글피.
5. 기록: analysis/실시간기록/predictions.csv 에 추가(같은 issue_date·model 이 있으면 건너뜀),
   특징값은 analysis/실시간기록/features/{issue}_hourly.csv, {issue}_daily.csv 로 저장.
6·7. 채점표와 demo_data.json → 저장소 루트 index.html.
8. (4단계) 모니터링 페이지 monitor.html, 캘린더 구독 파일 calendar.ics. 실패해도 예측 결과는 그대로 둔다.
--dry: 예측만 출력하고 아무 파일도 쓰지 않는다.
--status-only: 예측 없이 demo_data.json 의 status='stale', generated_at 만 바꾸고 index.html 을 다시 만든다.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from jeju_ev import config, decide, ics, models, monitor, site, smp, weather
from jeju_ev.predict import missing_forecasts, predict_issue

LOG_COLS = ["issue_date", "target", "lead", "dow", "offday", "dem_mid", "dem_peak", "net_mid", "p_low", "tier",
            "cloud", "ws", "temp", "rad", "recommended", "freeze", "written_at", "model", "smp_stale", "code_version"]


def now_kst() -> dt.datetime:
    return dt.datetime.now(ZoneInfo(config.TZ))


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=config.ROOT, check=True).stdout.strip()
    except Exception:
        return "unknown"


def append_predictions(P: pd.DataFrame, path=config.PREDICTIONS_CSV) -> bool:
    """predictions.csv 에 새 행을 덧붙인다. 기존 행의 값은 바꾸지 않는다.

    - 같은 issue_date 와 model 이 이미 있으면 기록하지 않고 False.
    - 헤더에 새 열(smp_stale, code_version)이 없으면 헤더에 열을 더하고, 기존 행 끝에는 빈 칸(,)만 붙인다.
      기존 값의 글자는 그대로 남는다(pandas 로 다시 쓰지 않는다).
    """
    path = Path(path)
    new = P[LOG_COLS]
    if not path.exists():
        new.to_csv(path, index=False, encoding="utf-8-sig")
        return True
    old = pd.read_csv(path)
    if "model" in old and ((old.issue_date == new.issue_date.iloc[0]) & (old.model == new.model.iloc[0])).any():
        return False
    raw = path.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    lines = text.splitlines()
    header = lines[0].split(",")
    if header != LOG_COLS:
        assert header == LOG_COLS[:len(header)], f"predictions.csv 열 순서가 예상과 다름: {header}"
        pad = "," * (len(LOG_COLS) - len(header))
        lines = [",".join(LOG_COLS)] + [ln + pad if ln else ln for ln in lines[1:]]
    body = new.to_csv(index=False, header=False, lineterminator="\n").rstrip("\n").split("\n")
    out = "\n".join([ln for ln in lines if ln != ""] + body) + "\n"
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + out.encode("utf8"))
    return True


def status_only(reason: str = "") -> int:
    p = config.DEMO_DIR / "demo_data.json"
    d = json.loads(p.read_text(encoding="utf8"))
    d["status"] = "stale"
    d["generated_at"] = now_kst().isoformat(timespec="seconds")
    if reason:
        d["status_reason"] = reason
    site.write_demo_json(d)
    site.render_index()
    extras(now_kst(), with_monitor=False)
    print("상태만 갱신: stale", reason)
    return 0


def extras(stamp: dt.datetime, J=None, Lg=None, with_monitor: bool = True) -> None:
    """4단계: calendar.ics 와 monitor.html. 실패하면 경고만 남긴다."""
    try:
        print("캘린더 갱신", ics.write_ics(stamp))
    except Exception as e:
        print("경고: calendar.ics 생성 실패:", e, file=sys.stderr)
    if not with_monitor:
        return
    try:
        if J is None:
            J = smp.load_smp()
            Lg = smp.daily_label_and_lags(J)
        log = pd.read_csv(config.PREDICTIONS_CSV)
        data = monitor.build_monitor_json(log, J, Lg, generated_at=stamp.isoformat(timespec="seconds"))
        print("모니터링 갱신", monitor.render_monitor(data))
    except Exception as e:
        print("경고: monitor.html 생성 실패:", e, file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="매일 예측·기록·페이지 생성")
    ap.add_argument("--issue", help="기준일 YYYY-MM-DD (비우면 KST 오늘)")
    ap.add_argument("--dry", action="store_true", help="예측만 출력, 파일을 쓰지 않음")
    ap.add_argument("--skip-smp", action="store_true", help="SMP 갱신 건너뜀")
    ap.add_argument("--status-only", action="store_true", help="예측 없이 상태만 stale 로 갱신")
    ap.add_argument("--wx", default=None, help="예보 원자료 폴더(선택). 주지 않으면 오늘 받은 예보만 쓴다")
    ap.add_argument("--models", default=str(config.MODELS_DIR))
    a = ap.parse_args(argv)
    if a.status_only:
        return status_only()

    issue = a.issue or now_kst().date().isoformat()
    T = pd.Timestamp(issue)
    print("기준일", issue)

    # 1. SMP
    if not a.skip_smp and not a.dry:
        try:
            r = smp.update_recent_smp(days=40)
            print("SMP 갱신, 마지막", r.date.max().date())
        except Exception as e:
            print("경고: SMP 갱신 실패, 계속 진행:", e, file=sys.stderr)

    # 2. 예보
    start, end = (T - pd.Timedelta(days=2)).date().isoformat(), (T + pd.Timedelta(days=3)).date().isoformat()
    extra = {}
    for m in config.MODELS:
        extra[m] = [weather.fetch_previous_runs(m, start, end)]
    W = weather.load_all(ens_dir=a.wx, extra=extra)

    # 3. 검증
    bad = missing_forecasts(W, T)
    if bad:
        print("예보 결측, 예측하지 않음:", bad, file=sys.stderr)
        if not a.dry:
            status_only(f"예보 결측 {len(bad)}건")
        return 2

    # 4. 예측
    bundle = models.load_bundle(a.models)
    J = smp.load_smp()
    Lg = smp.daily_label_and_lags(J)
    P, hourly, daily = predict_issue(bundle, W, Lg, T)
    stamp = now_kst()
    P = P.assign(freeze=config.FREEZE_CLF, written_at=stamp.isoformat(timespec="seconds"), model=config.MODEL_NAME,
                 code_version=git_commit())
    print(P[["target", "lead", "dem_mid", "dem_peak", "net_mid", "p_low", "tier", "recommended", "cloud", "ws",
             "temp", "rad", "smp_stale"]].to_string(index=False))
    if a.dry:
        print("시험 실행: 기록하지 않음")
        return 0

    # 5. 기록
    if append_predictions(P):
        fdir = config.REC_DIR / "features"
        fdir.mkdir(parents=True, exist_ok=True)
        hourly.round(4).to_csv(fdir / f"{issue}_hourly.csv", encoding="utf-8-sig")
        daily.assign(p_raw=P.set_index(pd.to_datetime(P.target)).p_raw).round(4).to_csv(
            fdir / f"{issue}_daily.csv", encoding="utf-8-sig")
        print("기록 추가", config.PREDICTIONS_CSV)
    else:
        print("이미 기록된 기준일, 기록하지 않음")

    # 6·7. 채점과 페이지
    log = pd.read_csv(config.PREDICTIONS_CSV)
    mine = log[(log.issue_date == issue) & (log.model == config.MODEL_NAME)]
    fc = mine if len(mine) else P
    fc = fc[["issue_date", "target", "lead", "dow", "offday", "dem_mid", "dem_peak", "net_mid", "p_low", "tier",
             "cloud", "ws", "temp", "rad", "recommended"]]
    fc = fc.assign(p_raw=fc.target.astype(str).map(P.set_index(P.target.astype(str)).p_raw))  # 2단계 확실/애매 판정용
    fc = decide.guidance(fc.reset_index(drop=True))  # 1단계: 추천 시간, 하나로 정리한 안내
    data = site.build_demo_json(issue, fc.reset_index(drop=True), log, J, Lg,
                                generated_at=stamp.isoformat(timespec="seconds"),
                                smp_stale=int(P.smp_stale.max()), status="ok", freeze=config.FREEZE_CLF)
    site.write_demo_json(data)
    site.render_index()
    print("페이지 갱신", config.INDEX_HTML, "채점된 기록", len(data["log_scored"]))

    # 8. 모니터링과 캘린더
    extras(stamp, J, Lg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
