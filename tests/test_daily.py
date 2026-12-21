"""predict_daily 보조 함수 테스트 (기록 추가, 페이지 생성). 원자료·네트워크 불필요."""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from jeju_ev import config, site, smp
import predict_daily as pdl

FX = Path(__file__).parent / "fixtures"   # 2026-11-08 forecast_today 실행 직후의 파일 (저장소 커밋 3745133)


@pytest.fixture
def smp_1108(tmp_path):
    """11-08 당시의 SMP (smp_jeju + 당시 smp_recent)."""
    shutil.copy(config.RAW / "smp_jeju.csv", tmp_path / "smp_jeju.csv")
    shutil.copy(FX / "smp_recent_20261108.csv", tmp_path / "smp_recent.csv")
    return smp.load_smp(tmp_path)


def test_render_index_reproduces_1108_page(tmp_path):
    shutil.copy(FX / "template_20261108.html", tmp_path / "template.html")   # PR 5 이전 템플릿
    shutil.copy(FX / "demo_data_20261108.json", tmp_path / "demo_data.json")
    out = site.render_index(demo_dir=tmp_path, out=tmp_path / "index.html")
    assert out.read_text(encoding="utf8") == (FX / "index_20261108.html").read_text(encoding="utf8")


def test_tiers_and_history_match_1108_demo_data(smp_1108):
    """11-08 당시 자료로 만든 build_demo_json 이 forecast_today 가 만든 demo_data.json 과 같다."""
    cur = json.loads((FX / "demo_data_20261108.json").read_text(encoding="utf8"))
    J = smp_1108; Lg = smp.daily_label_and_lags(J)
    log = pd.read_csv(FX / "predictions_20261108.csv")
    fc = pd.DataFrame(cur["forecasts"])
    d = site.build_demo_json(cur["asof"], fc, log, J, Lg, generated_at="x", smp_stale=0, freeze=cur["freeze"], extra_keep=())
    assert d["tiers"] == cur["tiers"]
    assert d["history"] == cur["history"]
    stage2 = ("net_lo", "net_hi", "sure")   # 2단계에서 더한 열은 빼고 비교
    assert [{k: v for k, v in r.items() if k not in stage2} for r in d["forecasts"]] == cur["forecasts"]
    for k in ("op_eval", "discount"):   # NaN 이 있어 JSON 글자로 비교 (원본도 json.dump 로 NaN 을 그대로 씀)
        assert json.dumps(d[k], ensure_ascii=False) == json.dumps(cur[k], ensure_ascii=False)
    assert d["log_days"] == 1 and d["smp_last"] == cur["smp_last"]
    assert json.dumps(d["log_scored"], ensure_ascii=False) == json.dumps(cur["log_scored"], ensure_ascii=False)


def _row(issue, k):
    return dict(issue_date=issue, target=f"2026-12-2{k}", lead=k, dow="월", offday=0, dem_mid=600.0, dem_peak=700.0,
                net_mid=400.0 + k, p_low=0.2, tier="보통", cloud=10, ws=3.0, temp=12.0, rad=500, recommended=int(k == 1),
                freeze="2026-11-07", written_at="2026-12-21T21:10:00+09:00", model="4개 예보", smp_stale=0,
                code_version="abc1234")


def test_append_predictions_keeps_old_rows(tmp_path):
    p = tmp_path / "predictions.csv"
    shutil.copy(FX / "predictions_20261108.csv", p)
    before = pd.read_csv(p)
    old_lines = p.read_text(encoding="utf-8-sig").splitlines()[1:]
    P = pd.DataFrame([_row("2026-12-21", k) for k in (1, 2, 3)])
    assert pdl.append_predictions(P, p) is True
    after = pd.read_csv(p)
    assert list(after.columns) == pdl.LOG_COLS
    pd.testing.assert_frame_equal(after.iloc[:len(before)][list(before.columns)], before)   # 기존 값 그대로
    assert after.iloc[:len(before)].smp_stale.isna().all()
    new_lines = p.read_text(encoding="utf-8-sig").splitlines()[1:]
    assert all(n == o + ",," for n, o in zip(new_lines, old_lines))                       # 기존 글자 그대로 + 빈 칸
    assert p.read_bytes().startswith(b"\xef\xbb\xbf")
    assert pdl.append_predictions(P, p) is False                                           # 같은 기준일 두 번째는 건너뜀
    assert len(pd.read_csv(p)) == len(before) + 3
    P2 = pd.DataFrame([_row("2026-12-22", k) for k in (1, 2, 3)])
    assert pdl.append_predictions(P2, p) is True and len(pd.read_csv(p)) == len(before) + 6


def test_new_template_renders_status_fields(tmp_path):
    """PR 5 템플릿: 데이터 자리표시가 남지 않고, 상태 표시 요소가 들어 있다."""
    shutil.copy(config.DEMO_DIR / "template.html", tmp_path / "template.html")
    shutil.copy(FX / "demo_data_20261108.json", tmp_path / "demo_data.json")   # 새 필드가 없는 예전 자료도 그려져야 한다
    html = site.render_index(demo_dir=tmp_path, out=tmp_path / "index.html").read_text(encoding="utf8")
    assert "__DATA__" not in html
    for k in ('id="staleAlert"', 'id="smpNote"', 'id="liveLog"', "D.generated_at", "D.status", "D.smp_stale", "D.log_days"):
        assert k in html
