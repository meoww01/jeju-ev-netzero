"""포스터 수치 재현 테스트 (0단계 PR 6, 1단계: 원본 스크립트 재실행).

robustness4.py 를 저장소 복사본(임시 폴더)에서 그대로 실행해, 포스터에 실린 수치가 out_grid/ 의 기존 CSV 와
같은지 확인한다. 원본 결과 파일은 덮어쓰지 않는다. analysis/wx/ens/ 원자료가 필요하다(없으면 건너뜀).
실행: pytest -m slow   (약 수 분)

STAGE0 6절의 다음 단계(jeju_ev 함수로 같은 계산을 다시 구현해 비교)는 아직 하지 않았다.
"""
import os
import shutil
import subprocess
import sys
import tarfile
import io
from pathlib import Path

import pandas as pd
import pytest

from jeju_ev import config

pytestmark = pytest.mark.slow

# (근거 파일, 행 이름 열, 행, 값 열, 포스터 값, 허용 오차)  — docs/STAGE0.md 6절
TARGETS = [
    ("rob_official_fair.csv", "방식", "모델 2일 전 (4개 예보)", "MAPE", 3.18, 0.01),
    ("final_charge_2025.csv", None, "운영 모델", "net", 478.7, 0.1),
    ("final_policy_window_2026.csv", "방식", "같은 창, 운영 모델", "저가일포착", 81.0, 0.1),
    ("final_discount_2026.csv", "방식", "운영 모델", "저가일포착", 84.6, 0.1),
]


def _value(df, key_col, row, col):
    if key_col is None:
        return float(df.set_index(df.columns[0]).loc[row, col])
    return float(df.set_index(key_col).loc[row, col])


@pytest.fixture(scope="module")
def rerun(tmp_path_factory):
    ens = config.ENS_DIR
    if not ens.exists() or not any(ens.glob("*.json")):
        pytest.skip("analysis/wx/ens 원자료가 없음")
    root = tmp_path_factory.mktemp("repro")
    # 커밋된 파일만 복사 (git archive). 원본 out_grid 를 건드리지 않게 복사본에서 실행한다.
    data = subprocess.run(["git", "archive", "HEAD"], cwd=config.ROOT, capture_output=True, check=True).stdout
    tarfile.open(fileobj=io.BytesIO(data)).extractall(root)
    os.symlink(config.WX, root / "analysis" / "wx")
    r = subprocess.run([sys.executable, "robustness4.py"], cwd=root / "analysis", capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return root / "analysis" / "out_grid"


@pytest.mark.parametrize("fname,key,row,col,poster,tol", TARGETS)
def test_saved_csv_has_poster_value(fname, key, row, col, poster, tol):
    """저장된 CSV 가 포스터 수치와 같은지 (기준값 확인)."""
    df = pd.read_csv(config.OUT_GRID / fname)
    assert abs(_value(df, key, row, col) - poster) <= tol


@pytest.mark.parametrize("fname,key,row,col,poster,tol", TARGETS)
def test_rerun_reproduces_poster_value(rerun, fname, key, row, col, poster, tol):
    """원본 robustness4.py 를 지금 자료로 다시 돌려도 포스터 수치가 나오는지."""
    got = _value(pd.read_csv(rerun / fname), key, row, col)
    assert abs(got - poster) <= tol, f"{fname} {row} {col}: 재실행 {got} vs 포스터 {poster}"
