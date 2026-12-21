"""모델 생성, 저장·불러오기, Platt 보정.

하이퍼파라미터는 config.HGB_PARAMS, config.CLF_PARAMS 에 고정돼 있다. 튜닝하지 않는다.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from .config import CLF_PARAMS, HGB_PARAMS, LOGIT_EPS, PLATT_C


def make_hgb() -> HistGradientBoostingRegressor:
    """수요·순부하 회귀 모델(학습 전).

    원본: grid_forecast.py 의 hgb(t, X, y) = HR(max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
          min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(t[X], t[y])
    """
    return HistGradientBoostingRegressor(**HGB_PARAMS)


def make_clf() -> HistGradientBoostingClassifier:
    """저가일 분류기(학습 전).

    원본: ens_price.py 의 clf = lambda t, X: HC(max_iter=200, learning_rate=0.05, max_leaf_nodes=7,
          l2_regularization=1.0, min_samples_leaf=10, random_state=0).fit(t[X], t.y.astype(int))
    """
    return HistGradientBoostingClassifier(**CLF_PARAMS)


def fit_hgb(t, X, y):
    """원본 grid_forecast.hgb 와 같은 호출 방식: t[X] 로 t[y] 를 학습한다."""
    return make_hgb().fit(t[X], t[y])


def fit_clf(t, X):
    """원본 ens_price.clf 와 같은 호출 방식: t[X] 로 t.y.astype(int) 를 학습한다."""
    return make_clf().fit(t[X], t.y.astype(int))


def logit(p) -> np.ndarray:
    """확률을 로짓으로 바꿔 (n, 1) 배열로 돌려준다.

    원본: forecast_today.py 의 lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) /
          (1 - np.clip(p, 1e-4, 1 - 1e-4))).reshape(-1, 1)
    """
    p = np.asarray(p, dtype=float)
    c = np.clip(p, LOGIT_EPS, 1 - LOGIT_EPS)
    return np.log(c / (1 - c)).reshape(-1, 1)


def fit_platt(p, y) -> LogisticRegression:
    """Platt 보정 모델을 학습한다.

    원본: forecast_today.py 의 platt = LogisticRegression(C=1e6).fit(lo(cal2.values), ycal.values)
    (cal2 = out_price/ens_probs_by_lead.csv 의 리드 2 열, ycal = Lg.y)
    """
    return LogisticRegression(C=PLATT_C).fit(logit(p), np.asarray(y).astype(int))


def apply_platt(platt: LogisticRegression, p) -> np.ndarray:
    """원본: platt.predict_proba(lo(p))[:, 1]"""
    return platt.predict_proba(logit(p))[:, 1]


def save_model(model, path) -> Path:
    """joblib 으로 저장한다. sklearn 버전은 models/meta.json 에 함께 기록한다(train_freeze.py)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path):
    """joblib 으로 불러온다."""
    return joblib.load(Path(path))


def check_sklearn(meta: dict, strict: bool = True) -> None:
    """meta.json 에 적힌 sklearn 버전과 지금 버전이 다르면 오류를 낸다.

    requirements.txt 의 scikit-learn==1.6.1 고정이 지켜지는지 확인하기 위한 것이다.
    """
    saved = meta.get("sklearn")
    if saved and saved != sklearn.__version__ and strict:
        raise RuntimeError(f"sklearn 버전 불일치: 저장 {saved}, 현재 {sklearn.__version__}")


def clf_name(lead: int, model: str) -> str:
    """분류기 파일 이름. 예: clf_L2_gfs_global.joblib"""
    return f"clf_L{lead}_{model}.joblib"


def load_bundle(models_dir, strict: bool = True) -> dict:
    """models/ 의 저장 모델을 모두 불러온다.

    반환: {'meta', 'dem', 'net_s', 'platt', 'clf': {(lead, model): 분류기}}
    """
    models_dir = Path(models_dir)
    meta = json.loads((models_dir / "meta.json").read_text(encoding="utf8"))
    check_sklearn(meta, strict)
    out = {"meta": meta, "clf": {}}
    for k in ("dem", "net_s", "platt"):
        out[k] = load_model(models_dir / f"{k}.joblib")
    for L in meta["leads"]:
        for m in meta["clf_models"]:
            out["clf"][(int(L), m)] = load_model(models_dir / clf_name(int(L), m))
    return out
