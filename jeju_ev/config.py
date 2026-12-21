"""상수와 경로.

값은 모두 연구 스크립트에서 그대로 가져왔다. 고정일, 하이퍼파라미터, 등급 경계는 바꾸지 않는다
(CLAUDE.md 연구 무결성 규칙 2·3, STAGE0.md "하지 말 것").
"""
from pathlib import Path

# ---------- 경로 ----------
ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / "analysis"
RAW = ANALYSIS / "raw"                      # 원본: ens_price.A + '/raw'
WX = ANALYSIS / "wx"                        # 기상 예보 원자료 (.gitignore)
ENS_DIR = WX / "ens"                        # 원본: ens_price.load 의 f'{A}/wx/ens/{m}_*.json'
OUT_PRICE = ANALYSIS / "out_price"          # 원본: ens_price.O
OUT_GRID = ANALYSIS / "out_grid"            # 원본: grid_forecast.OG
REC_DIR = ANALYSIS / "실시간기록"             # 원본: forecast_today.REC
PREDICTIONS_CSV = REC_DIR / "predictions.csv"
DEMO_DIR = ANALYSIS / "시연"
MODELS_DIR = ROOT / "models"                # PR 2(train_freeze)에서 채운다
INDEX_HTML = ROOT / "index.html"

TZ = "Asia/Seoul"

# ---------- 지점과 예보 모델 ----------
# 원본: grid_forecast.SITES, forecast_today.LAT/LON (문자열), 수집/ens_dl.py LAT/LON
SITES = ["jeju", "gosan", "seongsan", "seogwipo"]
LAT = [33.5141, 33.2938, 33.3868, 33.2461]
LON = [126.5297, 126.1628, 126.8802, 126.5653]
LAT_STR = "33.5141,33.2938,33.3868,33.2461"
LON_STR = "126.5297,126.1628,126.8802,126.5653"

# 원본: ens_price.MODELS, forecast_today.M4
MODELS = ["best_match", "ecmwf_ifs025", "gfs_global", "icon_global", "gem_global"]
M4 = ["ecmwf_ifs025", "gfs_global", "icon_global", "gem_global"]

# 원본: ens_price.VARS (Open-Meteo 변수 이름 → 짧은 이름). 순서가 열 순서를 정한다.
VARS = {
    "temperature_2m": "temp",
    "precipitation": "rain",
    "wind_speed_10m": "ws",
    "shortwave_radiation": "rad",
    "cloud_cover": "cloud",
}
VV = list(VARS.values())                    # 원본: forecast_today.vv
LEADS = (1, 2, 3)

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

# ---------- 입력 열 ----------
# 원본: forecast_today.XC4, ens_price.CAL, ens_price.LAG
XC4 = VV + ["hour", "month", "doy", "dow", "offday", "holiday"]
CAL = ["month", "doy", "dow", "offday", "holiday"]
LAG = ["smin4", "smean14", "cnt14"]
SMP_COLS = [f"c{i}" for i in range(1, 25)]  # 원본: ens_price.hc
MID_COLS = [f"c{i}" for i in range(11, 17)] # 원본: ens_price.mids (저가일 라벨: 11~16시 끝시각)

# ---------- 시간 창 ----------
WIN_MID = [12, 13, 14]                      # 원본: forecast_today.win_ (11~14시 할인 시간)
PEAK_HOURS = (18, 22)                       # 원본: forecast_today ev_ = c.hour.between(18, 22)
DAILY_WX_HOURS = (10, 16)                   # 원본: ens_price.daily_wx 의 hour.between(10, 16)

# ---------- 기간과 고정일 ----------
START = "2024-06-05"                        # 원본: ens_price.START (분류기 학습 시작)
M4_MIN_DATE = "2024-05-05"                  # 원본: forecast_today.m4 의 d.date >= '2024-05-05'
LG_START = "2024-01-01"                     # 원본: ens_price.idx 시작
LG_END = "2027-12-31"                       # 원본: ens_price.idx 끝
FREEZE_DEM = "2026-09-30"                   # 원본: forecast_today md_ 학습 조건
FREEZE_NET_S = "2025-12-31"                 # 원본: forecast_today mn_ 학습 조건
FREEZE_CLF = "2026-11-07"                   # 원본: forecast_today.FREEZE
FREEZE = {"dem": FREEZE_DEM, "net_s": FREEZE_NET_S, "clf": FREEZE_CLF}

MODEL_NAME = "4개 예보"                      # predictions.csv 의 model 값

# ---------- 하이퍼파라미터 (고정, 튜닝 금지) ----------
# 원본: grid_forecast.hgb
HGB_PARAMS = dict(max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
                  min_samples_leaf=20, l2_regularization=1.0, random_state=0)
# 원본: ens_price.clf
CLF_PARAMS = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=7,
                  l2_regularization=1.0, min_samples_leaf=10, random_state=0)
# 원본: forecast_today.platt = LogisticRegression(C=1e6), lo 의 clip 1e-4
PLATT_C = 1e6
LOGIT_EPS = 1e-4

# ---------- 등급 경계 (고정) ----------
# 원본: forecast_today.TIER
TIER_HIGH = 0.4
TIER_MID = 0.1
