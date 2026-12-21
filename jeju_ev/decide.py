"""판단 규칙: 저가일 등급과 충전 추천일."""
import pandas as pd

from .config import TIER_HIGH, TIER_MID


def tier(p: float) -> str:
    """보정된 저가일 확률을 등급으로 바꾼다.

    원본: forecast_today.py 의 TIER = lambda p: '높음' if p >= .4 else ('보통' if p >= .1 else '낮음')
    """
    return "높음" if p >= TIER_HIGH else ("보통" if p >= TIER_MID else "낮음")


def recommend(rows) -> pd.Series:
    """세 날 가운데 낮 순부하 예측(net_mid)이 가장 작은 날에 1을 준다.

    원본: forecast_today.py 의 P_['recommended'] = (P_.net_mid == P_.net_mid.min()).astype(int)
    최솟값이 같은 날이 여럿이면 원본처럼 모두 1이다.

    rows: net_mid 열이 있는 DataFrame 또는 dict 목록.
    """
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    return (df.net_mid == df.net_mid.min()).astype(int)


# ---------- 1단계: 추천 시간과 하나로 정리한 안내 (docs/설계/stage1_결과.md) ----------
# 개발 구간(2025-06~2026-05)에서 10~16시 중 모델이 고른 3시간 창이 고정 11~14시보다 유의하게 낫지 않았다
# (차이 −0.06원, DM p = 0.85). 그래서 추천 시간은 11~14시로 고정해 보여 준다.
REC_HOURS = "11~14시"


def guidance(rows) -> pd.DataFrame:
    """날짜 카드마다 추천 시간과 판정 한 줄을 붙인다. 추천일 선택(recommended)은 바꾸지 않는다.

    엇갈린 안내(추천하지 않은 날이 '높음'인데 '다른 날을 추천해요'라고 쓰던 경우)를 없앤다.
    - 추천일: good, "충전하기 가장 좋아요"
    - 추천일이 아니고 등급 '높음': ok, "이날도 좋아요"
    - 그 밖: 템플릿의 '낮 전력 여유' 막대(15 + 85 × 상대 여유)가 60 이상이면 ok "괜찮아요", 아니면 no "추천일보다 덜 좋아요"
    verdict_note: 추천일이 '높음'이 아닌데 다른 날이 '높음'이면, 추천일 카드에 그 사실을 한 줄로 적는다.
    """
    df = (rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))).copy()
    mx, mn = df.net_mid.max(), df.net_mid.min()
    room = pd.Series(100.0, index=df.index) if mx == mn else 15 + 85 * (mx - df.net_mid) / (mx - mn)
    high = df.tier == "높음"
    rec = df.recommended == 1
    df["rec_hours"] = REC_HOURS
    df["verdict"] = "no"
    df["verdict_text"] = "추천일보다 덜 좋아요"
    df.loc[room.round() >= 60, ["verdict", "verdict_text"]] = ["ok", "괜찮아요"]
    df.loc[high & ~rec, ["verdict", "verdict_text"]] = ["ok", "이날도 좋아요"]
    df.loc[rec, ["verdict", "verdict_text"]] = ["good", "충전하기 가장 좋아요"]
    df["verdict_note"] = ""
    if high.any() and not (high & rec).any():
        df.loc[rec, "verdict_note"] = "전기가 남을 가능성은 다른 날이 더 높아요"
    return df
