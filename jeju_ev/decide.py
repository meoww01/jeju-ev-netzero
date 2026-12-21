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
