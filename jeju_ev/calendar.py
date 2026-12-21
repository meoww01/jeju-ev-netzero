"""달력 특징: month, doy, dow, holiday, offday."""
import holidays
import pandas as pd


def calendar_frame(dates) -> pd.DataFrame:
    """날짜별 달력 특징을 만든다.

    원본: ens_price.py 의 Lg['dow'], Lg['month'], Lg['doy'], Lg['holiday'], Lg['offday']
          (kr = holidays.KR(years=range(2021, 2028)))
          grid_forecast.py 의 G['month'], G['doy'], G['dow'], G['holiday'], G['offday']
          (kr_ = holidays.KR(years=range(2019, 2028)))
    - holiday = holidays.KR 에 있으면 1
    - offday = 주말(dow >= 5) 또는 공휴일
    holidays.KR 은 범위 밖 연도를 조회하면 자동으로 확장하므로(expand=True) 두 원본과 결과가 같다.

    dates: 날짜(자정) 목록. 반환 DataFrame 의 인덱스는 dates 그대로다.
    """
    idx = pd.DatetimeIndex(dates)
    years = sorted(set(idx.year)) or [2024]
    kr = holidays.KR(years=years)
    out = pd.DataFrame(index=idx)
    out["month"] = idx.month
    out["doy"] = idx.dayofyear
    out["dow"] = idx.dayofweek
    out["holiday"] = [int(x.date() in kr) for x in idx]
    out["offday"] = ((out.dow >= 5) | (out.holiday == 1)).astype(int)
    return out
