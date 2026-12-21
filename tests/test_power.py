"""jeju_ev.power.load_power 가 원본 grid_forecast.py 의 G 와 같은지 실제 data/, raw/ 자료로 비교한다."""
import os

import holidays
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from jeju_ev import config, power
from test_core import orig_lines


@pytest.fixture(scope="module")
def orig_G():
    A_ = str(config.ANALYSIS)
    ns = dict(os=os, pd=pd, np=np, holidays=holidays, A_=A_, ud=__import__("unicodedata"),
              R_=f"{A_}/raw", PRJ=os.path.dirname(A_))
    exec(orig_lines("grid_forecast.py", "ALL = [", "ALL = ["), ns)
    exec(orig_lines("grid_forecast.py", "def find(", "    h = [a for a"), ns)
    exec(orig_lines("grid_forecast.py", "def kpx(", "OFF = G.groupby"), ns)
    return ns["G"]


def test_load_power_matches_original_G(orig_G):
    g = power.load_power()
    assert list(g.index) == list(orig_G.index)
    for c in ["solar", "wind", "curt_solar", "curt_wind", "wind_pot", "dem", "net", "net_s", "date", "hour"]:
        assert_series_equal(g[c], orig_G[c], check_freq=False, check_names=False)
    for c in ["month", "doy", "dow", "holiday", "offday"]:
        np.testing.assert_array_equal(g[c].values, orig_G[c].values, err_msg=c)
    assert g.dem.notna().sum() > 40000 and g.loc["2025"].net_s.notna().sum() > 8000


def test_load_power_end_extends(orig_G):
    g = power.load_power(end="2026-11-12 00:00")
    assert g.index.max() == pd.Timestamp("2026-11-12 00:00")
    assert_series_equal(g.net_s.loc[:"2026-11-01 00:00"], orig_G.net_s, check_freq=False, check_names=False)
