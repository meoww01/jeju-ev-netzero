"""jeju_ev 핵심 함수 단위 테스트 (STAGE0.md 1절).

원본 비교 테스트는 연구 스크립트(analysis/*.py)를 고치지 않고, 소스에서 필요한 정의만 잘라 실행해
원본 계산과 새 함수의 결과를 비교한다. 원자료(analysis/wx/)는 필요 없다.
"""
import ast
import datetime as dt
import json
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from jeju_ev import calendar, config, decide, features, models, smp, weather

A = config.ANALYSIS


# ---------- 원본 정의 잘라 오기 ----------
def orig_defs(script: str, names, ns: dict) -> dict:
    """연구 스크립트에서 이름이 names 인 최상위 정의(def, 대입)만 골라 ns 안에서 실행한다."""
    tree = ast.parse((A / script).read_text(encoding="utf8"))
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign):
            tg = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in names for t in tg):
                keep.append(node)
    found = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in keep}
    assert set(names) <= found, f"{script} 에서 못 찾은 정의: {set(names) - found}"
    exec(compile(ast.Module(body=keep, type_ignores=[]), script, "exec"), ns)
    return ns


def orig_lines(script: str, first: str, last: str) -> str:
    """first 로 시작하는 줄부터 last 로 시작하는 줄까지 원본 소스를 그대로 돌려준다."""
    lines = (A / script).read_text(encoding="utf8").splitlines()
    i = next(k for k, s in enumerate(lines) if s.startswith(first))
    j = next(k for k, s in enumerate(lines) if k >= i and s.startswith(last))
    return "\n".join(lines[i:j + 1])


@pytest.fixture(scope="module")
def orig_lg():
    """원본 ens_price.py 의 J, Lg 계산 부분을 실제 raw/ 자료로 실행한 결과."""
    ns = dict(pd=pd, np=np, holidays=holidays, A=str(A))
    exec(orig_lines("ens_price.py", "hc = [", "Lg['dow']"), ns)
    return ns


# ---------- 명세의 단위 테스트 ----------
def test_time_rule():
    idx = pd.DatetimeIndex(["2026-11-08 01:00", "2026-11-08 12:00", "2026-11-09 00:00"])
    d = weather.hourly_dates(pd.DataFrame({"v": [1, 2, 3]}, index=idx))
    assert list(d.date) == [pd.Timestamp("2026-11-08")] * 3
    assert list(d.hour) == [1, 12, 24]


def test_lags_fake_smp_match_pandas_expression():
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-01-01", "2024-03-31")
    fake = pd.DataFrame(rng.normal(50, 60, (len(days), 24)), index=days, columns=config.SMP_COLS)
    fake = fake.drop(days[[10, 40, 41]])            # 빠진 날 (rolling 이 NaN 이 되는지)
    fake.loc[days[20], "c13"] = np.nan              # 일부 시간 결측
    lg = smp.daily_label_and_lags(fake, end="2024-04-10", with_calendar=False)

    # 원본 식 (ens_price.py Lg) 을 그대로 적은 것
    idx = pd.date_range("2024-01-01", "2024-04-10"); jr = fake.reindex(idx); mids = [f"c{i}" for i in range(11, 17)]
    e = pd.DataFrame(index=idx)
    e["midmin"] = jr[mids].min(axis=1); e["y"] = (e.midmin <= 0).astype(float).where(e.midmin.notna())
    e["smin4"] = e.midmin.shift(4); e["smean14"] = e.midmin.shift(4).rolling(14).mean(); e["cnt14"] = e.y.shift(4).rolling(14).sum()
    assert_frame_equal(lg, e, check_freq=False)
    assert lg.cnt14.isna().sum() > 14                # 결측 날 때문에 창 전체가 NaN 인 구간이 있다


def test_tier_boundaries():
    assert decide.tier(0.4) == "높음"
    assert decide.tier(0.1) == "보통"
    assert decide.tier(0.0999) == "낮음"
    assert decide.tier(0.3999) == "보통"


# ---------- 원본과의 비교 (실제 raw 자료) ----------
def test_load_smp_matches_original_J(orig_lg):
    J = smp.load_smp()
    assert_frame_equal(J, orig_lg["J"])


def test_lg_matches_original_on_real_smp(orig_lg):
    Lg_o = orig_lg["Lg"]
    lg = smp.daily_label_and_lags(smp.load_smp())
    lg = lg.loc[Lg_o.index]                          # 원본은 2027-12-31 까지
    for c in ["midmin", "y", "smin4", "smean14", "cnt14"]:
        assert_series_equal(lg[c], Lg_o[c], check_freq=False, check_names=False)
    for c in config.CAL:
        np.testing.assert_array_equal(lg[c].values, Lg_o[c].values, err_msg=c)
    # 실제 값이 들어 있는 구간인지 확인 (빈 비교 방지)
    assert lg.loc["2024-06-05":"2026-11-07", "cnt14"].notna().sum() > 800


def test_lg_end_extends_without_changing_values(orig_lg):
    lg = smp.daily_label_and_lags(smp.load_smp(), end="2028-03-01")
    assert lg.index.max() == pd.Timestamp("2028-03-01")
    assert_series_equal(lg.smean14.loc[:"2027-12-31"], orig_lg["Lg"].smean14, check_freq=False, check_names=False)


def test_calendar_known_days():
    c = calendar.calendar_frame(pd.to_datetime(["2026-11-08", "2026-11-09", "2026-01-01", "2026-09-25"]))
    assert c.loc["2026-11-08", "offday"] == 1 and c.loc["2026-11-08", "dow"] == 6   # 일요일
    assert c.loc["2026-11-09", "offday"] == 0                                      # 월요일 (predictions.csv 와 같음)
    assert c.loc["2026-01-01", "holiday"] == 1
    assert c.loc["2026-09-25", "holiday"] == int(dt.date(2026, 9, 25) in holidays.KR(years=2026))


def test_calendar_matches_grid_forecast_G():
    """원본 grid_forecast.py 의 G 달력 줄을 그대로 실행해 비교한다."""
    G = pd.DataFrame(index=pd.date_range("2024-01-01 01:00", "2027-01-01 00:00", freq="h"))
    ns = dict(pd=pd, holidays=holidays, G=G)
    exec(orig_lines("grid_forecast.py", "G['date'] = ", "G['date'] = "), ns)
    exec(orig_lines("grid_forecast.py", "kr_ = holidays.KR", "kr_ = holidays.KR"), ns)
    c = calendar.calendar_frame(G.date.unique()).reindex(G.date)
    for k in ["month", "doy", "dow", "holiday", "offday"]:
        np.testing.assert_array_equal(c[k].values, G[k].values, err_msg=k)


# ---------- 기상 예보 (가짜 원자료로 원본 load 와 비교) ----------
def _fake_response(start, end, seed, nan_at=None):
    """Open-Meteo Previous Runs 응답 모양(4지점 리스트)의 가짜 자료."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, end, freq="h")
    out = []
    for s in range(4):
        h = {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in t]}
        for L in (1, 2, 3):
            for v in config.VARS:
                a = rng.uniform(0, 100, len(t)).round(1).tolist()
                if nan_at is not None and s == 1:
                    a[nan_at] = None
                h[f"{v}_previous_day{L}"] = a
        out.append({"latitude": config.LAT[s], "longitude": config.LON[s], "hourly": h})
    return out


@pytest.fixture(scope="module")
def fake_wx(tmp_path_factory):
    root = tmp_path_factory.mktemp("analysis")
    ens = root / "wx" / "ens"; ens.mkdir(parents=True)
    for k, m in enumerate(config.MODELS):
        # 두 파일이 10-30~10-31 에서 겹친다 → 나중 파일 값을 써야 한다
        (ens / f"{m}_2026-10-01.json").write_text(json.dumps(_fake_response("2026-10-01 00:00", "2026-10-31 23:00", k, nan_at=5)))
        (ens / f"{m}_2026-10-30.json").write_text(json.dumps(_fake_response("2026-10-30 00:00", "2026-11-12 23:00", 100 + k)))
    ns = dict(pd=pd, np=np, json=json, glob=__import__("glob"), A=str(root))
    orig_defs("ens_price.py", ["VARS", "MODELS", "load", "dates", "daily_wx"], ns)
    W_o = {L: {m: ns["load"](m, L) for m in config.MODELS} for L in (1, 2, 3)}
    W_n = weather.load_all(ens_dir=ens)
    return dict(ns=ns, W_o=W_o, W_n=W_n, ens=ens)


def test_load_ens_files_matches_original(fake_wx):
    for L in (1, 2, 3):
        for m in config.MODELS:
            assert_frame_equal(fake_wx["W_n"][L][m], fake_wx["W_o"][L][m])
    w = fake_wx["W_n"][2]["gfs_global"]
    assert w.index.is_unique and w.loc["2026-10-01 05:00"].isna().all()   # 한 지점 결측 → 평균 결측


def test_load_ens_extra_response_overrides(fake_wx):
    extra = _fake_response("2026-11-10 00:00", "2026-11-14 23:00", 999)
    w = weather.load_ens_files("icon_global", 1, fake_wx["ens"], extra=[extra])
    assert w.index.max() == pd.Timestamp("2026-11-14 23:00")
    assert_frame_equal(w.loc["2026-11-10":], weather.sites_mean(extra, 1).loc["2026-11-10":], check_freq=False)


def test_hourly_dates_and_daily_wx_match_original(fake_wx):
    ns = fake_wx["ns"]
    w = fake_wx["W_n"][3]["ecmwf_ifs025"]
    assert_frame_equal(weather.hourly_dates(w), ns["dates"](w))
    assert_frame_equal(features.daily_wx(w, "_ecmwf_ifs025", config.VV),
                       ns["daily_wx"](w, "_ecmwf_ifs025", list(ns["VARS"].values())))


def test_m4_hourly_matches_forecast_today(fake_wx):
    """forecast_today.m4 를 원본 G 달력과 함께 실행해 비교한다."""
    ns = fake_wx["ns"]
    G = pd.DataFrame(index=pd.date_range("2026-09-30 01:00", "2026-11-13 00:00", freq="h"))   # 예보 기간을 덮는 G (원본처럼)
    gns = dict(pd=pd, holidays=holidays, G=G)
    exec(orig_lines("grid_forecast.py", "G['date'] = ", "G['date'] = "), gns)
    exec(orig_lines("grid_forecast.py", "kr_ = holidays.KR", "kr_ = holidays.KR"), gns)
    rng = np.random.default_rng(1)
    G["dem"] = rng.uniform(400, 900, len(G)); G["net_s"] = G.dem - rng.uniform(0, 300, len(G))
    fns = dict(pd=pd, np=np, dates=ns["dates"], G=G, W=fake_wx["W_o"])
    orig_defs("forecast_today.py", ["M4", "vv", "m4"], fns)
    for L in (1, 2, 3):
        o = fns["m4"](L)
        n = features.m4_hourly(fake_wx["W_n"], L, power=G, min_date="2024-05-05")
        assert_frame_equal(n, o)
        assert set(config.XC4) <= set(n.columns)


def test_classifier_frame_matches_forecast_today(fake_wx, orig_lg):
    ns = fake_wx["ns"]; Lg = orig_lg["Lg"]; L = 2; W = fake_wx["W_o"]
    VARS, MODELS, CAL, LAG, START = ns["VARS"], config.MODELS, config.CAL, config.LAG, config.START
    # forecast_today.py 예측 루프의 Dx, lists 만드는 줄을 그대로 적은 것
    fr = {m: ns["daily_wx"](W[L][m], f'_{m}', list(VARS.values())) for m in MODELS}; Dx = Lg.copy()
    for m in MODELS: Dx = Dx.join(fr[m])
    Dx = Dx[Dx.index >= START]; lists = [list(fr[m].columns) + CAL + LAG for m in MODELS]

    lg_new = smp.daily_label_and_lags(smp.load_smp(), end="2027-12-31")
    dx, cols = features.classifier_frame(fake_wx["W_n"], L, lg_new)
    assert [cols[m] for m in MODELS] == lists
    for x in lists:
        assert_frame_equal(dx[x], Dx[x], check_freq=False, check_dtype=False)
    assert dx.loc["2026-11-10", cols["gem_global"][:5]].notna().all()


# ---------- 모델과 보정 ----------
def test_models_match_original_definitions():
    from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
    ns = dict(HC=HC, HR=HR)
    orig_defs("ens_price.py", ["clf"], ns)
    orig_defs("grid_forecast.py", ["hgb"], ns)
    rng = np.random.default_rng(0)
    t = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
    t["y"] = (t.a + rng.normal(size=300) > 0.5).astype(float); t["v"] = t.b * 3 + rng.normal(size=300)
    X = list("abcd")
    co, cn = ns["clf"](t, X), models.fit_clf(t, X)
    assert co.get_params() == cn.get_params()
    np.testing.assert_array_equal(co.predict_proba(t[X]), cn.predict_proba(t[X]))
    ro, rn = ns["hgb"](t, X, "v"), models.fit_hgb(t, X, "v")
    assert ro.get_params() == rn.get_params()
    np.testing.assert_array_equal(ro.predict(t[X]), rn.predict(t[X]))


def test_platt_matches_forecast_today_on_saved_probs(orig_lg):
    from sklearn.linear_model import LogisticRegression
    ns = dict(np=np)
    orig_defs("forecast_today.py", ["lo"], ns)
    lo = ns["lo"]
    p = np.array([0, 1e-6, 0.2, 0.5, 0.9, 1.0])
    np.testing.assert_array_equal(models.logit(p), lo(p))
    # forecast_today 와 같은 방식으로 실제 out_price/ens_probs_by_lead.csv 리드 2 열로 보정
    saved = pd.read_csv(A / "out_price" / "ens_probs_by_lead.csv", index_col=0, parse_dates=True); saved.columns = [1, 2, 3]
    cal2 = saved[2].dropna(); ycal = orig_lg["Lg"].y.reindex(cal2.index).astype(int)
    po = LogisticRegression(C=1e6).fit(lo(cal2.values), ycal.values)
    pn = models.fit_platt(cal2.values, ycal.values)
    q = np.linspace(0.001, 0.9, 25)
    np.testing.assert_allclose(models.apply_platt(pn, q), po.predict_proba(lo(q))[:, 1], rtol=0, atol=1e-12)


def test_save_load_roundtrip(tmp_path):
    m = models.make_clf()
    p = models.save_model(m, tmp_path / "clf.joblib")
    assert models.load_model(p).get_params() == m.get_params()
    models.check_sklearn({"sklearn": __import__("sklearn").__version__})
    with pytest.raises(RuntimeError):
        models.check_sklearn({"sklearn": "0.0.0"})


# ---------- 판단 ----------
def test_recommend_min_net_mid():
    assert list(decide.recommend([{"net_mid": 657.0}, {"net_mid": 317.8}, {"net_mid": 332.0}])) == [0, 1, 0]
    assert list(decide.recommend(pd.DataFrame({"net_mid": [300.0, 300.0, 400.0]}))) == [1, 1, 0]   # 원본처럼 동률은 모두 1


def test_reference_row_tiers_from_predictions_csv():
    """predictions.csv 의 2026-11-08 '4개 예보' 행: 저장된 p_low 로 tier 와 recommended 가 다시 나오는지."""
    log = pd.read_csv(config.PREDICTIONS_CSV)
    r = log[(log.issue_date == "2026-11-08") & (log.model == config.MODEL_NAME)].reset_index(drop=True)
    assert len(r) == 3
    assert [decide.tier(p) for p in r.p_low] == list(r.tier)
    assert list(decide.recommend(r)) == list(r.recommended)


# ---------- 수집 (네트워크 없이) ----------
def test_previous_runs_url_matches_forecast_today_format():
    LAT = "33.5141,33.2938,33.3868,33.2461"; LON = "126.5297,126.1628,126.8802,126.5653"
    Ve = "temperature_2m,precipitation,wind_speed_10m,shortwave_radiation,cloud_cover".split(',')
    pve = ','.join(f'{v}_previous_day{L}' for L in (1, 2, 3) for v in Ve); m = "gfs_global"; END = "2026-11-11"
    expected = f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={LAT}&longitude={LON}&hourly={pve}&start_date=2026-11-01&end_date={END}&timezone=Asia%2FSeoul&models={m}"
    assert weather.previous_runs_url(m, "2026-11-01", END) == expected


def _epsis_text(days):
    parts = []
    for k, d in enumerate(days):
        cs = "\n".join(f'c{i} = textFormmat("{100 + k + i / 100:.2f}",count);' for i in range(1, 25))
        parts.append(f'{cs}\nvar x = 1;\ngridData.push({{"Date":"{d}", "c1":c1}});\n')
    return "var count=2;\n" + "".join(parts)


def test_parse_epsis_matches_smp_recent_regex():
    text = _epsis_text(["2026/11/01", "2026/11/02", "2026/11/03"])
    ns = dict(re=__import__("re"), pd=pd, s=text)
    exec(orig_lines("수집/smp_recent.py", "rows=[]", "d=pd.DataFrame"), ns)   # 원본 정규식 루프 그대로
    d_o = ns["d"]; d_o["date"] = pd.to_datetime(d_o.date)
    assert_frame_equal(smp.parse_epsis(text), d_o.sort_values("date").reset_index(drop=True))
    assert len(d_o) == 3


def test_update_recent_smp_merges_by_date(tmp_path):
    old = pd.DataFrame({"date": pd.to_datetime(["2026-11-01", "2026-11-02"]), **{c: [1.0, 2.0] for c in config.SMP_COLS}})
    old.assign(date=old.date.dt.strftime("%Y-%m-%d")).to_csv(tmp_path / "smp_recent.csv", index=False)
    calls = []
    def fake_fetch(b, e):
        calls.append((b, e)); return _epsis_text(["2026/11/02", "2026/11/03"])
    out = smp.update_recent_smp(days=40, raw_dir=tmp_path, today=dt.date(2026, 11, 3), fetch=fake_fetch)
    assert calls == [(dt.date(2026, 9, 24), dt.date(2026, 11, 4))]
    assert list(out.date.dt.strftime("%m-%d")) == ["11-01", "11-02", "11-03"]
    assert out.c1.tolist()[0] == 1.0 and out.c1.tolist()[1] == pytest.approx(100.01)   # 겹친 날은 새 값
    back = pd.read_csv(tmp_path / "smp_recent.csv")
    assert back.date.tolist() == ["2026-11-01", "2026-11-02", "2026-11-03"]
    # 갱신이 40일 넘게 끊긴 경우: 기존 마지막 날 다음 날부터 받는다
    smp.update_recent_smp(days=40, raw_dir=tmp_path, today=dt.date(2026, 12, 21), fetch=fake_fetch)
    assert calls[-1] == (dt.date(2026, 11, 4), dt.date(2026, 12, 22))


def test_guidance_removes_conflicting_message():
    from jeju_ev.decide import guidance
    rows = pd.DataFrame(dict(net_mid=[500, 450, 520], tier=["높음", "보통", "낮음"], recommended=[0, 1, 0]))
    g = guidance(rows)
    assert list(g.rec_hours) == ["11~14시"] * 3
    assert list(g.verdict) == ["ok", "good", "no"]
    assert g.verdict_text[0] == "이날도 좋아요"  # 예전에는 '높음'인데 '다른 날을 추천해요'가 나올 수 있었다
    assert g.verdict_note[1] and not g.verdict_note[0]
    g2 = guidance(rows.assign(tier=["보통", "높음", "낮음"]))
    assert (g2.verdict_note == "").all()
