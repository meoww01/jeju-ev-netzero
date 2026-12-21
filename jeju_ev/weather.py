"""기상 예보: Open-Meteo Previous Runs API 수집과 원자료 로딩.

예보 값은 `{변수}_previous_day{L}` 이다. 그 시각을 L일 전에 예보한 값이므로 사후 실측이 섞이지 않는다.
시각은 Asia/Seoul 기준이며, 전력 자료처럼 "그 시간이 끝나는 시각"으로 읽는다(hourly_dates 참조).
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from .config import ENS_DIR, LAT_STR, LEADS, LON_STR, PREVIOUS_RUNS_URL, TZ, VARS


# ---------- 시간 규칙 ----------
def hourly_dates(df: pd.DataFrame) -> pd.DataFrame:
    """시각 인덱스(끝시각)에 date, hour 열을 붙인다.

    원본: ens_price.py 의 dates(w):
          d['date'] = (d.index - pd.Timedelta(hours=1)).normalize()
          d['hour'] = d.index.hour.where(d.index.hour != 0, 24)
    예: 2026-11-08 01:00 → date 11-08, hour 1 / 2026-11-09 00:00 → date 11-08, hour 24
    """
    d = df.copy()
    d["date"] = (d.index - pd.Timedelta(hours=1)).normalize()
    d["hour"] = d.index.hour.where(d.index.hour != 0, 24)
    return d


# ---------- 원자료 → 표 ----------
def sites_mean(obj, lead: int) -> pd.DataFrame:
    """API 응답 하나(4지점 리스트)를 4지점 단순 평균 표로 바꾼다.

    원본: ens_price.py 의 load(m, lead) 안쪽 루프:
          h = pd.DataFrame(x['hourly']); h['ts'] = pd.to_datetime(h.time); h = h.set_index('ts').drop(columns='time')
          h = h[[f'{v}_previous_day{lead}' for v in VARS]]; h.columns = list(VARS.values()); s.append(h)
          fr.append(sum(s) / len(s))
    지점 하나라도 결측이면 그 시각 평균은 결측이다(sum/len, skipna 아님).
    """
    s = []
    for x in obj:
        h = pd.DataFrame(x["hourly"])
        h["ts"] = pd.to_datetime(h.time)
        h = h.set_index("ts").drop(columns="time")
        h = h[[f"{v}_previous_day{lead}" for v in VARS]]
        h.columns = list(VARS.values())
        s.append(h)
    return sum(s) / len(s)


def combine_runs(frames) -> pd.DataFrame:
    """여러 수집분을 시간순으로 잇는다. 같은 시각이 겹치면 나중 것(최근 수집)을 쓴다.

    원본: ens_price.py 의 load(m, lead) 마지막 줄:
          w = pd.concat(fr).sort_index(kind='mergesort'); return w[~w.index.duplicated(keep='last')]
    frames 는 파일 이름 정렬 순서(= 원본 sorted(glob)) 로 넘겨야 결과가 같다.
    """
    w = pd.concat(list(frames)).sort_index(kind="mergesort")
    return w[~w.index.duplicated(keep="last")]


def load_ens_files(model: str, lead: int, ens_dir=ENS_DIR, extra=None) -> pd.DataFrame:
    """`wx/ens/{model}_*.json` 을 읽어 리드 L 의 시간별 예보(temp, rain, ws, rad, cloud)를 만든다.

    원본: ens_price.py 의 load(m, lead) — W[L][m] 의 출처.
    extra: 파일 뒤에 이어 붙일 API 응답 목록(오늘 새로 받은 것). 원본에서 forecast_today 가 새 응답을
           `{m}_2026-11-01.json` 으로 저장해 정렬상 뒤에 오게 한 것과 같은 효과다.
    """
    files = sorted(Path(ens_dir).glob(f"{model}_*.json"), key=lambda p: str(p))
    frames = [sites_mean(json.loads(f.read_text()), lead) for f in files]
    frames += [sites_mean(o, lead) for o in (extra or [])]
    if not frames:
        raise FileNotFoundError(f"예보 원자료 없음: {ens_dir}/{model}_*.json")
    return combine_runs(frames)


def load_all(ens_dir=ENS_DIR, models=None, leads=LEADS, extra=None) -> dict:
    """W[L][m] 사전을 만든다. 원본: ens_price.py 의 W = {L: {m: load(m, L) for m in MODELS} for L in (1, 2, 3)}

    extra: {model: [API 응답, ...]} (선택)
    """
    from .config import MODELS
    models = models or MODELS
    extra = extra or {}
    return {L: {m: load_ens_files(m, L, ens_dir, extra.get(m)) for m in models} for L in leads}


# ---------- 수집 ----------
def previous_runs_url(model: str, start: str, end: str, leads=LEADS, variables=None) -> str:
    """Previous Runs API 요청 주소.

    원본: forecast_today.py 의 ens 요청
          f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={LAT}&longitude={LON}&hourly={pve}"
          f"&start_date=...&end_date={END}&timezone=Asia%2FSeoul&models={m}"
          (pve = ','.join(f'{v}_previous_day{L}' for L in (1, 2, 3) for v in Ve))
    """
    variables = variables or list(VARS)
    hourly = ",".join(f"{v}_previous_day{L}" for L in leads for v in variables)
    q = (f"latitude={LAT_STR}&longitude={LON_STR}&hourly={hourly}"
         f"&start_date={start}&end_date={end}&timezone={urllib.parse.quote(TZ, safe='')}&models={model}")
    return f"{PREVIOUS_RUNS_URL}?{q}"


def fetch_previous_runs(model: str, start: str, end: str, leads=LEADS, retries: int = 3,
                        timeout: int = 120, wait: float = 5.0, save_to=None):
    """Previous Runs API 를 호출해 4지점 응답(list)을 돌려준다.

    원본: forecast_today.py 의 get(url, f) — 최대 3번 시도, HTTP 200 이고 응답이 4지점 리스트일 때만 성공.
    save_to 를 주면 응답을 그대로 파일로 저장한다(원자료는 커밋하지 않는다).
    """
    url = previous_runs_url(model, start, end, leads)
    last = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                body = r.read()
                if r.status == 200:
                    obj = json.loads(body)
                    if isinstance(obj, list) and len(obj) == 4:
                        if save_to:
                            Path(save_to).parent.mkdir(parents=True, exist_ok=True)
                            Path(save_to).write_bytes(body)
                        return obj
                    last = f"응답 형식 오류: {str(obj)[:200]}"
        except Exception as e:  # 네트워크 오류는 재시도
            last = repr(e)
        if i + 1 < retries:
            time.sleep(wait)
    raise RuntimeError(f"예보 수집 실패 {model} {start}~{end}: {last}")
