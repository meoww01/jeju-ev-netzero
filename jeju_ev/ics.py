"""4단계 알림: 캘린더 구독 파일(calendar.ics) 만들기.

predictions.csv 에서 운영 모델(config.MODEL_NAME) 기록만 쓴다. 같은 날짜(target)가 여러 기준일에 예보되면
가장 늦은 기준일의 예보를 쓴다. 일정 UID 는 날짜와 종류로 고정해, 구독한 캘린더에서 같은 일정이 갱신된다.
- 추천일(recommended=1): "⚡ 충전 추천일 11~14시" 11:00~14:00 KST, 알림 전날 21:30 과 당일 10:00.
- 등급 '높음': 종일 일정 "💰 충전 할인 가능성 높음", 알림 전날 21:30.
"""
import datetime as dt
from pathlib import Path

import pandas as pd

from .config import MODEL_NAME, PREDICTIONS_CSV, ROOT

ICS_PATH = ROOT / "calendar.ics"
SITE_URL = "https://meoww01.github.io/jeju-ev-netzero/"
KEEP_DAYS = 30          # 지난 일정은 이만큼만 남긴다
REC_TITLE = "⚡ 충전 추천일 11~14시"
LOW_TITLE = "💰 충전 할인 가능성 높음"


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _fold(line: str) -> str:
    """RFC 5545 3.1: 한 줄 75 옥텟 이하, 이어지는 줄은 공백으로 시작. UTF-8 글자를 자르지 않는다."""
    out, cur, n = [], "", 0
    for ch in line:
        b = len(ch.encode("utf8"))
        if n + b > (75 if not out else 74):
            out.append(cur)
            cur, n = "", 0
        cur += ch
        n += b
    out.append(cur)
    return "\r\n ".join(out)


def _alarm(trigger: str, text: str) -> list:
    return ["BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{_esc(text)}", f"TRIGGER:{trigger}", "END:VALARM"]


def latest_forecasts(log: pd.DataFrame, today: dt.date, model: str = MODEL_NAME) -> pd.DataFrame:
    """target 마다 가장 늦은 기준일의 예보 한 줄. today−KEEP_DAYS 이후 날짜만."""
    d = log[log.model == model].copy()
    if d.empty:
        return d
    d["target"] = pd.to_datetime(d.target)
    d["issue_date"] = pd.to_datetime(d.issue_date)
    d = d.sort_values(["target", "issue_date", "written_at"]).groupby("target").tail(1)
    return d[d.target >= pd.Timestamp(today) - pd.Timedelta(days=KEEP_DAYS)].reset_index(drop=True)


def build_ics(log: pd.DataFrame, now: dt.datetime, model: str = MODEL_NAME) -> str:
    """now: KST aware datetime. 반환: CRLF 로 끝나는 ics 문자열."""
    stamp = now.astimezone(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    L = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//jeju-ev-netzero//charge-forecast//KO", "CALSCALE:GREGORIAN",
         "METHOD:PUBLISH", "X-WR-CALNAME:제주 충전 예보", "X-WR-TIMEZONE:Asia/Seoul",
         "X-WR-CALDESC:전기가 남는 날 낮 충전 추천 (매일 21시 갱신)", "REFRESH-INTERVAL;VALUE=DURATION:PT6H",
         "X-PUBLISHED-TTL:PT6H"]
    for r in latest_forecasts(log, now.date(), model).itertuples():
        day = r.target.date()
        ymd = day.strftime("%Y%m%d")
        issued = r.issue_date.date().isoformat()
        p = f"{float(r.p_low) * 100:.0f}%"
        desc = (f"{issued} 예보. 낮 전력 여유(11~14시 순부하) {r.net_mid:.0f} MW, 저가일 확률 {p}, 등급 {r.tier}.\n"
                f"자세히: {SITE_URL}")
        if int(r.recommended) == 1:
            s = dt.datetime(day.year, day.month, day.day, 2, 0)  # 11:00 KST = 02:00 UTC
            L += ["BEGIN:VEVENT", f"UID:rec-{ymd}@jeju-ev-netzero", f"DTSTAMP:{stamp}",
                  f"DTSTART:{s:%Y%m%dT%H%M%SZ}", f"DTEND:{s + dt.timedelta(hours=3):%Y%m%dT%H%M%SZ}",
                  f"SUMMARY:{_esc(REC_TITLE)}", f"DESCRIPTION:{_esc(desc)}", "LOCATION:제주",
                  "TRANSP:TRANSPARENT", f"URL:{SITE_URL}"]
            L += _alarm("-PT13H30M", "내일 11~14시가 충전하기 좋아요")
            L += _alarm("-PT1H", "오늘 11~14시 충전 추천")
            L += ["END:VEVENT"]
        if r.tier == "높음":
            e = day + dt.timedelta(days=1)
            L += ["BEGIN:VEVENT", f"UID:low-{ymd}@jeju-ev-netzero", f"DTSTAMP:{stamp}",
                  f"DTSTART;VALUE=DATE:{ymd}", f"DTEND;VALUE=DATE:{e:%Y%m%d}",
                  f"SUMMARY:{_esc(LOW_TITLE)}", f"DESCRIPTION:{_esc(desc)}", "TRANSP:TRANSPARENT", f"URL:{SITE_URL}"]
            L += _alarm("-PT2H30M", "내일은 낮 전기요금이 쌀 가능성이 높아요")
            L += ["END:VEVENT"]
    L.append("END:VCALENDAR")
    return "\r\n".join(_fold(x) for x in L) + "\r\n"


def write_ics(now: dt.datetime, log_path=PREDICTIONS_CSV, out=ICS_PATH) -> Path:
    log = pd.read_csv(log_path)
    Path(out).write_bytes(build_ics(log, now).encode("utf8"))
    return Path(out)
