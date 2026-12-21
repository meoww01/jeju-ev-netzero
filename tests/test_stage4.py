"""4단계: calendar.ics 와 모니터링 자료."""
import datetime as dt
from zoneinfo import ZoneInfo

import pandas as pd

from jeju_ev import config, ics

KST = ZoneInfo("Asia/Seoul")


def _log():
    rows = [
        # 같은 target(11-10)이 두 기준일에 나오면 늦은 기준일을 쓴다
        dict(issue_date="2026-11-07", target="2026-11-10", lead=3, net_mid=300.0, p_low=0.40, tier="높음", recommended=0),
        dict(issue_date="2026-11-08", target="2026-11-10", lead=2, net_mid=310.0, p_low=0.48, tier="높음", recommended=1),
        dict(issue_date="2026-11-08", target="2026-11-11", lead=3, net_mid=330.0, p_low=0.20, tier="보통", recommended=0),
        dict(issue_date="2026-11-08", target="2026-11-12", lead=3, net_mid=330.0, p_low=0.80, tier="높음", recommended=0,
             model="best_match"),
    ]
    d = pd.DataFrame(rows)
    d["model"] = d["model"].fillna(config.MODEL_NAME)
    d["written_at"] = d.issue_date
    return d


def test_ics_events_and_alarms():
    t = ics.build_ics(_log(), dt.datetime(2026, 11, 8, 21, 30, tzinfo=KST))
    assert t.endswith("END:VCALENDAR\r\n") and "\r\n" in t
    assert all(len(ln.encode()) <= 75 for ln in t.split("\r\n"))
    un = t.replace("\r\n ", "")
    assert un.count("BEGIN:VEVENT") == 2                    # 11-10 추천 + 11-10 높음, 다른 모델(11-12)은 제외
    assert "UID:rec-20261110@jeju-ev-netzero" in un and "UID:low-20261110@jeju-ev-netzero" in un
    assert "SUMMARY:⚡ 충전 추천일 11~14시" in un
    assert "DTSTART:20261110T020000Z" in un and "DTEND:20261110T050000Z" in un   # 11~14시 KST
    assert "DTSTART;VALUE=DATE:20261110" in un
    assert un.count("BEGIN:VALARM") == 3
    assert "저가일 확률 48%" in un                            # 늦은 기준일(11-08) 값


def test_ics_drops_old_days():
    t = ics.build_ics(_log(), dt.datetime(2026, 12, 21, 21, 30, tzinfo=KST))
    assert "BEGIN:VEVENT" not in t
