# 4단계 설계 (일부): 모니터링 페이지와 캘린더 알림

범위: ROADMAP 4단계의 1(캘린더 구독)과 2(모니터링 페이지)만. 재학습, 카카오톡, 웹 푸시, 사용성 테스트는 하지 않는다.
모델·등급 경계·추천 규칙은 바꾸지 않는다. 새로 계산하는 것은 채점과 표시뿐이다.

## 캘린더 (`jeju_ev/ics.py` → 저장소 루트 `calendar.ics`)
- 입력: `analysis/실시간기록/predictions.csv`, 운영 모델(`config.MODEL_NAME`)만.
- 같은 날짜가 여러 기준일에 예보되면 가장 늦은 기준일 값을 쓴다. 오늘−30일 이후 날짜만 남긴다.
- 추천일(recommended=1): "⚡ 충전 추천일 11~14시", 11:00~14:00 KST, 알림 전날 21:30·당일 10:00.
- 등급 '높음': 종일 일정 "💰 충전 할인 가능성 높음", 알림 전날 21:30.
- UID는 `rec-YYYYMMDD`, `low-YYYYMMDD`로 고정해 구독 캘린더에서 갱신·삭제가 반영된다.
- 메인 페이지: webcal 링크, Google 캘린더 구독 링크(`calendar.google.com/calendar/r?cid=webcal://…`), .ics 받기.

## 모니터링 (`jeju_ev/monitor.py` + `analysis/시연/monitor_template.html` → `monitor.html`)
- 누적 적중률: '높음' 정밀도와 저가일 포착률, 표본 외(2025-12~2026-11, 월별 보정, 리드 2) 뒤에 실시간 리드 2 기록을 이어 붙인다. 실측 정의는 `site.score_log`와 같다.
- 등급별 신뢰도: 등급별 실제 저가일 비율(표본 외·실시간·합계), 확률 구간별 신뢰도 그림.
- 예보 모델별 오차: 2단계 `out_stage2/ensemble_compare.csv`, `ensemble_daily.csv`(net_s 11~14시, 리드 2, 2025-06~12), 90% 구간 포함률.
- 최근 30일: 실측이 있는 가장 최근 30일의 예보 확률·등급과 실제 저가일·11~14시 SMP.
- 실시간 리드별 채점과 추천일 적중(같은 기준일 3일 중 실제 SMP 최저일을 골랐는지).

## 실행
`predict_daily.py` 8단계에서 매일 만든다(실패해도 예측·기록은 유지). `--status-only`에서는 calendar.ics만 다시 만든다.
Actions 커밋 대상에 `monitor.html`, `calendar.ics`를 더했다.
