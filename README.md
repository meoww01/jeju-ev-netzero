# 남는 재생에너지를 충전으로: AI 기상 예보 기반 제주 전기차 충전 할인일 제안

**Turning Surplus Renewables into EV Charging: AI Weather Forecast-Based Discount Days for Jeju**

서비스 이름: 제주 충전 예보

AI융합콜로퀴움 연계 지역문제해결 경진대회 (글로벌 넷제로 분야)

- **시연 페이지:** https://meoww01.github.io/jeju-ev-netzero/ (매일 자동 갱신)
- **모니터링:** https://meoww01.github.io/jeju-ev-netzero/monitor.html
- **캘린더 구독 주소:** https://meoww01.github.io/jeju-ev-netzero/calendar.ics

이 저장소는 [2sseul/jeju-ev-netzero](https://github.com/2sseul/jeju-ev-netzero)를 포크해 자동 운영과 후속 개선을 더한 것이다.

## 개요

제주는 재생에너지 설비가 약 750MW에 이르러 낮에는 전력이 남고 저녁에는 수요가 몰린다. 2024년 6월 재생에너지 입찰제가 도입된 뒤로는 남는 전력이 계통한계가격(SMP, 시간별 전력 도매가격)에 드러나며, 낮 SMP가 0원 이하인 날이 2025년에만 56일 나타났다.

정부는 봄·가을 주말과 공휴일 낮에 전기차 충전요금을 할인하고 있지만, 전력이 남는 날의 62%는 평일이었다. 이 프로젝트는 2-3일 전 기상 예보로 제주의 전력 여유를 예측하고, 이를 바탕으로 충전일과 할인일을 정하는 방법을 제안한다. 2026년 12월부터는 GitHub Actions가 매일 내일~글피를 예측해 실측이 나오기 전에 기록하고, 시연 페이지를 갱신한다.

## 주요 결과

| 질문 | 결과 |
|---|---|
| 수요-태양광은 잉여를 나타내는가 | 공식 출력제어일(2023.01~2024.05, 517일 중 172일)을 AUC 0.916으로 구분 |
| 2일 전 수요 예측은 정확한가 | MAPE 3.18%. 전력거래소 하루 전 공개 예측 5.10%(편향 보정 4.71%) |
| 3일 중 하루를 고르면 | 충전 시간의 수요-태양광이 주말 우선 방식보다 66.7MW 낮음(95% CI 48.1~87.4) |
| 현행 할인 기간에 날짜만 바꾸면 | 2026년 봄·가을 할인 기간에서 저가일 포착 38.1% → 81.0% |

자세한 수치는 `analysis/out_grid/`의 CSV 파일에서 확인할 수 있다.

## 매일 자동 운영

`.github/workflows/daily.yml`이 매일 21:10(한국 시간)에 `predict_daily.py`를 실행하고, 23:10에 한 번 더 시도한다. GitHub 예약 실행은 몇 시간 늦어질 수 있다.

1. 전력통계정보시스템(EPSIS)에서 최근 SMP를, Open-Meteo에서 최신 기상 예보를 받는다.
2. `models/`에 고정해 둔 모델 18개로 내일~글피를 예측한다. 매일 다시 학습하지 않는다.
3. 예측을 `analysis/실시간기록/predictions.csv`에 덧붙인다. 이미 기록한 예측은 고치지 않는다.
4. 시연 페이지, 모니터링 페이지, 캘린더 파일을 다시 만든다. 예측에 실패하면 시연 페이지에 갱신 지연을 표시한다.

| 화면 | 내용 |
|---|---|
| 시연 페이지 | 3일 중 충전 추천일과 추천 시간(11~14시), 저가일 등급(높음·보통·낮음), 확실/애매 배지, 낮 순부하 90% 예측 구간, 참여율 슬라이더, 마지막 갱신 시각 |
| 모니터링 | '높음' 예보의 누적 정밀도와 포착률, 등급별 실제 저가일 비율, 예보 모델별 오차, 최근 30일 예측과 실제 |
| 캘린더 구독 | 추천일 11~14시 일정(전날 21:30, 당일 10:00 알림)과 할인 가능성이 높은 날 |

2026년 12월 22일 기준 '높음' 예보의 누적 정밀도는 71%(38일 중 27일)이고, 실제 저가일 비율은 높음 71%, 보통 30%, 낮음 3%이다. 이 가운데 실시간 기록은 아직 며칠뿐이며, 대부분은 표본 외 검증(2025년 12월~2026년 11월) 결과이다.

## 후속 개선 (2026년 12월)

충전 추천과 불확실성 결과는 이미 본 자료로 얻은 잠정 결과이며, 실측 전에 기록한 예측으로 다시 확인할 예정이다. 설계와 전체 결과는 `docs/설계/`에 있다.

| 주제 | 결과 | 반영 |
|---|---|---|
| 충전 추천 | 추천일 점수에 저가일 확률을 섞으면(α=0.25) 추천일 낮 SMP가 0.81원/kWh 낮아짐(95% CI 0.15~1.64) | 실시간 기록으로 확인한 뒤 결정. 현재 추천 규칙은 그대로 |
| 할인일 기준 | 순위를 섞거나 비용을 반영해 기준을 바꿔도 뚜렷한 이득이 없음 | 저가일 확률 0.4 기준 유지 |
| 예측 구간 | 90% 구간이 실제 값을 90.2% 포함(95% CI 86.9~93.0, 613일) | 시연 페이지에 표시 |
| 확실한 날 | 할인일 판단 적중률 96.7%(전체 90.7%). 충전 추천에서는 유의한 차이 없음 | 할인일에만 배지 표시 |
| 예보 가중 평균 | 현행 방식보다 오차가 8.2MW 큼(학습 기간과 겹치는 비교) | 채택하지 않음 |
| 풍력 추정 | 추정 풍력을 빼면 저가일 구분 AUC가 0.878에서 0.901로 오르지만, 추천일 선택의 성과는 차이 없음 | 추천에 쓰지 않음. 코드는 [`stage2/wind`](https://github.com/meoww01/jeju-ev-netzero/tree/stage2/wind) 브랜치 |

### 효과 추정

공식 풍력 출력제어량(2023년 7월-2024년 5월)으로 다시 계산하면, 추천일 추가 부하가 약 11MW(참여율 12~25%)를 넘을 때부터 효과가 줄어든다. 출력제어 회피분에만 한계 배출계수를 적용한 보수적 추정에서, 참여율 10%일 때 효과는 다음과 같다.

- CO₂ 감축: 연 163~436t. 옮긴 충전 전체를 감축으로 치는 방식의 약 1/4이다.
- 전력 구매비용 절감: 연 1,500만~7,100만 원

처음 정한 방식은 풍력이 빠진 지표 탓에 실패해, 결과를 본 뒤 실제 출력제어량 기준으로 바꾸었다. 이행률과 배출계수는 가정값이고, 2024년 6월 이후의 잉여는 직접 재지 못했다.

## 방법

- **데이터:** 전력거래소의 제주 수요, 발전량, 출력제어, SMP, 하루전 발전계획용 수요예측 자료(2019~2026년)와 Open-Meteo의 5종 기상 예보(best match, ECMWF, GFS, ICON, GEM)의 1·2·3일 전 실행분. 수요와 수요-태양광 예측에는 best match를 뺀 4개의 평균을 쓴다.
- **모델:** HistGradientBoosting. 실제 운영처럼 예측 시점에 알 수 있는 기상 예보와 달력 정보를 입력하고(저가일 분류에는 최근 SMP도 입력), 하이퍼파라미터는 조정하지 않았다.
- **검증:** 매달 그 이전 자료로만 다시 학습하는 walk-forward 방식. 2026년 시험은 2025년까지의 자료로 모델과 기준값을 고정했다.
- **비교와 통계:** 전력거래소 공개 예측, 선형 회귀, 주말 고정·맑은 날 규칙과 비교하고, Diebold-Mariano 검정과 21일 블록 부트스트랩 95% 신뢰구간으로 차이를 확인했다.
- **운영 모델:** 수요 1개, 수요-태양광 1개, 저가일 분류 15개(예보 5종 × 1·2·3일 전), 확률 보정 1개를 고정해 쓴다. 학습 자료의 마지막 날은 `models/meta.json`에 있다.

## 폴더 구성

```text
index.html                 시연 페이지 (GitHub Pages, 자동 생성)
monitor.html               모니터링 페이지 (자동 생성)
calendar.ics               캘린더 구독 파일 (자동 생성)
predict_daily.py           매일 예측·기록·페이지 생성
train_freeze.py            운영 모델 학습과 저장
jeju_ev/                   운영 코드 (수집, 특징, 예측, 판단, 페이지)
models/                    고정 모델 18개와 meta.json
tests/                     원본 코드와의 비교, 운영 코드 테스트
docs/설계/                 단계별 설계와 결과
.github/workflows/         매일 자동 실행 설정
data/                      전력거래소 발전량·출력제어, 기상청 ASOS 관측자료
analysis/
├── raw/                   전력거래소 수요·SMP·공개 수요예측 자료
├── 수집/                  기상 예보와 SMP를 내려받는 스크립트
├── ens_price.py           다중 예보 저가일 예측, 충전 시뮬레이션
├── grid_forecast.py       수요·태양광·풍력·순부하 예측
├── robustness*.py         기준 모델 비교, 공식 예측 비교, 강건성 검증
├── stage1_*.py            충전 추천 점수, 할인일 기준 비교
├── stage2_*.py            예측 구간, 확실한 날, 가중 평균 비교
├── stage3_impact.py       참여율별 효과 추정
├── forecast_today.py      수동 예측 (predict_daily.py로 대체)
├── charts_*.py            그림 생성
├── out_grid/, out_price/  결과 표
├── out_stage1~3/          후속 개선 결과 표
├── 그림/                  결과 그림
├── 실시간기록/            실측 공개 전에 저장한 예측
└── 시연/                  시연·모니터링 페이지 원본
```

## 실행 방법

Python 3.11을 쓴다. 고정한 numpy 2.0.2가 Python 3.13용으로 배포되지 않아 3.13에서는 설치되지 않는다.

### 오늘 예측

저장된 모델을 쓰므로 과거 예보를 내려받을 필요가 없다.

```bash
pip install -r requirements.txt
python predict_daily.py --dry         # 예측만 출력, 파일은 그대로
python predict_daily.py               # 예측 기록, 페이지 갱신
```

### 테스트

```bash
pip install -r requirements-dev.txt
pytest                                # 빠른 테스트
pytest -m slow                        # 포스터 수치 재현 (예보 원자료 필요)
```

### 연구 결과 다시 계산

기상 예보 원자료(약 80MB)는 용량 때문에 올리지 않았다. 내려받은 뒤 실행한다. `wx/fc.json`은 [수집방법.md](analysis/수집/수집방법.md)의 설명대로 따로 받아야 한다.

```bash
python -m jeju_ev.weather --download 2024-05-01 2026-11-10   # 5종 예보의 1·2·3일 전 예보
cd analysis
python 수집/fc_dl.py .                # 제주 4개 지점 1·2일 전 예보
python 수집/fc_dl_d2_early.py .       # 2022~2023년 2일 전 예보
python 수집/fc_dl_d3.py .             # 3일 전 예보
python grid_forecast.py               # 수급 예측
python robustness4.py                 # 최종 검증
```

운영 모델을 다시 만들려면 저장소 루트에서 `python train_freeze.py`를 실행한다. `models/`를 덮어쓴다.

예보를 다시 내려받으면 값이 조금 달라 결과도 완전히 같지는 않다. 2026년 12월에 다시 계산했을 때 2일 전 수요 예측 MAPE는 3.18%에서 3.16%로, 2026년 연중 저가일 포착률은 84.6%에서 82.7%로 바뀌었고, 할인 기간 포착률 81.0%는 같았다. 그래서 포스터 수치 재현 테스트의 일부는 다시 받은 예보로는 통과하지 않는다.

## 데이터 출처

| 데이터 | 출처 |
|---|---|
| 제주 시간별 전력수요 | 한국전력거래소, 공공데이터포털 |
| 제주 태양광·풍력 발전량 | 한국전력거래소, 공공데이터포털 |
| 제주 출력제어 기록 | 한국전력거래소, 공공데이터포털 |
| 제주 시간별 SMP | 한국전력거래소, 전력통계정보시스템(EPSIS) |
| 제주 하루전 발전계획용 수요예측, 하루전 SMP | 한국전력거래소 |
| 1·2·3일 전 기상 예보, ERA5 재분석 | Open-Meteo |
| ASOS 시간자료 | 기상청 기상자료개방포털 |

## 참고문헌

결과보고서의 참고문헌과 번호가 같다.

1. 아시아투데이, “‘출력제어’ 빈번하던 제주…올해는 ‘제로’,” 2025. 7. 21. https://www.asiatoday.co.kr/kn/view.php?key=20250721010012105 (접속일: 2026. 11. 8.)
2. 한국전력거래소, “제주 시범사업 개요,” 제주 시범사업 사업자 설명회, 2024. 5. 28. https://www.kpx.or.kr/boardDownload.es?bid=0209&list_no=72633&seq=1 (접속일: 2026. 11. 8.)
3. 명호산, 김세호, “재생에너지 출력제한에 따른 출력량 배분 방안 연구,” 전기전자학회논문지, 제23권, 제1호, pp. 173-180, 2019. doi:10.7471/ikeee.2019.23.1.173
4. 곽은섭, 민재현, 정호철, 문채주, “제주지역 재생에너지 수용을 위한 HVDC 및 BESS 활용에 관한 연구,” 한국전자통신학회 논문지, 제16권, 제6호, pp. 1339-1348, 2021. doi:10.13067/JKIECS.2021.16.6.1339
5. 한국전력거래소, “제주 시범사업 관련 주요 Q&A,” 제주 시범사업 사업자 설명회, 2024. 5. 28. https://www.kpx.or.kr/boardDownload.es?bid=0209&list_no=72633OOO202405281409541662&seq=2 (접속일: 2026. 11. 8.)
6. 기후솔루션·플랜잇, “제주 출력제어 사례로 본 최소발전용량 하향 조정의 편익,” 2025. https://forourclimate.org/ko/research/616 (접속일: 2026. 11. 8.)
7. 경향신문, “제주 전기차 수요 폭증에 민간 보급 재개···전체 차량 중 12% 육박,” 2026. 8. 5. https://www.khan.co.kr/article/202608051513001 (접속일: 2026. 11. 8.)
8. 대한민국 정책브리핑, “전기차 충전요금 가을철 주말·공휴일 낮시간대 할인 개시,” 기후에너지환경부 브리핑, 2026. 9. 5. https://www.korea.kr/news/policyNewsView.do?newsId=156780349 (접속일: 2026. 11. 8.)
9. Q. Zhao, X. Liu, and J. Fang, “Extreme Gradient Boosting Model for Day-Ahead STLF in National Level Power System: Estonia Case Study,” Energies, vol. 16, no. 24, 7962, 2023.
10. B. Bochenek et al., “Day-Ahead Wind Power Forecasting in Poland Based on Numerical Weather Prediction,” Energies, vol. 14, 2164, 2021.
11. T. Hong, P. Wang, and H. L. Willis, “A Naïve multiple linear regression benchmark for short term load forecasting,” in Proc. 2011 IEEE PES General Meeting, 2011.
12. T. Hong and S. Fan, “Probabilistic electric load forecasting: A tutorial review,” International Journal of Forecasting, vol. 32, no. 3, pp. 914-938, 2016.
13. 이정화, 이충현, 조성래, “VCG 경매 기반 개인 전력 거래를 위한 ARIMA 모델 이용 지역 전력 수요량 예측 기법,” 한국통신학회논문지, 2022.
14. B. Acun, B. Morgan, H. Richardson, N. Steinsultz, and C.-J. Wu, “Unlocking the Potential of Renewable Energy Through Curtailment Prediction,” arXiv:2405.18526, 2024.
15. 벤처스퀘어, “해줌, ‘2024년 대한전기학회 하계학술대회’ 논문상 수상.” https://www.venturesquare.net/946586 (접속일: 2026. 11. 8.)
16. W. Jeon, S. Cho, and S. Lee, “Estimating the Impact of Electric Vehicle Demand Response Programs in a Grid with Varying Levels of Renewable Energy Sources: Time-of-Use Tariff versus Smart Charging,” Energies, vol. 13, no. 17, 4365, 2020.
17. H.-S. Han, E. Oh, and S.-Y. Son, “Study on EV Charging Peak Reduction with V2G Utilizing Idle Charging Stations: The Jeju Island Case,” Energies, vol. 11, no. 7, 1651, 2018.
18. K.-W. Cheng, Y. Bian, Y. Shi, and Y. Chen, “Carbon-Aware EV Charging,” arXiv:2209.12373, 2022.
19. S.-W. Park, K.-S. Cho, G. Hoefter, and S.-Y. Son, “Electric vehicle charging management using location-based incentives for reducing renewable energy curtailment considering the distribution system,” Applied Energy, vol. 305, 117680, 2022.
20. S. Saadatmandi, G. Chicco, A. Favenza, A. Mozzato, and F. Giordano, “Smart electric vehicle charging for reducing photovoltaic energy curtailment,” Electric Power Systems Research, vol. 230, 110181, 2024.
21. Z. A. Needell, W. Wei, and J. E. Trancik, “Strategies for beneficial electric vehicle charging to reduce peak electricity demand and store solar energy,” Cell Reports Physical Science, vol. 4, no. 3, 101287, 2023.
22. M. R. Bailey, D. P. Brown, B. C. Shaffer, and F. A. Wolak, “Show Me the Money! A Field Experiment on Electric Vehicle Charge Timing,” American Economic Journal: Economic Policy, vol. 17, no. 2, pp. 259-284, 2025.
23. A. La Nauze et al., “Can electric vehicles aid the renewable transition? Evidence from a field experiment incentivizing midday charging,” Journal of Public Economics, vol. 260, 105696, 2026.
24. T. Garg, R. Hanna, J. Myers, S. Tebbe, and D. G. Victor, “Electric vehicle charging at the workplace: Experimental evidence on incentives and environmental nudges,” Journal of Environmental Economics and Management, vol. 139, 103383, 2026.
25. 파이낸셜뉴스, “낮엔 싸게 충전, 저녁엔 전력망으로… 제주 V2G 실증 ‘전력망 자원화’ 시험대,” 2026. 9. 6. https://www.fnnews.com/news/202609061144422371 (접속일: 2026. 11. 8.)
26. Octopus Energy, “Free whizz: Octopus launches Power-ups, free energy when the sun shines and the wind blows.” https://octopus.energy/press/free-whizz-octopus-launches-power-ups-free-energy-when-the-sun-shines-and-the-wind-blows/ (접속일: 2026. 11. 8.)
27. Electricity Maps, “Carbon- and price-aware charging for CPMS, CPOs, fleets, and OEMs.” https://www.electricitymaps.com/solutions/emobility (접속일: 2026. 11. 8.)
28. F. Howarth, “Fuelling our road revolution with renewable energy,” Octopus EV, BIEE 발표 자료. https://www.biee.org/wp-content/uploads/Fuelling-our-road-revolution-with-renewable-energy-Fiona-Howarth-Octopus.2.pdf (접속일: 2026. 11. 8.)
29. 파이낸셜뉴스, “제주 전력정보 한데 묶어 AI로 예측… 2027년 통합 플랫폼 구축,” 2026. 10. 9. https://www.fnnews.com/news/202610091020323927 (접속일: 2026. 11. 8.)
30. 한국전력거래소, “제주 시간별 전력수요,” 공공데이터포털. https://www.data.go.kr/data/15065239/fileData.do (접속일: 2026. 11. 8.)
31. 한국전력거래소, “제주 하루전 발전계획용 수요예측.” https://new.kpx.or.kr/pssJeju.es?mid=a10606090200&device=pc (접속일: 2026. 11. 8.)
32. 한국전력거래소, “제주 태양광·풍력 시간별 발전량,” 공공데이터포털. https://www.data.go.kr/data/15127502/fileData.do, https://www.data.go.kr/data/15065269/fileData.do (접속일: 2026. 11. 8.)
33. 한국전력거래소, “전국 태양광 풍력 제어횟수 및 제주 풍력 제어량,” 공공데이터포털, 2026. 9. 30. 기준. https://www.data.go.kr/data/15132422/fileData.do (접속일: 2026. 11. 8.)
34. 한국전력거래소, “시간별 SMP,” 전력통계정보시스템(EPSIS). https://epsis.kpx.or.kr/epsisnew/selectEkmaSmpShdChart.do?menuId=040202 (접속일: 2026. 11. 8.)
35. Open-Meteo, “Previous Runs API.” https://open-meteo.com/en/docs/previous-runs-api (접속일: 2026. 11. 8.)
36. F. X. Diebold and R. S. Mariano, “Comparing Predictive Accuracy,” Journal of Business & Economic Statistics, vol. 13, no. 3, pp. 253-263, 1995.
