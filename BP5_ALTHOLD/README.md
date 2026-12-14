# BP5 ALTHOLD

BP5(Betaflight 2025.12.2, MicoAir H743 V2)의 ALTHOLD 준비를 위한 Python 도구와 결과입니다.

- `bblog`: 블랙박스 로그(.BFL) 디코더와 분석 리포트. 외부 디코더 없이 동작
- `altsim`: 배터리, RealSense, RPi 같은 장착물의 무게, 크기, 위치를 바꿔 가며 Betaflight ALTHOLD를 그대로 돌려 보는 6자유도 시뮬레이터

```bash
cd BP5_ALTHOLD
pip install -e .
python -m bblog report LOG*.BFL --mass 0.9 --wheelbase 0.225 --out bblog_out
python -m altsim run examples/bp5_payload_study.toml --out altsim_out --calib-logs LOG00090.BFL LOG00092.BFL --mass 0.9
```

- [설명서: 그림, 판정 기준, 시뮬레이터 모델과 출처](README_KO.md)
- [로그 분석 결과](results/bblog/) (`checks.csv`, `summary.json`, 그림)
- [시뮬레이션 결과](results/altsim/) (`metrics.csv` 실행 1회당 1행, `calib.json`, 그림)

## 로그 분석 (LOG00090~94, 2026-12-14)

| 로그 | 내용 | 호버 스로틀 | 권장 ap_hover_throttle |
|---|---|---|---|
| LOG00090 | 비행 26.9 s, 안정 호버 16.2 s | 38.7 % | 1418 |
| LOG00091 | 지상 시운전, 최대 추력 무게의 84 % | | |
| LOG00092 | 비행 19.2 s | 39.0 % | 1421 |
| LOG00093 | 지상 시운전, 최대 추력 무게의 89 % | | |
| LOG00094 | 무장만 함 | | |

- ALTHOLD가 켜진 구간은 없음(ANGLE 수동 호버). 현재 `ap_hover_throttle` 1550은 900 g 기준 호버(약 1418)보다 132 높음. mincheck 1050 가정.
- 이륙 순간 기압 고도가 실제보다 3.3 m 낮게 읽힘(두 비행 모두).
- 회전수와 무관한 약 61 Hz 진동이 필터 뒤에도 13 deg/s RMS로 남음(LOG00090).
- 프레임 손실 0.3~0.6 %, 기록 전류 기준 호버 효율 16~18 g/W(전류 센서 배율 확인 필요).
- 다음 ALTHOLD 시험은 `set debug_mode = AUTOPILOT_ALTITUDE`로 기록할 것.

![LOG00090 throttle x frequency](results/bblog/LOG00090_noise.png)
![LOG00090 step response](results/bblog/LOG00090_response.png)

## 시뮬레이션 (배치 6개 x 시나리오 7개 x 몬테카를로 20회)

| 배치 | 질량 | 호버 모터 출력 | ap_hover 권장 | 3 m 진입 후 3 s 이동 | 3 m 진입 지면 충돌 | 3 m/s 하강 돌풍 지면 충돌 |
|---|---|---|---|---|---|---|
| (a) ap_hover 1550 (현재) | 900 g | 38 % | 1415 | 7.8 m 상승 | 0 % | 0 % |
| (b) ap_hover 맞춤 | 900 g | 38 % | 1415 | 0.6 m | 10 % | 30 % |
| (c) D455 앞, RPi 아래 | 1300 g | 46~58 % | 1544 | 0.7 m | 30 % | 45 % |
| (d) 무게중심 맞춤 | 1300 g | 51~53 % | 1545 | 0.7 m | 30 % | 45 % |
| (e) (d)에 900 g 값 1418 | 1300 g | 51~53 % | 1545 | 3.0 m 하강 | 100 % | 100 % |
| (f) (b)에서 근지면 기압 모델 끔 | 900 g | 38 % | 1415 | 0.5 m | 0 % | 0 % |

- 호버 스로틀 불일치 결과(a, e)는 기압계 모델과 무관.
- (b)와 (f)의 차이가 보여 주듯, 지면 충돌 비율은 이륙 2회로 맞춘 근지면 기압 오차 모델에 크게 좌우됨. 1, 2, 3 m에서 실제 높이(D455 깊이 또는 줄자)와 기압 고도를 함께 기록하면 실측으로 바꿀 수 있음.
- 휠베이스 225 mm, 비전 스택 부품별 질량(D455 103 g 제외), 프롭 전력 계수, 항력은 가정값.

![layouts](results/altsim/layouts.png)
![engage at 3 m](results/altsim/scenario_engage_centre.png)
