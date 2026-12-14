# BP5 ALTHOLD 도구 설명서

Betaflight 블랙박스 분석(`bblog`)과 장착물 배치별 ALTHOLD 시뮬레이터(`altsim`). Python 3.9+, numpy/scipy/matplotlib만 사용. 이 폴더에서 실행.

```bash
cd BP5_ALTHOLD
python3 -m venv .venv && source .venv/bin/activate
pip install -e . && pip install pytest && pytest -q
```

## bblog

```bash
python -m bblog report LOG*.BFL --mass 0.9 --wheelbase 0.225 --out bblog_out
python -m bblog info   LOG*.BFL
python -m bblog csv    LOG00090.BFL --out-dir csv
python -m bblog json   LOG*.BFL --out summary.json
```

출력: `report.html`, `png/<log>_<figure>.png`, `summary.json`, `checks.csv`. 터미널에는 로그별 요약과 WARN 항목만 찍힘.

| 그림 | 내용 | 참고한 도구 |
|---|---|---|
| overview | 높이(기압 원시, FC 추정 재현, 기압+가속도 스무더), rcCommand[3], 모터 평균, vbat. 배경색 = 모드 | PX4 Flight Review |
| tracking | 축별 setpoint(초록) 대 gyro(빨강) | PX4 Flight Review |
| response | 스로틀 + TPA 선, 스로틀별 응답 히트맵(viridis 0~2), 평균 스텝 응답 ±1σ, 우측 세로 설정 표기 | Plasmatree PID-Analyzer |
| noise | gyro prefilt / gyro / D-term의 스로틀 x 주파수 맵, 모터 1x, 3x 점선 | PID-Analyzer, PIDtoolbox |
| psd | 안정 호버 구간 PSD, 모터 1~3배 표시, 피크 표(모터 배수 여부, 필터 감쇠 dB) | |
| actuators | 모터 출력(10 Hz LP), rpm, 호버 추력 비율과 CG | PX4 Flight Review |
| accel | 가속도 x+y+z PSD 시간 스펙트로그램, 원시 가속도 | PX4 Flight Review |
| estimator | 기압 잔차, 수직 속도, FC 추정 오차 분포 | |

Checks 표는 값, 기준, OK/WARN/INFO만 둠. 기준:

* `ap_hover_throttle` 추정 = `mincheck + (2000 - mincheck) x f`, f = 수동 호버의 mixer throttle(틸트 보정). ALTHOLD가 출력을 `(x - mincheck)/(2000 - mincheck)`로 바꾸기 때문. mincheck는 헤더에 없어 1050 가정.
* 비행 판정: 공중에서는 body z 가속도가 rpm²에 비례하는 추력을 따라가고 지상에서는 1 g 고정. 둘이 맞고 추력/무게 > 0.85일 때만 비행. 비행 로그에서 얻은 계수를 같은 기체의 지상 로그에도 사용.
* FC 추정 재현: Betaflight 2025.12 `position.c`(PT2 3 Hz, 미분 PT2 1 Hz, 100 Hz, 기압만).
* ALTHOLD 시험 로그는 `set debug_mode = AUTOPILOT_ALTITUDE`로 찍을 것. ALTHOLD 중 실제 스로틀은 setpoint[3]에 남지 않음.

디코더는 `blackbox.c`의 인코딩/예측자를 그대로 구현. I 프레임 직전 P 프레임과의 연속성으로 검증(tests).

## altsim

```bash
python -m altsim trim examples/bp5_payload_study.toml
python -m altsim run  examples/bp5_payload_study.toml --out altsim_out \
       --calib-logs LOG00090.BFL LOG00092.BFL --mass 0.9      # --runs 20 --workers 8
python -m altsim calibrate LOG00090.BFL LOG00092.BFL --mass 0.9 --out calib.json
python -m altsim presets
```

출력: `report.html`(Table 1 배치, Table 2 시나리오별 median [5 %, 95 %]와 P(ground strike), 시나리오별 중앙값+5~95 % 띠, 명목 실행 상태 그리드, 로그 대비 모델 검증, 파라미터 출처 표), `png/*.png`, `metrics.csv`(실행 1회당 1행).

몬테카를로: 시나리오마다 배치별 N회, 모든 배치에 같은 분산 표본(run 0 = 명목). 분산 항목은 study 파일 `[montecarlo]`: 기압 잡음 시드, kT ±3 %, 모터 시정수 ±20 %, CG 위치 미모델 질량 ±20 g, 시작 SoC 0.85~0.98, 지면 근처 기압 오차 모델 진폭 ±50 %.

Python에서 직접:

```python
from altsim.config import load_study
from altsim.components import mass_properties
from altsim.scenarios import make_scenarios
from altsim.sim import Simulator
from altsim.plot import plot_results

study, variants = load_study("examples/bp5_payload_study.toml")
v = variants[1]
sc = make_scenarios(1387, v.params.bf.ap_hover_throttle, 0.2)["engage_centre"]
res = Simulator(mass_properties(v.parts), v.params).run(sc.duration, sc.pilot_factory(), sc.disturb, seed=1)
res.t, res.data["z"], res.data["alt_est"], res.data["ap_I"], res.data["out1"]   # time histories
plot_results(res, engage_t=sc.engage_t).savefig("run.png")
```

study 파일: 좌표 x 앞, y 왼쪽, z 위 [mm], 원점 = 모터 X 중심. 변형마다 `add`, `move`, `remove`, 설정 덮어쓰기, `ap_hover_throttle = "auto"`.

### 모델과 출처

| 항목 | 값 | 출처 |
|---|---|---|
| 모터 정상상태 | rpm + c rpm² = kv_eff dshot V, kv_eff 2271, c 3.03e-5 | LOG00090, 92 최소제곱 |
| 모터 시정수 | 40 ms | 로그 격자 탐색 |
| kT | 1.65e-6 g/rpm² | body z 가속도 대 rpm², 900 g |
| 기압 | 13 Hz, 잡음 0.21 m | 로그 호버 잔차 |
| 지면 근처 기압 오차 | 지상 -4.0 m x TW, 이륙 후 +2.8 m x TW/(1+(h/1.6)²) | 이륙 2회에 눈으로 맞춤, 불확실 |
| Betaflight | ALTHOLD, 고도 추정, 믹서, PID 스케일, TPA, 에어모드 | 2025.12.2 소스 이식 |
| 질량, 모터, 프롭, 배터리 | 700/900/1300 g, RS2205 2300KV, HQ 5x4.5x3, 4S 1550 | 측정 |
| 휠베이스, 비전 스택 부품 분할, 프롭 전력 계수, 항력 | 225 mm 등 | 가정 |

생략: 자세 추정 오차, 필터 세부, 피드포워드, 자세에 대한 프롭워시, 지면 효과 추력 증가.
