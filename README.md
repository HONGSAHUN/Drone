# Drone

드론 모델링·비행 제어·강화학습 실험을 정리하는 저장소입니다.

## BP5 MATLAB

[BP5_MATLAB](BP5_MATLAB/)에는 BP5 프레임과 실제 조립 사진을 참고한 MATLAB 비행 시뮬레이션이 있습니다. 사용자 제공 비행 상태 총질량 **1.3kg**을 반영했습니다.

- 3D 기체 외형과 이륙·좌우 이동·착륙 애니메이션
- 위치·자세 제어, 모터 응답, 위치 추종 그래프
- 강화학습용 호버링 환경 코드
- [한국어 설명서](BP5_MATLAB/README_KO.md)

기본 데모는 MATLAB만으로 실행됩니다. 관성·추력·질량분포는 아직 추정값이며, 학습된 강화학습 에이전트는 포함하지 않습니다.

![BP5 모델과 시뮬레이션 결과](BP5_MATLAB/results/baseline.png)

## BP5 ALTHOLD

[BP5_ALTHOLD](BP5_ALTHOLD/)에는 Betaflight ALTHOLD 시험을 위한 Python 도구와 결과가 있습니다.

- `bblog`: 블랙박스 로그(.BFL) 디코더와 분석 리포트(스로틀 x 주파수 맵, 스텝 응답, 모드별 시계열, 점검 표)
- `altsim`: 장착물 배치별 질량, 무게중심, 관성을 반영하고 Betaflight 2025.12 ALTHOLD를 그대로 옮긴 6자유도 시뮬레이터, 몬테카를로 평가
- LOG00090~94 분석 결과와 900 g, 1.3 kg 배치 비교
- [설명서](BP5_ALTHOLD/README_KO.md)

모터, 추력, 기압계 파라미터는 로그에서 식별했고, 휠베이스와 장착물 부품별 질량은 아직 가정값입니다.

![BP5 장착물 배치](BP5_ALTHOLD/results/altsim/layouts.png)

