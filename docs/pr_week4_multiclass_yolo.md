# feat: 4주차 리치마작 영상 자동 패보 MVP 및 37종 YOLO 전환

## 배경

4차 업무의 목표인 **AI/Computer Vision 기반 소프트웨어 주제 선정, 요구사항
분석, 기술 스택 결정, 기능 구현, Unit Test, 실행 가능한 결과물 및 발표 자료
작성**을 위해 리치마작 중계 영상 기반 자동 패보 초안 생성기를 개발했습니다.

기존 손패 인식은 YOLO가 `mahjong_tile` 한 종류의 위치만 찾고, 잘라낸 이미지를
ViT가 다시 분류하는 구조였습니다. 실제 502초 장면 52패를 수동 검수한 결과 이
구조의 분류 정확도는 55.8%(29/52)로 확인되었습니다. 또한 고정된 손패 구역이나
13개 슬롯을 전제로 자르는 방식은 패의 위치 이동, 기울기, 가림에 취약했습니다.

이번 PR에서는 각 패를 독립 객체로 다루고, **37종 멀티클래스 YOLO가 한 번의
추론으로 패의 위치와 종류를 동시에 출력**하도록 학습 및 실행 경로를
전환합니다. YOLO가 검출한 패 이미지는 검수 화면과 증거 이미지에만 사용하며,
멀티클래스 모델 사용 시 손패 분류를 위해 ViT를 다시 호출하지 않습니다.

## 핵심 이미지

### 손패 인식 구조 변경

![손패 인식 구조 변경](https://github.com/seigetank/s_food_vision/blob/dev/feature/week4_mvp/docs/pr_assets/architecture-multiclass-yolo.png?raw=true)

### 실영상 검출 및 기존 분류 기준선

![실영상 검출과 기존 분류 기준선](https://github.com/seigetank/s_food_vision/blob/dev/feature/week4_mvp/docs/pr_assets/baseline-metrics.png?raw=true)

![502초 장면 개별 패 YOLO 검출](https://github.com/seigetank/s_food_vision/blob/dev/feature/week4_mvp/docs/pr_assets/yolo-detection-502s.jpg?raw=true)

![502초 장면 기존 분류 정오답](https://github.com/seigetank/s_food_vision/blob/dev/feature/week4_mvp/docs/pr_assets/baseline-classification-502s.jpg?raw=true)

### 37종 YOLO 학습 진행

![37종 YOLO 학습 진행](https://github.com/seigetank/s_food_vision/blob/dev/feature/week4_mvp/docs/pr_assets/training-progress.png?raw=true)

## 주요 변경 사항

### 1. 영상 기반 자동 패보 MVP

- KML 중계 영상의 분석 구간과 2x2 플레이어 화면 분리
- 움직임 이후의 안정 프레임 선택
- 네 플레이어 화면 전체에서 개별 물리 패 검출
- 시간순 손패 관측값과 이벤트 초안 생성
- 버림패 영역 변화 검출 및 종료 자막 OCR 보조
- 편집 가능한 JSON 및 MJAI 기반 JSONL 초안 출력
- Streamlit 기반 영상 동기화, 패 박스 확인, 이벤트 검수 UI

### 2. 고정 구역 분할 제거

- 고정 13칸 좌표로 손패를 자르는 자동 인식 경로 제거
- YOLO가 실제 패 한 장마다 독립 bounding box 생성
- 중복 박스 제거, 밀집된 손패 행 선택, 13/14패 수 정규화
- 검수 화면에도 고정 슬롯이 아닌 YOLO 검출 박스와 개별 crop 표시

### 3. 37종 멀티클래스 YOLO

- `1m`~`9m`, `1p`~`9p`, `1s`~`9s`
- 적도라 `5mr`, `5pr`, `5sr`
- 자패 `E`, `S`, `W`, `N`, `P`, `F`, `C`
- 합성 장면의 모든 박스에 실제 패 class id를 기록하는 데이터 생성기 추가
- one-class 패 위치 검출 가중치에서 localization backbone을 전이해 학습
- 런타임 `DetectedTile`에 `box`, `confidence`, `label`을 함께 전달
- 구형 one-class 가중치는 호환을 위해 ViT fallback으로만 유지

### 4. 검증 및 재현

- 한 장면 수동 정답 52패 기반 순서 정렬 평가 스크립트 추가
- 검출된 패의 분류 정확도와 전체 기준 end-to-end 정확도를 분리 계산
- 누락, 오분류, 과검출 수와 평균 confidence 기록
- 정답/오답 색상 박스가 포함된 2x2 검증 이미지 생성
- 멀티클래스 YOLO 사용 시 ViT를 호출하지 않는 회귀 테스트 추가

## 현재 학습 상태

> 37종 멀티클래스 YOLOv8n 모델은 현재 CPU에서 학습 진행 중입니다.

- 학습 장면: 320장
- 검증 장면: 80장
- 장면당 개별 패: 10~14개
- 클래스 수: 37
- 입력 크기: 640
- batch size: 8
- 목표 epoch: 12
- 초기 가중치: 기존 one-class 패 위치 검출 모델
- 데이터 증강: 위치 이동, 크기 변화, 원근 변환, 밝기/대비, blur,
  motion blur, mosaic, mixup

학습 산출물(`runs/`, `*.pt`)과 생성 데이터셋은 저장소에 포함하지 않습니다.
학습 완료 후 아래 항목을 이 PR에 추가할 예정입니다.

- synthetic validation `Precision`, `Recall`, `mAP50`, `mAP50-95`
- 동일한 502초 실영상 52패의 분류 정확도
- 기존 one-class YOLO + ViT 기준 55.8%와의 비교
- 오분류 class와 누락/과검출 사례

## 4차 업무 요구사항 대응

| 업무요청서 요구사항 | 대응 내용 |
|---|---|
| AI/Computer Vision 활용 주제 선정 | 리치마작 중계 영상 기반 자동 패보 초안 생성기 |
| 프로젝트 목표·요구사항·기술 스택 정리 | `docs/week4_plan.md`, README, 4페이지 발표 자료 |
| Git을 활용한 코드 개발 및 관리 | `dev/feature/week4_mvp` 브랜치에서 기능 단위 개발 |
| 기능 구현 후 Unit Test 작성 및 실행 | 개별 패 검출, 분류 경로, 이벤트, I/O, 검수 기능 테스트 |
| AI 모델 및 OpenCV 기능 활용 | YOLOv8, OpenCV 영상 처리, OCR, 시간축 합의 |
| 실행 가능한 소프트웨어 제공 | `setup_week4.bat`, `run_week4.bat`, Streamlit 앱 |
| 결과 보고 및 발표 | `docs/week4_presentation.pptx` |

## 실행 방법

```powershell
.\setup_week4.bat
.\run_week4.bat
```

37종 YOLO 학습:

```powershell
.\.venv-week4\Scripts\python.exe `
  -m src.train_mahjong_multiclass_detector `
  --regenerate --epochs 12 --imgsz 640 --batch 8 --device cpu
```

동일 장면 분류 평가:

```powershell
.\.venv-week4\Scripts\python.exe `
  -m src.evaluate_mahjong_multiclass
```

테스트:

```powershell
.\.venv-week4\Scripts\python.exe `
  -m pytest -q --basetemp=tmp/pytest-week4
```

## 테스트 결과

- 전체 테스트: **37 passed**
- 멀티클래스 데이터의 class id 보존 테스트 통과
- 멀티클래스 YOLO 직접 분류 경로 테스트 통과
- 기존 one-class YOLO + ViT fallback 회귀 테스트 통과
- 실영상 개별 패 위치 검출: 20시점 80손패 중 73손패가 13/14패
  범위로 검출(91.3%)

## 알려진 한계

- 현재 37종 학습 데이터는 CC0 패 이미지 기반 합성 데이터가 중심입니다.
- 손가림, 배패 도중 장면, 화면 가장자리 패는 누락될 수 있습니다.
- 합성 검증 성능과 실제 중계 영상 분류 성능은 별도로 해석해야 합니다.
- 버림패 분류는 아직 ViT 보조 경로를 사용합니다.
- 자동 생성 이벤트는 모두 `review_required=true`로 저장하며 공식 패보로
  확정하기 전에 사용자 검수가 필요합니다.

## 후속 작업

- [ ] 12 epoch 학습 완료 및 best weight 선정
- [ ] 502초 동일 장면 52패 분류 정확도 재측정
- [ ] 실제 KML 패 박스와 37종 정답 라벨 추가 구축
- [ ] 클래스별 confusion matrix 분석 및 취약 패 증강
- [ ] 손가림·기울기·가장자리·motion blur 중심 hard example mining
- [ ] confidence 및 NMS threshold 튜닝
- [ ] 버림패도 멀티클래스 YOLO 검출 경로로 통합
- [ ] 발표 자료와 README에 최종 수치 반영

## 리뷰 포인트

- 멀티클래스 YOLO를 손패 인식의 기본 경로로 사용하는 것이 적절한지
- one-class + ViT fallback을 호환 경로로 유지할 필요가 있는지
- 실제 영상 라벨링 우선순위와 검증셋 분리 기준이 적절한지
- 누락·과검출을 포함한 end-to-end 정확도 정의가 타당한지
