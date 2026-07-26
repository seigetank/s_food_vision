# 스마트 냉장고 식품 이미지 처리 및 2D-3D 변환 프로젝트

## 프로젝트 개요

스마트 냉장고 카메라로 촬영한 식품 이미지를 처리하는 Computer Vision 실습 프로젝트입니다. 1주차에는 이미지 전처리와 색상 영역 검출을 수행했고, 2주차에는 Unit Test와 Grayscale 기반 가상 Depth Map, 3D 좌표 배열 변환을 구현했습니다. 이후 RealSense D435 카메라를 이용한 실제 depth frame 캡처와 3주차 YOLOv8 객체 탐지 학습 실습을 추가했습니다.

현재 Depth Map 결과는 두 종류입니다.

- `src/depth_processing.py`: 실제 거리 센서나 딥러닝 모델이 추정한 깊이가 아니라 Grayscale 밝기값을 깊이처럼 사용한 실습용 가상 Depth Map입니다.
- `src/realsense_depth_processing.py`: RealSense D435의 depth stream에서 얻은 meter 단위 depth frame을 이용한 실제 Depth Map입니다.

4주차에는 관심 주제를 리치마작으로 확장해, 녹화 영상의 한 국·한 본장을
분석하고 수정 가능한 패보 초안을 만드는 Human-in-the-loop 컴퓨터 비전
프로그램을 추가했습니다.

## 주요 기능

### 1주차 이미지 전처리

구현 파일:

- `src/basic_processing.py`
- `src/huggingface_loader.py`
- `src/preprocessing.py`
- `src/image_preprocessing.py`

주요 처리 내용:

- `data/sample.png`를 OpenCV로 읽고 HSV 색상 공간에서 빨간색 영역을 감지합니다.
- 빨간색 HSV 범위를 두 구간으로 나누어 mask를 만들고 `cv2.bitwise_and`로 빨간색 영역만 필터링합니다.
- Hugging Face `ethz/food101` 데이터셋을 streaming 방식으로 로드합니다.
- Food-101 이미지를 `224x224` 크기로 조정합니다.
- 평균 밝기가 너무 낮은 이미지와 객체 영역이 너무 작은 이미지를 제외합니다.
- Grayscale 변환과 `cv2.normalize`를 이용한 밝기 정규화를 수행합니다.
- Gaussian Blur, 좌우 반전, 15도 회전, HSV 기반 색상 변화를 적용합니다.
- 전처리 결과 이미지를 `outputs/preprocessing/`에 저장합니다.

### 2주차 Grayscale 기반 가상 Depth Map

구현 파일:

- `src/depth_processing.py`
- `tests/test_depth_processing.py`

주요 처리 내용:

- 입력 이미지를 Grayscale로 변환합니다.
- `cv2.applyColorMap(gray, cv2.COLORMAP_JET)`으로 Depth Map처럼 보이는 컬러 이미지를 생성합니다.
- 각 픽셀의 X, Y 좌표와 Grayscale 밝기값을 Z값으로 사용해 `(height, width, 3)` 형태의 3D 좌표 배열을 생성합니다.
- `None` 입력에 대해 `ValueError`를 발생시킵니다.
- `pytest`로 Depth Map 반환 자료형, 출력 크기, 예외 처리, 3D 배열 크기를 검증합니다.

이 Depth Map은 실제 물체까지의 거리를 나타내지 않습니다. Grayscale 밝기값을 깊이값처럼 사용한 기초 실습용 변환입니다.

### RealSense 실제 Depth Map

구현 파일:

- `src/realsense_depth_processing.py`

주요 처리 내용:

- `pyrealsense2`로 RealSense D435의 depth stream과 color stream을 읽습니다.
- depth frame의 `z16` 값을 depth scale로 변환해 meter 단위 depth 배열을 생성합니다.
- 유효 거리 범위를 `0.1m` 초과, `2.0m` 이하로 제한합니다.
- 가까운 지점이 더 밝게 보이도록 Grayscale Depth Map을 생성합니다.
- `cv2.applyColorMap`으로 컬러 Depth Map을 저장합니다.
- depth intrinsics와 meter 단위 depth 값을 이용해 실제 3D 좌표 point cloud를 계산합니다.
- `outputs/realsense_depth/`에 RGB 이미지, Grayscale Depth Map, 컬러 Depth Map, point cloud 그래프, depth 배열 `.npy` 파일을 저장합니다.

### 3주차 YOLOv8 학습 및 객체 탐지

구현 파일:

- `datasets/week3_yolo_sample/data.yaml`
- `src/train_yolo.py`
- `src/evaluate_yolo.py`
- `src/object_detection.py`

주요 처리 내용:

- `src/train_yolo.py`는 Ultralytics COCO8 예제 데이터셋을 `datasets/week3_yolo_sample/coco8/`에 다운로드합니다.
- `datasets/week3_yolo_sample/data.yaml`은 COCO 클래스 이름과 학습/검증 이미지 경로를 정의합니다.
- 실행 시 로컬 절대 경로를 반영한 `datasets/week3_yolo_sample/data_runtime.yaml`을 생성해 학습에 사용합니다.
- `yolov8n.pt`를 시작 모델로 사용하고, 기본 설정은 CPU 학습, `epochs=10`, `imgsz=640`입니다.
- 학습된 가중치는 `runs/detect/week3_yolo_train/weights/best.pt`에 생성됩니다.
- 사전학습 `yolov8n.pt`와 COCO8 미세조정 모델을 같은 검증셋에서 비교하고 Precision, Recall, mAP50, mAP50-95를 저장합니다.
- `src/object_detection.py`는 기본적으로 학습된 `best.pt`를 사용해 `data/sample.jpg`를 추론합니다.
- 탐지 결과 이미지는 `outputs/object_detection/sample_detected.jpg`, 탐지 결과 JSON은 `outputs/object_detection/detection_results.json`에 저장합니다.
- 평가 결과와 그래프는 `outputs/week3_evaluation/`에 저장합니다.

COCO8은 매우 작은 예제 데이터셋입니다. 현재 구현은 YOLO 학습과 추론 흐름을 실습하기 위한 것이며, 스마트 냉장고 식품 전용 모델이라고 볼 수는 없습니다.

### 4주차 리치마작 패보 초안 생성

구현 파일:

- `src/auto_paifu.py`
- `src/mahjong_assets.py`
- `src/mahjong_detection_data.py`
- `src/image_io.py`
- `src/mahjong_recognition.py`
- `src/recognition_benchmark.py`
- `src/mahjong_tile_detector.py`
- `src/train_mahjong_tile_detector.py`
- `src/mahjong_video.py`
- `src/mahjong_tiles.py`
- `src/paifu_draft.py`
- `week4_paifu_app.py`
- `tests/test_auto_paifu.py`
- `tests/test_week4_paifu.py`

주요 처리 내용:

- `2022 KML Final 1차전.mp4`에는 동1국 0본장 `03:40~10:00` 자동
  분석 프리셋을 적용합니다.
- 2×2 고정 화면을 `player_0`~`player_3`으로 나눠 동시에 처리합니다.
- 움직임이 끝난 프레임마다 각 플레이어 화면 전체를 YOLO에 입력하고,
  물리 패를 한 장씩 검출·크롭합니다. 고정 13칸 좌표는 손패 인식·검수
  경로에서 사용하지 않습니다.
- 공개 타일과 실제 KML 패 컷으로 위치·기울기·간격·조명·초점·손 가림을
  바꾼 1-class 검출 데이터를 생성해 `mahjong_tile` 박스 모델을 학습합니다.
- Apache-2.0 공개 Mahjong Soul 데이터로 학습된 ViT 모델을 이용해 34종
  타일을 자동 분류합니다.
- 각 타일을 원본·국소 대비·선명화·밝고 어두운 감마·좌우 위치 이동의
  7개 패턴으로 추론하고 확률을 평균해 물리 촬영의 조명·초점 변화에
  대응합니다.
- 실제 표식이 보이는 패의 백판(`P`) 오분류를 억제하고, 모양이 유사한
  인접 프레임끼리만 시간축 합의를 적용해 낮은 신뢰도 결과를 안정화합니다.
- 사용자가 정답으로 저장한 로컬 타일 템플릿은 다음 자동 분석부터
  범용 ViT 결과와 보수적으로 결합되어 같은 촬영 환경을 계속 학습합니다.
- 연속 프레임의 버림패 영역 변화와 종료 자막 EasyOCR 결과로 타패·화료
  이벤트 초안을 만듭니다.
- CC0 리치마작 타일 37종을 내려받고 물리 촬영 형태의 합성 학습 이미지를
  생성할 수 있습니다.
- 자동 모델이 맞히지 못한 패는 사용자가 잘라 저장한 템플릿과 편집 화면으로
  보정할 수 있습니다.
- 검수 화면도 고정 손패 사각형을 다시 자르지 않고, 자동 결과에 저장된
  YOLO 박스 좌표의 개별 패 컷을 그대로 표시합니다.
- 손패 문자열과 이벤트를 표 형태로 수정할 수 있습니다.
- 검수 정보가 포함된 JSON과 MJAI 이벤트 표기 기반 JSONL 초안을 내려받습니다.
- 영상 처리, 편집용 스키마, 패보 내보내기를 분리해 이후 천봉 변환기를
  추가할 수 있습니다.

자세한 범위와 사용법은 `docs/week4_plan.md`를 참고합니다.
발표 자료는 `docs/week4_presentation.pptx`에 있습니다.

## 프로젝트 구조

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── setup_week4.bat
├── run_week4.bat
├── week4_paifu_app.py
├── docs/
│   ├── week3_presentation.pptx
│   ├── week3_report.md
│   ├── week4_plan.md
│   └── week4_presentation.pptx
├── data/
│   ├── sample.jpg
│   └── sample.png
├── datasets/
│   └── week3_yolo_sample/
│       └── data.yaml
├── outputs/
│   ├── object_detection/
│   │   ├── detection_results.json
│   │   └── sample_detected.jpg
│   ├── week3_evaluation/
│   │   ├── BoxPR_curve.png
│   │   ├── confusion_matrix_normalized.png
│   │   ├── metrics.json
│   │   └── metrics_comparison.png
│   ├── preprocessing/
│   │   ├── 01_resized.jpg
│   │   ├── 02_gray_normalized.jpg
│   │   ├── 03_blurred.jpg
│   │   ├── 04_flipped.jpg
│   │   └── 05_rotated_color.jpg
│   ├── realsense_depth/
│   │   ├── realsense_color.jpg
│   │   ├── realsense_depth_colormap.jpg
│   │   ├── realsense_depth_gray.jpg
│   │   ├── realsense_depth_m.npy
│   │   └── realsense_point_cloud.png
│   └── virtual_depth/
│       ├── depth_map.jpg
│       └── sample_point_cloud.png
├── src/
│   ├── __init__.py
│   ├── basic_processing.py
│   ├── depth_processing.py
│   ├── huggingface_loader.py
│   ├── image_preprocessing.py
│   ├── evaluate_yolo.py
│   ├── object_detection.py
│   ├── preprocessing.py
│   ├── realsense_depth_processing.py
│   ├── train_yolo.py
│   ├── mahjong_tiles.py
│   ├── mahjong_video.py
│   ├── mahjong_assets.py
│   ├── image_io.py
│   ├── mahjong_recognition.py
│   ├── auto_paifu.py
│   └── paifu_draft.py
└── tests/
    ├── test_depth_processing.py
    ├── test_week3_evaluation.py
    ├── test_auto_paifu.py
    └── test_week4_paifu.py
```

`runs/`, `*.pt`, `datasets/week3_yolo_sample/coco8/`, `datasets/week3_yolo_sample/data_runtime.yaml`은 실행 중 생성되는 학습 산출물이므로 `.gitignore` 대상입니다.

## 개발 환경

- Python 3
- OpenCV
- NumPy
- Hugging Face datasets
- Pillow
- pytest
- matplotlib
- pyrealsense2
- ultralytics
- PyTorch

## 설치 방법

Windows에서 4주차 전용 가상환경과 의존성을 자동으로 설치합니다.

```powershell
.\setup_week4.bat
```

`setup_week4.bat`은 Windows 긴 경로 문제를 피하기 위해
`%LOCALAPPDATA%\s_food_vision\week4-venv`에 전용 환경을 만들며, 다른 PC에서
복사되어 경로가 깨진 기존 `.venv`는 수정하지 않습니다. Python을 자동으로
찾지 못하면 `PYTHON_EXE` 환경변수에 사용할 `python.exe`의 절대 경로를
지정합니다. Codex 번들 Python이 설치된 환경에서는 이를 마지막 대안으로
자동 탐색합니다.

현재 로컬 환경에서는 RTX 3060 Ti가 장치로 확인되지만, 설치된 PyTorch는 CPU 빌드입니다. 따라서 YOLO 학습 스크립트의 기본 설정은 `device="cpu"`입니다.

## 실행 방법

### 1주차 이미지 전처리 실행

```bash
python src/image_preprocessing.py
```

`data/sample.png`의 빨간색 영역 필터링 결과를 OpenCV 창으로 표시하고, Food-101 데이터셋에서 선택한 이미지를 전처리해 `outputs/preprocessing/`에 저장합니다.

### 2주차 가상 Depth Map 실행

```bash
python src/depth_processing.py
```

`data/sample.jpg`를 읽어 Grayscale 밝기 기반 Depth Map을 만들고 `outputs/virtual_depth/depth_map.jpg`로 저장합니다. 실행 중 OpenCV 창으로 원본 이미지와 Depth Map을 표시합니다.

### RealSense 실제 Depth Map 실행

```bash
python src/realsense_depth_processing.py
```

RealSense D435에서 depth frame과 color frame을 캡처하고 `outputs/realsense_depth/`에 결과를 저장합니다.

생성 결과:

- `outputs/realsense_depth/realsense_color.jpg`
- `outputs/realsense_depth/realsense_depth_gray.jpg`
- `outputs/realsense_depth/realsense_depth_colormap.jpg`
- `outputs/realsense_depth/realsense_point_cloud.png`
- `outputs/realsense_depth/realsense_depth_m.npy`

### 3주차 YOLOv8 학습 실행

```bash
python src/train_yolo.py --epochs 10
```

COCO8 예제 데이터셋을 다운로드하고 YOLOv8n 모델을 10 epoch 학습합니다. 학습 결과는 `runs/detect/week3_yolo_train/weights/best.pt`에 생성됩니다. 이 파일은 학습 산출물이므로 커밋 대상에서 제외합니다.

### 3주차 모델 평가 실행

```bash
python src/evaluate_yolo.py
```

사전학습 모델과 COCO8 미세조정 모델을 같은 검증셋에서 비교합니다. 평가 JSON, 비교 그래프, PR curve, 정규화 confusion matrix는 `outputs/week3_evaluation/`에 저장합니다.

현재 재현 결과:

- Precision: `0.6210` → `0.7600`
- Recall: `0.8333` → `0.8333`
- mAP50: `0.8875` → `0.8890`
- mAP50-95: `0.6291` → `0.6244`

Precision은 증가했지만 mAP50-95는 `0.0046` 감소했습니다. 학습 이미지가 4장뿐이므로 미세조정이 일반적인 성능 개선으로 이어졌다고 볼 수 없습니다.

### 3주차 객체 탐지 실행

```bash
python src/object_detection.py
```

학습된 `runs/detect/week3_yolo_train/weights/best.pt`를 사용해 `data/sample.jpg`를 추론합니다.

생성 결과:

- `outputs/object_detection/sample_detected.jpg`
- `outputs/object_detection/detection_results.json`

### 4주차 패보 초안 생성기 실행

최초 한 번은 개별 물리 패 검출 모델을 학습합니다.

```powershell
& "$env:LOCALAPPDATA\s_food_vision\week4-venv\Scripts\python.exe" `
  -m src.train_mahjong_tile_detector `
  --epochs 8 --imgsz 512
```

학습 데이터는 고정 슬롯 좌표가 아니라 위치·기울기·간격·손 가림이 매번
달라지는 합성 장면에 각 패의 실제 YOLO 박스를 기록해 생성합니다. 학습된
모델은 `runs/detect/week4_mahjong_tile_detector/weights/best.pt`에 저장됩니다.

```powershell
.\run_week4.bat
```

또는:

```powershell
& "$env:LOCALAPPDATA\s_food_vision\week4-venv\Scripts\python.exe" `
  -m streamlit run week4_paifu_app.py
```

브라우저에서 녹화 영상을 올리고 한 국·한 본장 구간을 지정합니다. 자동으로
찾은 손패와 이벤트는 반드시 검수한 뒤 JSON 또는 MJAI 기반 JSONL 초안으로
저장합니다.

수백 MB 이상의 녹화 영상은 `로컬 파일 경로` 방식을 선택하면 파일을 다시
복사하거나 업로드하지 않고 OpenCV로 직접 읽습니다.

현재 KML 영상은 경로를 입력한 뒤 `KML 자동 패보 초안 생성`을 누르면 됩니다.
처음 한 번은 약 350MB의 타일 모델과 EasyOCR 모델을 내려받습니다. CPU에서는
수 분이 걸릴 수 있습니다. 화면 없이 JSON만 만들려면 다음 명령을 사용합니다.

```powershell
& "$env:LOCALAPPDATA\s_food_vision\week4-venv\Scripts\python.exe" `
  -m src.auto_paifu `
  "<영상 파일 경로>\2022 KML Final 1차전.mp4" `
  --output outputs/week4_auto/paifu_draft.json
```

동일 영상에서 개선 전후의 미확인 패·백판 예측·평균 신뢰도를 재현하려면
다음 진단 명령을 사용합니다. 이 수치는 정답 라벨 기반 정확도가 아니라
자동 인식 범위와 안정성을 보는 보조 지표입니다.

```powershell
& "$env:LOCALAPPDATA\s_food_vision\week4-venv\Scripts\python.exe" `
  -m src.recognition_benchmark `
  "outputs/week4_auto/kml_east1_0honba_03m40s-10m00s.mp4" `
  --timestamp-offset-ms 220000 `
  --baseline-json outputs/week4_auto/paifu_draft_with_discards.json
```

### 테스트 실행

```powershell
& "$env:LOCALAPPDATA\s_food_vision\week4-venv\Scripts\python.exe" -m pytest -v
```

Depth Map 및 3D 좌표 배열 생성 함수, 3주차 평가 지표, 4주차 영상 분할,
변화 검출, 템플릿 인식, 패보 이벤트 변환을 검증합니다.

## Unit Test

테스트 파일은 `tests/test_depth_processing.py`, `tests/test_week3_evaluation.py`,
`tests/test_auto_paifu.py`, `tests/test_week4_paifu.py`입니다.

- 1~2주차 Depth Map: 3개
- 3주차 평가 도우미: 2개
- 4주차 자동 인식·개별 YOLO 검출: 17개
- 4주차 영상·편집·내보내기: 13개

- `test_generate_depth_map`
  - `100x100x3` NumPy 이미지를 입력합니다.
  - 반환값이 `np.ndarray`인지 확인합니다.
  - 반환 이미지 크기가 입력 이미지와 같은지 확인합니다.
- `test_generate_depth_map_none`
  - `generate_depth_map(None)` 호출 시 `ValueError`가 발생하는지 확인합니다.
- `test_generate_point_cloud`
  - `100x100x3` NumPy 이미지를 입력합니다.
  - 반환값이 `np.ndarray`인지 확인합니다.
  - 반환 배열 크기가 `(100, 100, 3)`인지 확인합니다.
- `test_metrics_to_dict`
  - Ultralytics 평가 객체에서 Precision, Recall, mAP 지표를 추출하는지 확인합니다.
- `test_compare_metrics_calculates_deltas`
  - baseline과 미세조정 모델 사이의 지표 변화를 계산하는지 확인합니다.

현재 확인된 테스트 결과: 4주차 30개를 포함해 총 35개 테스트 통과

개별 타일 검출 모델의 혼합 검증셋 결과는 `mAP50=0.969`,
`mAP50-95=0.750`입니다. 실제 영상의 동일 20개 시점·80개 손패에서는
73개 관측(91.3%)이 13장 또는 14장 범위로 검출됐습니다. 이 값은 타일
종류 정답률이 아니라 개별 박스 검출 범위 지표이며, 손 가림이 있는 배패
시작과 화료 직전 장면은 계속 검수 대상으로 남깁니다.

YOLO 패 컷 990장에 실제 분류를 적용했을 때 `?`는 69장(7.0%)으로 기존
고정 컷의 93/1,092장(8.5%)보다 줄었고, 백판 `P` 편향은 97건에서 3건으로
감소했습니다. 반면 검출 실패 자리 채움까지 포함한 `?`는 126/1,047장이고
평균 신뢰도도 `0.1236`으로 기존 `0.1463`보다 낮습니다. 따라서 이 결과는
정답률 향상을 증명하지 않으며, 다음 단계는 실제 패 박스에 정답 종류를
붙인 검증셋과 분류기 미세조정입니다.

## 시각적 결과

### 1주차 전처리 결과

![Resize result](outputs/preprocessing/01_resized.jpg)

![Gray normalized result](outputs/preprocessing/02_gray_normalized.jpg)

![Rotated color result](outputs/preprocessing/05_rotated_color.jpg)

### 2주차 Before & After

![Before](data/sample.jpg)

![Depth Map](outputs/virtual_depth/depth_map.jpg)

### 2주차 Grayscale 기반 3D 점 그래프

![Sample point cloud](outputs/virtual_depth/sample_point_cloud.png)

### RealSense 실제 Depth 결과

![RealSense color](outputs/realsense_depth/realsense_color.jpg)

![RealSense gray depth](outputs/realsense_depth/realsense_depth_gray.jpg)

![RealSense point cloud](outputs/realsense_depth/realsense_point_cloud.png)

### 3주차 YOLOv8 객체 탐지 결과

![Object detection result](outputs/object_detection/sample_detected.jpg)

### 3주차 모델 평가 결과

![YOLO metric comparison](outputs/week3_evaluation/metrics_comparison.png)

![YOLO PR curve](outputs/week3_evaluation/BoxPR_curve.png)

## 구현상의 한계

- `src/depth_processing.py`의 Depth Map은 실제 깊이 추정 결과가 아니라 밝기 기반 시각화입니다.
- 실제 깊이 추정을 위해서는 스테레오 카메라, Depth Sensor 또는 단안 깊이 추정 모델이 필요합니다.
- 가상 포인트 클라우드는 X, Y, 밝기 기반 Z값으로 구성된 기초 실습 형태입니다.
- RealSense 결과는 촬영 환경, 물체 재질, 반사, 거리, 카메라 각도에 영향을 받습니다.
- YOLOv8 학습은 COCO8 예제 데이터셋 기반입니다. 데이터 수가 적고 식품 전용 데이터셋이 아니므로 실제 냉장고 식품 인식 성능을 대표하지 않습니다.
- 4주차 자동 모델은 게임 화면 이미지로 학습되어 실제 물리 패 방송에서는
  7패턴 앙상블과 시간축 합의를 사용해도 손 가림이나 다른 방송 구도에서
  신뢰도가 낮을 수 있습니다. 손패는 전체 플레이어 화면의 YOLO 박스로
  검출하지만, 2×2 화면 분할과 버림패 변화 ROI는 다른 방송 구도에서 다시
  설정해야 합니다. 모든 자동 이벤트는 `review_required=true`로 저장됩니다.
- 현재 JSON은 수정 가능한 중간 표현입니다. 도라 표시패, 정확한 배패,
  부·판과 점수 이동까지 검수되기 전에는 완전한 천봉 패보가 아닙니다.

## 향후 개선 방향

- 실제 Depth Estimation 모델 적용
- Open3D를 이용한 포인트 클라우드 시각화
- 다양한 식품 이미지에 대한 테스트 확장
- 식품 전용 이미지/라벨 데이터셋 구축
- YOLO 학습 데이터 확대 및 테스트 케이스 보강
