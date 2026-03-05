# UTIC CCTV + YOLOv8 가변차로 데모 (MVP)

실시간 CCTV 영상에서 차량(car/bus/truck) 객체를 탐지하고, ROI 다각형 내 차량 수 임계치로 혼잡도를 판단하여 가변차로 개폐 상태를 OpenCV 화면에 오버레이합니다.

## 핵심 기능
- UTIC API에서 CCTV 스트림 URL 조회 (실패 시 `STREAM_URL` 수동 지정)
- YOLOv8n 기반 차량 탐지 (`car`, `bus`, `truck`)
- 프레임 기준 ROI 카운팅 (바운딩박스 중심점 포함 여부)
- 규칙 기반 가변차로 상태 판정
- `cv2.imshow()` 실시간 오버레이
- CSV 로그 저장 (`logs/events.csv`)
- GPU 가능 시 사용, 문제 시 CPU 폴백

## 1) 환경 준비
### A. WSL에서 가상환경 없이 실행 (가능)
```bash
pip install -r requirements.txt
```

### B. (권장) 가상환경 사용
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

`.env.example` 복사 후 `.env` 생성:
```bash
cp .env.example .env
```

필수/권장 설정:
- `STREAM_URL`: 직접 CCTV 스트림 URL을 넣으면 가장 안정적
- `UTIC_API_URL`: 제공받은 UTIC API URL
- `UP_THRESHOLD`, `DOWN_THRESHOLD`: 혼잡 임계치
- `DEVICE`: GPU 없으면 `cpu` 권장
- `FRAME_SKIP`, `PROCESS_WIDTH`, `IMGSZ`: CPU 성능 튜닝용

## 2) 실행
```bash
python -m app.main --env .env
```

종료: `q` 또는 `ESC`

## 3) ROI 조정
현재 ROI는 기본적으로 `app/config.py`의 `DEFAULT_UP_ROI`, `DEFAULT_DOWN_ROI`를 사용합니다.

코드 수정 없이 사용하려면:
1. `config/roi.sample.json`을 복사해 원하는 좌표로 수정
2. `.env`의 `ROI_CONFIG_PATH=config/roi.sample.json` 설정

JSON 형식:
```json
{
	"up_roi": [[x1, y1], [x2, y2], [x3, y3]],
	"down_roi": [[x1, y1], [x2, y2], [x3, y3]]
}
```

## 4) Docker
Docker에서는 기본적으로 `HEADLESS=true`로 실행하는 것을 권장합니다.
(`cv2.imshow()` GUI는 컨테이너에서 별도 X11 설정이 필요)

```bash
docker build -t utic-yolo-demo .
docker run --rm --env-file .env -v $(pwd)/logs:/app/logs utic-yolo-demo
```

`.env` 예시:
```dotenv
HEADLESS=true
```

## 5) 참고
- UTIC API 응답 형식이 환경마다 다를 수 있어 파서는 JSON/XML/텍스트를 유연하게 처리합니다.
- 스트림 선택 실패 시 `.env`의 `STREAM_URL` 직접 지정이 가장 빠른 데모 경로입니다.

## 6) CPU-only 권장값 (데모 안정화)
```dotenv
DEVICE=cpu
IMGSZ=640
FRAME_SKIP=1
PROCESS_WIDTH=960
COUNT_SMOOTH_WINDOW=5
STATE_CONFIRM_FRAMES=4
LOG_INTERVAL_SEC=1.0
UP_THRESHOLD=8
UP_OFF_THRESHOLD=6
DOWN_THRESHOLD=8
DOWN_OFF_THRESHOLD=6
```

더 느리면 아래처럼 낮춰서 사용:
```dotenv
IMGSZ=512
FRAME_SKIP=2
PROCESS_WIDTH=800
```

## 7) Colab 실험
- 노트북 파일: [notebooks/colab_experiment.ipynb](notebooks/colab_experiment.ipynb)
- 코랩에서는 `cv2.imshow()` 대신 결과 영상을 저장/재생하는 방식으로 실험합니다.
- 실행 모듈: [app/colab_experiment.py](app/colab_experiment.py)

권장 순서:
1. 노트북 업로드 후 패키지 설치
2. `.env` 생성 (`HEADLESS=true`)
3. 영상 업로드(mp4) 또는 URL 지정
4. `run_colab_experiment(...)` 실행
5. `outputs/annotated.mp4`, `logs/events.csv` 확인

## 8) 교통 시뮬레이터 (4+4차로)
실제 CCTV 없이도 상행/하행 교통 흐름과 정체를 시연할 수 있는 실시간 시뮬레이터입니다.

실행:
```bash
python -m app.simulator_main
```

키 조작:
- `1`: 상행 정체 토글
- `2`: 하행 정체 토글
- `3`: 양방향 정체
- `0`: 정상 복귀
- `q` 또는 `ESC`: 종료
