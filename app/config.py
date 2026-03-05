import os
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from dotenv import load_dotenv


Point = Tuple[int, int]
Polygon = List[Point]


@dataclass
class AppConfig:
    utic_api_url: str
    stream_url: str
    camera_id: str
    camera_name_keyword: str
    yolo_model: str
    device: str
    conf: float
    iou: float
    imgsz: int
    frame_skip: int
    process_width: int
    count_smooth_window: int
    state_confirm_frames: int
    log_interval_sec: float
    roi_config_path: str
    up_threshold: int
    down_threshold: int
    up_off_threshold: int
    down_off_threshold: int
    window_name: str
    show_fps: bool
    headless: bool
    log_csv_path: str
    up_roi: Polygon
    down_roi: Polygon


# 데모용 기본 ROI (1280x720 기준). 필요 시 main.py에서 프레임 크기에 맞게 조정 가능.
DEFAULT_UP_ROI: Polygon = [(120, 430), (560, 330), (960, 360), (1200, 520), (680, 690), (240, 650)]
DEFAULT_DOWN_ROI: Polygon = [(60, 250), (420, 180), (970, 210), (1210, 320), (760, 520), (180, 500)]


def _load_roi_from_json(roi_config_path: str) -> tuple[Polygon, Polygon]:
    if not roi_config_path:
        return DEFAULT_UP_ROI, DEFAULT_DOWN_ROI

    path = Path(roi_config_path)
    if not path.exists():
        return DEFAULT_UP_ROI, DEFAULT_DOWN_ROI

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return DEFAULT_UP_ROI, DEFAULT_DOWN_ROI

    def _to_polygon(key: str, fallback: Polygon) -> Polygon:
        raw = payload.get(key)
        if not isinstance(raw, list) or len(raw) < 3:
            return fallback

        points: Polygon = []
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                return fallback
            x, y = item
            try:
                points.append((int(x), int(y)))
            except Exception:
                return fallback
        return points

    up_roi = _to_polygon("up_roi", DEFAULT_UP_ROI)
    down_roi = _to_polygon("down_roi", DEFAULT_DOWN_ROI)
    return up_roi, down_roi


def _to_bool(value: str, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def load_config(env_path: str | None = None) -> AppConfig:
    if env_path and Path(env_path).exists():
        load_dotenv(env_path)
    else:
        load_dotenv()

    roi_config_path = os.getenv("ROI_CONFIG_PATH", "")
    up_roi, down_roi = _load_roi_from_json(roi_config_path)

    return AppConfig(
        utic_api_url=os.getenv("UTIC_API_URL", ""),
        stream_url=os.getenv("STREAM_URL", ""),
        camera_id=os.getenv("CAMERA_ID", ""),
        camera_name_keyword=os.getenv("CAMERA_NAME_KEYWORD", ""),
        yolo_model=os.getenv("YOLO_MODEL", "yolov8n.pt"),
        device=os.getenv("DEVICE", "auto"),
        conf=float(os.getenv("CONF", "0.3")),
        iou=float(os.getenv("IOU", "0.5")),
        imgsz=int(os.getenv("IMGSZ", "640")),
        frame_skip=max(0, int(os.getenv("FRAME_SKIP", "0"))),
        process_width=max(0, int(os.getenv("PROCESS_WIDTH", "0"))),
        count_smooth_window=max(1, int(os.getenv("COUNT_SMOOTH_WINDOW", "3"))),
        state_confirm_frames=max(1, int(os.getenv("STATE_CONFIRM_FRAMES", "3"))),
        log_interval_sec=max(0.2, float(os.getenv("LOG_INTERVAL_SEC", "1.0"))),
        roi_config_path=roi_config_path,
        up_threshold=int(os.getenv("UP_THRESHOLD", "8")),
        down_threshold=int(os.getenv("DOWN_THRESHOLD", "8")),
        up_off_threshold=max(0, int(os.getenv("UP_OFF_THRESHOLD", "6"))),
        down_off_threshold=max(0, int(os.getenv("DOWN_OFF_THRESHOLD", "6"))),
        window_name=os.getenv("WINDOW_NAME", "UTIC Variable Lane Demo"),
        show_fps=_to_bool(os.getenv("SHOW_FPS", "true"), default=True),
        headless=_to_bool(os.getenv("HEADLESS", "false"), default=False),
        log_csv_path=os.getenv("LOG_CSV_PATH", "logs/events.csv"),
        up_roi=up_roi,
        down_roi=down_roi,
    )
