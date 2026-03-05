from __future__ import annotations

import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from app.config import load_config
from app.event_logger import EventLogger
from app.logic import decide_lane_state
from app.main import VEHICLE_CLASS_IDS, draw_status_overlay
from app.roi import draw_center, draw_polygon, point_in_polygon


def _resolve_device(device: str) -> str:
    if device and device.lower() != "auto":
        return device
    return "0" if torch.cuda.is_available() else "cpu"


def _open_capture(source: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"입력 소스를 열 수 없습니다: {source}")
    return cap


def run_colab_experiment(
    source: str,
    env_path: str = ".env",
    output_video_path: str = "outputs/annotated.mp4",
    max_frames: int = 900,
) -> dict:
    config = load_config(env_path)
    device = _resolve_device(config.device)

    model = YOLO(config.yolo_model)
    cap = _open_capture(source)

    output_video = Path(output_video_path)
    output_video.parent.mkdir(parents=True, exist_ok=True)

    logger = EventLogger(config.log_csv_path)

    writer = None
    last_lane_state = None
    last_log_time = 0.0
    prev_time = time.time()
    frame_index = 0
    processed_frames = 0
    total_up = 0
    total_down = 0

    last_result = None

    while processed_frames < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_video), fourcc, 15.0, (frame.shape[1], frame.shape[0]))

        inference_frame = frame
        resize_ratio = 1.0
        if config.process_width > 0 and frame.shape[1] > config.process_width:
            resize_ratio = frame.shape[1] / float(config.process_width)
            resized_height = int(frame.shape[0] / resize_ratio)
            inference_frame = cv2.resize(frame, (config.process_width, resized_height), interpolation=cv2.INTER_LINEAR)

        should_infer = (frame_index % (config.frame_skip + 1) == 0) or (last_result is None)
        if should_infer:
            last_result = model.predict(
                inference_frame,
                conf=config.conf,
                iou=config.iou,
                classes=VEHICLE_CLASS_IDS,
                device=device,
                imgsz=config.imgsz,
                verbose=False,
            )
        results = last_result
        frame_index += 1

        up_count = 0
        down_count = 0

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls.item())
                if cls_id not in VEHICLE_CLASS_IDS:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                if resize_ratio != 1.0:
                    x1 *= resize_ratio
                    y1 *= resize_ratio
                    x2 *= resize_ratio
                    y2 *= resize_ratio

                center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                in_up = point_in_polygon(center, config.up_roi)
                in_down = point_in_polygon(center, config.down_roi)

                if in_up:
                    up_count += 1
                if in_down:
                    down_count += 1

                color = (0, 255, 0)
                if in_up:
                    color = (0, 165, 255)
                if in_down:
                    color = (255, 200, 0)
                if in_up and in_down:
                    color = (255, 0, 255)

                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                draw_center(frame, center, color=color)

                class_name = model.names.get(cls_id, str(cls_id))
                cv2.putText(
                    frame,
                    class_name,
                    (int(x1), max(18, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

        decision = decide_lane_state(up_count, down_count, config.up_threshold, config.down_threshold)
        draw_polygon(frame, config.up_roi, color=(0, 165, 255), label="UP ROI")
        draw_polygon(frame, config.down_roi, color=(255, 200, 0), label="DOWN ROI")

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        draw_status_overlay(
            frame,
            up_count=up_count,
            down_count=down_count,
            up_threshold=config.up_threshold,
            down_threshold=config.down_threshold,
            lane_state=decision.lane_state,
            fps=fps if config.show_fps else 0.0,
        )

        should_log = False
        if decision.lane_state != last_lane_state:
            should_log = True
            last_lane_state = decision.lane_state
        if now - last_log_time >= 1.0:
            should_log = True

        if should_log:
            logger.write(
                up_count=up_count,
                down_count=down_count,
                up_congested=decision.up_congested,
                down_congested=decision.down_congested,
                lane_state=decision.lane_state,
            )
            last_log_time = now

        writer.write(frame)
        processed_frames += 1
        total_up += up_count
        total_down += down_count

    cap.release()
    if writer is not None:
        writer.release()

    avg_up = total_up / processed_frames if processed_frames else 0.0
    avg_down = total_down / processed_frames if processed_frames else 0.0

    return {
        "processed_frames": processed_frames,
        "avg_up_count": round(avg_up, 2),
        "avg_down_count": round(avg_down, 2),
        "output_video_path": str(output_video),
        "log_csv_path": config.log_csv_path,
        "device": device,
    }
