from __future__ import annotations

import argparse
import os
import time
from collections import deque
from datetime import datetime

import cv2
import torch
from ultralytics import YOLO

from app.config import AppConfig, load_config
from app.event_logger import EventLogger
from app.logic import CongestionHysteresis, LaneStateStabilizer, decide_lane_state_from_flags
from app.roi import draw_center, draw_polygon, point_in_polygon
from app.utic_client import choose_stream, fetch_utic_streams


VEHICLE_CLASS_IDS = [2, 5, 7]  # car, bus, truck (COCO)


def resolve_stream_url(config: AppConfig) -> str:
    if config.stream_url:
        return config.stream_url

    if not config.utic_api_url:
        raise ValueError("UTIC_API_URL 또는 STREAM_URL 중 하나는 설정되어야 합니다.")

    streams = fetch_utic_streams(config.utic_api_url)
    selected = choose_stream(streams, camera_id=config.camera_id, camera_name_keyword=config.camera_name_keyword)

    if not selected:
        raise RuntimeError("UTIC API에서 사용할 CCTV 스트림 URL을 찾지 못했습니다. STREAM_URL을 직접 지정해 주세요.")

    print(f"[INFO] Selected stream: id={selected.camera_id}, name={selected.camera_name}, url={selected.stream_url}")
    return selected.stream_url


def resolve_device(config: AppConfig) -> str:
    if config.device and config.device.lower() != "auto":
        return config.device
    return "0" if torch.cuda.is_available() else "cpu"


def open_capture_with_retry(stream_url: str, retry_sec: float = 2.0, max_try: int = 5) -> cv2.VideoCapture:
    for attempt in range(1, max_try + 1):
        cap = cv2.VideoCapture(stream_url)
        if cap.isOpened():
            return cap
        print(f"[WARN] capture open 실패 {attempt}/{max_try}, {retry_sec}s 후 재시도")
        time.sleep(retry_sec)
    raise RuntimeError("비디오 스트림을 열 수 없습니다.")


def draw_status_overlay(frame, up_count: int, down_count: int, up_threshold: int, down_threshold: int, lane_state: str, fps: float):
    up_text = f"UP ROI Count: {up_count} / Th={up_threshold}"
    down_text = f"DOWN ROI Count: {down_count} / Th={down_threshold}"

    up_color = (0, 0, 255) if up_count >= up_threshold else (0, 255, 0)
    down_color = (0, 0, 255) if down_count >= down_threshold else (0, 255, 0)

    cv2.putText(frame, up_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, up_color, 2)
    cv2.putText(frame, down_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.85, down_color, 2)

    lane_color = (0, 200, 255)
    if "상행 개방" in lane_state:
        lane_color = (0, 180, 255)
    elif "하행 개방" in lane_state:
        lane_color = (255, 180, 0)
    elif "닫힘" in lane_state:
        lane_color = (180, 180, 180)

    cv2.rectangle(frame, (14, 90), (760, 132), (40, 40, 40), -1)
    cv2.putText(frame, lane_state, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, lane_color, 2)

    if fps > 0:
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UTIC CCTV + YOLOv8 ROI 혼잡도/가변차로 데모")
    parser.add_argument("--env", default=None, help=".env 파일 경로")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.env)

    device = resolve_device(config)
    print(f"[INFO] Using device: {device}")

    model = YOLO(config.yolo_model)
    stream_url = resolve_stream_url(config)

    cap = open_capture_with_retry(stream_url)
    logger = EventLogger(config.log_csv_path)

    can_show_window = True
    if config.headless:
        can_show_window = False
    elif os.name != "nt" and not os.environ.get("DISPLAY"):
        can_show_window = False
        print("[WARN] DISPLAY 환경변수가 없어 HEADLESS 모드로 동작합니다.")

    if can_show_window:
        cv2.namedWindow(config.window_name, cv2.WINDOW_NORMAL)

    last_lane_state = None
    last_log_time = 0.0

    prev_time = time.time()
    fail_count = 0
    frame_index = 0
    last_result = None
    up_count_window = deque(maxlen=config.count_smooth_window)
    down_count_window = deque(maxlen=config.count_smooth_window)
    stabilizer = LaneStateStabilizer(confirm_frames=config.state_confirm_frames)
    hysteresis = CongestionHysteresis(
        up_on=config.up_threshold,
        down_on=config.down_threshold,
        up_off=config.up_off_threshold,
        down_off=config.down_off_threshold,
    )

    if config.frame_skip > 0:
        print(f"[INFO] FRAME_SKIP={config.frame_skip} (매 {config.frame_skip + 1}프레임마다 추론)")
    if config.process_width > 0:
        print(f"[INFO] PROCESS_WIDTH={config.process_width}px 로 리사이즈 후 추론")
    print(f"[INFO] YOLO imgsz={config.imgsz}")
    print(
        f"[INFO] Tuning: COUNT_SMOOTH_WINDOW={config.count_smooth_window}, "
        f"STATE_CONFIRM_FRAMES={config.state_confirm_frames}, LOG_INTERVAL_SEC={config.log_interval_sec}, "
        f"UP_ON/OFF={config.up_threshold}/{config.up_off_threshold}, "
        f"DOWN_ON/OFF={config.down_threshold}/{config.down_off_threshold}"
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                fail_count += 1
                if fail_count >= 15:
                    print("[WARN] 프레임 수신 실패 누적. 스트림 재연결 시도")
                    cap.release()
                    cap = open_capture_with_retry(stream_url, max_try=10)
                    fail_count = 0
                time.sleep(0.03)
                continue

            fail_count = 0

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

            up_count_window.append(up_count)
            down_count_window.append(down_count)

            smoothed_up_count = int(round(sum(up_count_window) / len(up_count_window)))
            smoothed_down_count = int(round(sum(down_count_window) / len(down_count_window)))

            up_congested, down_congested = hysteresis.update(smoothed_up_count, smoothed_down_count)
            raw_decision = decide_lane_state_from_flags(up_congested, down_congested)
            decision = stabilizer.update(raw_decision)

            draw_polygon(frame, config.up_roi, color=(0, 165, 255), label="UP ROI")
            draw_polygon(frame, config.down_roi, color=(255, 200, 0), label="DOWN ROI")

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            draw_status_overlay(
                frame,
                up_count=smoothed_up_count,
                down_count=smoothed_down_count,
                up_threshold=config.up_threshold,
                down_threshold=config.down_threshold,
                lane_state=decision.lane_state,
                fps=fps if config.show_fps else 0.0,
            )

            # 로그: 상태 변경 시 즉시 + 1초 주기
            should_log = False
            if decision.lane_state != last_lane_state:
                should_log = True
                last_lane_state = decision.lane_state
            if now - last_log_time >= config.log_interval_sec:
                should_log = True

            if should_log:
                logger.write(
                    up_count=smoothed_up_count,
                    down_count=smoothed_down_count,
                    up_congested=decision.up_congested,
                    down_congested=decision.down_congested,
                    lane_state=decision.lane_state,
                )
                last_log_time = now

            cv2.putText(
                frame,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            if can_show_window:
                cv2.imshow(config.window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
            else:
                # headless 모드에서는 키 입력이 없으므로 과부하 방지용 짧은 슬립
                time.sleep(0.001)
    except KeyboardInterrupt:
        print("[INFO] 사용자 인터럽트로 종료합니다.")

    cap.release()
    if can_show_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
