from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from xml.etree import ElementTree as ET

import requests


@dataclass
class CameraStream:
    camera_id: str
    camera_name: str
    stream_url: str


URL_PATTERN = re.compile(r"(rtsp://\S+|https?://\S+\.m3u8\S*|https?://\S+)", re.IGNORECASE)


def _extract_stream_candidates_from_text(text: str) -> list[str]:
    matches = URL_PATTERN.findall(text)
    candidates = []
    for item in matches:
        cleaned = item.strip('"\'<>')
        if "utic.go.kr/guide" in cleaned:
            continue
        candidates.append(cleaned)
    return list(dict.fromkeys(candidates))


def _find_url_in_obj(obj: Any, current_id: str = "", current_name: str = "") -> list[CameraStream]:
    found: list[CameraStream] = []

    if isinstance(obj, dict):
        local_id = str(obj.get("id") or obj.get("cameraId") or obj.get("cctvId") or current_id)
        local_name = str(obj.get("name") or obj.get("cameraName") or obj.get("cctvName") or current_name)

        for key, value in obj.items():
            key_lower = str(key).lower()
            if isinstance(value, str) and ("url" in key_lower or "stream" in key_lower):
                for candidate in _extract_stream_candidates_from_text(value):
                    found.append(CameraStream(local_id, local_name, candidate))
            else:
                found.extend(_find_url_in_obj(value, local_id, local_name))

    elif isinstance(obj, list):
        for item in obj:
            found.extend(_find_url_in_obj(item, current_id, current_name))

    elif isinstance(obj, str):
        for candidate in _extract_stream_candidates_from_text(obj):
            found.append(CameraStream(current_id, current_name, candidate))

    return found


def _parse_xml_to_streams(text: str) -> list[CameraStream]:
    streams: list[CameraStream] = []
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return streams

    for elem in root.iter():
        tag = elem.tag.lower() if isinstance(elem.tag, str) else ""
        if "url" in tag or "stream" in tag:
            value = (elem.text or "").strip()
            if value:
                for candidate in _extract_stream_candidates_from_text(value):
                    parent = elem.getparent() if hasattr(elem, "getparent") else None
                    cam_id = ""
                    cam_name = ""
                    if parent is not None:
                        for child in parent:
                            child_tag = child.tag.lower() if isinstance(child.tag, str) else ""
                            if "id" in child_tag and not cam_id:
                                cam_id = (child.text or "").strip()
                            if ("name" in child_tag or "nm" in child_tag) and not cam_name:
                                cam_name = (child.text or "").strip()
                    streams.append(CameraStream(cam_id, cam_name, candidate))

    if not streams:
        for candidate in _extract_stream_candidates_from_text(text):
            streams.append(CameraStream("", "", candidate))

    # 중복 제거
    unique = {}
    for stream in streams:
        unique[stream.stream_url] = stream
    return list(unique.values())


def fetch_utic_streams(api_url: str, timeout_sec: int = 8) -> list[CameraStream]:
    response = requests.get(api_url, timeout=timeout_sec)
    response.raise_for_status()

    content_type = response.headers.get("content-type", "").lower()
    text = response.text

    streams: list[CameraStream] = []

    if "application/json" in content_type:
        payload = response.json()
        streams = _find_url_in_obj(payload)
    else:
        # JSON 문자열 가능성
        try:
            payload = json.loads(text)
            streams = _find_url_in_obj(payload)
        except json.JSONDecodeError:
            streams = _parse_xml_to_streams(text)

    if not streams:
        streams = [CameraStream("", "", url) for url in _extract_stream_candidates_from_text(text)]

    unique = {}
    for stream in streams:
        unique[stream.stream_url] = stream

    return list(unique.values())


def choose_stream(streams: list[CameraStream], camera_id: str = "", camera_name_keyword: str = "") -> CameraStream | None:
    if not streams:
        return None

    if camera_id:
        for stream in streams:
            if stream.camera_id and stream.camera_id == camera_id:
                return stream

    if camera_name_keyword:
        keyword = camera_name_keyword.lower()
        for stream in streams:
            if stream.camera_name and keyword in stream.camera_name.lower():
                return stream

    return streams[0]
