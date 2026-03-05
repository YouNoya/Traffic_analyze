from typing import Iterable, Tuple

import cv2
import numpy as np


Point = Tuple[int, int]


def point_in_polygon(point: Point, polygon: Iterable[Point]) -> bool:
    poly = np.array(list(polygon), dtype=np.int32)
    return cv2.pointPolygonTest(poly, point, False) >= 0


def draw_polygon(frame, polygon: Iterable[Point], color=(0, 255, 255), thickness=2, label: str | None = None):
    poly = np.array(list(polygon), dtype=np.int32)
    cv2.polylines(frame, [poly], isClosed=True, color=color, thickness=thickness)
    if label:
        x, y = poly[0]
        cv2.putText(frame, label, (int(x), int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)


def draw_center(frame, center: Point, color=(255, 255, 0)):
    cv2.circle(frame, center, 4, color, -1)
