"""Find objects on the belt.

A moving-belt texture is a poor target for background subtraction: the stripes
themselves move, so a motion model treats the belt as foreground. Detection
here looks for solid objects that differ from the belt.

Two masks are combined:

1. Saturation. Coloured parts stand out from a grey belt, and saturation
   stays high when the exposure changes a little.
2. Contrast after a morphological opening. The opening erases the thin belt
   stripes. What remains is compared with the belt's median grey level, so a
   grey part can still be found when colour is absent.

Touching blobs are split only when the distance transform has two or more
separated peaks. Two rectangles that fuse into one solid rectangle have a
single peak and are kept as one object. That limit is real: the outline no
longer contains a boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from trackflow.config import Geometry

SATURATION_MIN = 70
VALUE_MIN = 40
CONTRAST_THRESHOLD = 35
OPEN_KERNEL = 5


@dataclass
class Detection:
    centroid_x: float
    centroid_y: float
    bbox: tuple[int, int, int, int]
    area: float


@dataclass
class DetectionResult:
    detections: list[Detection]
    mask: np.ndarray


def detect_objects(frame: np.ndarray, geometry: Geometry) -> DetectionResult:
    image = prepare_frame(frame)
    if image.shape[1] != geometry.width or image.shape[0] != geometry.height:
        raise ValueError("frame size does not match the resolved geometry")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = cv2.inRange(
        hsv,
        np.array([0, SATURATION_MIN, VALUE_MIN], dtype=np.uint8),
        np.array([179, 255, 255], dtype=np.uint8),
    )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
    contrast = _contrast_mask(opened, geometry.belt)

    mask = cv2.bitwise_or(saturation, contrast)
    belt_mask = np.zeros(gray.shape, dtype=np.uint8)
    x1, y1, x2, y2 = geometry.belt
    belt_mask[y1:y2, x1:x2] = 255
    mask = cv2.bitwise_and(mask, belt_mask)

    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, small)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:50]

    detections: list[Detection] = []
    for contour in contours:
        for piece in _split_touching(contour):
            found = _from_contour(piece, geometry)
            if found is not None:
                detections.append(found)

    detections.sort(key=lambda item: item.centroid_x)
    return DetectionResult(detections=detections[:30], mask=mask)


def prepare_frame(frame: np.ndarray) -> np.ndarray:
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Frame is empty")
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Frame must be a BGR image")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frame)


def _contrast_mask(opened: np.ndarray, belt: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = belt
    region = opened[y1:y2, x1:x2]
    if region.size == 0:
        return np.zeros(opened.shape, dtype=np.uint8)
    median = int(round(float(np.median(region))))
    difference = cv2.absdiff(opened, np.full_like(opened, median))
    _, mask = cv2.threshold(difference, CONTRAST_THRESHOLD, 255, cv2.THRESH_BINARY)
    return mask


def _from_contour(contour: np.ndarray, geometry: Geometry) -> Detection | None:
    area = float(cv2.contourArea(contour))
    if area < geometry.min_area or area > geometry.max_area:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    if w < 8 and h > 4 * max(w, 1):
        return None
    if h < 8 and w > 4 * max(h, 1):
        return None
    moments = cv2.moments(contour)
    if moments["m00"] <= 0:
        return None
    centroid_x = float(moments["m10"] / moments["m00"])
    centroid_y = float(moments["m01"] / moments["m00"])
    return Detection(centroid_x, centroid_y, (int(x), int(y), int(w), int(h)), area)


def _split_touching(contour: np.ndarray) -> list[np.ndarray]:
    x, y, w, h = cv2.boundingRect(contour)
    if w < 24 or h < 24:
        return [contour]

    obj = np.zeros((h, w), dtype=np.uint8)
    local = contour.copy()
    local[:, 0, 0] -= x
    local[:, 0, 1] -= y
    cv2.drawContours(obj, [local], -1, 255, thickness=-1)

    dist = cv2.distanceTransform(obj, cv2.DIST_L2, 5)
    max_dist = float(dist.max())
    if max_dist < 4:
        return [contour]

    radius = int(max(7, min(21, round(max_dist))))
    if radius % 2 == 0:
        radius += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))
    dilated = cv2.dilate(dist, kernel)
    peaks = ((dist >= dilated - 1e-3) & (dist >= 0.5 * max_dist)).astype(np.uint8)
    count, labels = cv2.connectedComponents(peaks)
    peak_count = count - 1
    if peak_count < 2 or peak_count > 6:
        return [contour]

    peak_centroids = []
    for label_id in range(1, count):
        ys, xs = np.nonzero(labels == label_id)
        if len(xs) == 0:
            continue
        peak_centroids.append((float(xs.mean()), float(ys.mean())))
    if len(peak_centroids) < 2:
        return [contour]

    ys, xs = np.nonzero(obj)
    coords = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    peaks_xy = np.asarray(peak_centroids, dtype=np.float32)
    nearest = np.argmin(((coords[:, None, :] - peaks_xy[None, :, :]) ** 2).sum(axis=2), axis=1)

    pieces: list[np.ndarray] = []
    for index in range(len(peak_centroids)):
        component = np.zeros_like(obj)
        selected = nearest == index
        component[ys[selected], xs[selected]] = 255
        found, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for piece in found:
            if cv2.contourArea(piece) < 1:
                continue
            piece = piece.copy()
            piece[:, 0, 0] += x
            piece[:, 0, 1] += y
            pieces.append(piece)
    return pieces or [contour]
