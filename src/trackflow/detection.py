"""Classical computer-vision object detection on a textured conveyor belt.

Why classical segmentation instead of background subtraction (MOG2/KNN):
- A moving conveyor belt has moving surface texture/stripes, so pixel-level
  temporal background models classify the moving belt itself as foreground.
- Instead, each frame is segmented by combining:
  1. HSV saturation + value thresholding (robust to moderate exposure shifts
     for coloured objects).
  2. Illumination-compensated contrast against a smooth local belt background
     after a 7x7 median filter erases thin belt stripes/grooves (allowing
     achromatic grey/black/white objects to be detected while suppressing
     gradual lighting gradients and soft shadows).
  3. Distance-transform peak detection with saddle-depth validation and
     radius-normalized partitioning to separate touching objects of varying
     sizes without over-splitting single elongated objects.

Limitation:
- If two identically coloured objects align flush side-by-side with zero edge
  indentation (no neck in the foreground silhouette), their distance transform
  has a single flat ridge and they cannot be separated by silhouette alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from trackflow.config import Geometry

SATURATION_MIN = 65
VALUE_MIN = 35
CONTRAST_THRESHOLD = 30
COLORED_CONTRAST_THRESHOLD = 38
COLORED_CHROMA_MIN = 17.5
NEUTRAL_BELT_SAT_P40_MAX = 45.0
STRIPE_MEDIAN_KERNEL = 7


@dataclass
class Detection:
    """Single detected foreground object."""

    centroid_x: float
    centroid_y: float
    bbox: tuple[int, int, int, int]
    area: float


@dataclass
class DetectionResult:
    """Detections and binary foreground mask for one frame."""

    detections: list[Detection]
    mask: np.ndarray


def detect_objects(frame: np.ndarray, geometry: Geometry) -> DetectionResult:
    """Detect solid objects inside `geometry.belt`."""
    image = prepare_frame(frame)
    if image.shape[1] != geometry.width or image.shape[0] != geometry.height:
        raise ValueError("frame size does not match the resolved geometry")

    x1, y1, x2, y2 = geometry.belt
    roi_mask = compute_roi_foreground_mask(
        image,
        (x1, y1, x2, y2),
        median_kernel=geometry.stripe_median_kernel,
    )

    mask = np.zeros((geometry.height, geometry.width), dtype=np.uint8)
    mask[y1:y2, x1:x2] = roi_mask

    contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:50]

    detections: list[Detection] = []
    for contour in contours:
        shifted = contour.copy()
        shifted[:, 0, 0] += x1
        shifted[:, 0, 1] += y1
        for piece in _split_touching(shifted):
            found = _from_contour(piece, geometry)
            if found is not None:
                detections.append(found)

    detections.sort(key=lambda item: item.centroid_x)
    return DetectionResult(detections=detections[:30], mask=mask)


def compute_roi_foreground_mask(
    frame: np.ndarray,
    rect: tuple[int, int, int, int],
    median_kernel: int = STRIPE_MEDIAN_KERNEL,
) -> np.ndarray:
    """Segment foreground pixels inside `rect` for both neutral and colored belts."""
    x1, y1, x2, y2 = rect
    roi_bgr = frame[y1:y2, x1:x2]
    smooth_bgr = cv2.medianBlur(roi_bgr, median_kernel)
    hsv_sm = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2HSV)
    s_sm, v_sm = hsv_sm[:, :, 1], hsv_sm[:, :, 2]
    cand = v_sm >= VALUE_MIN
    bg_sat_p40 = float(np.percentile(s_sm[cand], 40)) if np.any(cand) else 0.0

    if bg_sat_p40 < NEUTRAL_BELT_SAT_P40_MAX:
        # Classic achromatic-belt path: preserve exact sensitivity on grey/neutral belts.
        hsv_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        chroma_roi = cv2.inRange(
            hsv_roi,
            np.array([0, SATURATION_MIN, VALUE_MIN], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        )
        # Reuse the smoothed image's luminance rather than filtering the full ROI twice.
        l_src = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2GRAY)
        contrast_thresh = CONTRAST_THRESHOLD
    else:
        # Colored-belt path: measure LAB chromaticity distance from ROI background mode.
        lab = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2LAB)
        l_src, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
        bg_cand = cand & (s_sm <= bg_sat_p40)
        if not np.any(bg_cand):
            bg_cand = np.ones_like(v_sm, dtype=bool)
        a_ref = float(np.median(a_ch[bg_cand]))
        b_ref = float(np.median(b_ch[bg_cand]))
        chroma_dist = np.hypot(a_ch.astype(np.float32) - a_ref, b_ch.astype(np.float32) - b_ref)
        chroma_roi = ((chroma_dist >= COLORED_CHROMA_MIN) & (v_sm >= 28)).astype(np.uint8) * 255
        contrast_thresh = COLORED_CONTRAST_THRESHOLD

    contrast_roi = _local_contrast_mask_roi(l_src, chroma_roi, threshold=contrast_thresh)
    roi_mask = cv2.bitwise_or(chroma_roi, contrast_roi)
    rh, rw = roi_mask.shape
    inset = 3 if rw > 24 and rh > 24 else 0
    if inset > 0:
        roi_mask[:inset, :] = 0
        roi_mask[-inset:, :] = 0
        roi_mask[:, :inset] = 0
        roi_mask[:, -inset:] = 0

    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, small)
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, small)
    return roi_mask


def prepare_frame(frame: np.ndarray) -> np.ndarray:
    """Validate and normalize an input image to contiguous uint8 BGR."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Frame is empty")
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Frame must be a BGR image")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frame)


def _local_contrast_mask_roi(
    stripe_free_roi: np.ndarray,
    sat_roi: np.ndarray,
    threshold: int = CONTRAST_THRESHOLD,
) -> np.ndarray:
    """Detect achromatic and high-contrast objects inside the belt ROI."""
    rh, rw = stripe_free_roi.shape
    if rh == 0 or rw == 0:
        return np.zeros_like(stripe_free_roi)

    sat_bool = sat_roi > 0
    neutral_pixels = stripe_free_roi[~sat_bool]
    belt_median = int(
        round(float(np.median(neutral_pixels if neutral_pixels.size > 0 else stripe_free_roi)))
    )

    bg_seed = stripe_free_roi.copy()
    if np.any(sat_bool):
        bg_seed[sat_bool] = belt_median

    # Estimate smooth local illumination on an 8x downsampled grid using median
    # filtering so solid objects (<50% of kernel) never bleed halos into `local_bg`,
    # while smooth lighting gradients and wide shadow bands are tracked cleanly.
    ds_w = max(12, rw // 8)
    ds_h = max(12, rh // 8)
    small = cv2.resize(bg_seed, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    ksize = max(11, min(21, (min(ds_h, ds_w) // 2) | 1))
    if ksize % 2 == 0:
        ksize += 1
    small_med = cv2.medianBlur(small, ksize)
    small_bg = cv2.GaussianBlur(small_med, (5, 5), 0)
    local_bg = cv2.resize(small_bg, (rw, rh), interpolation=cv2.INTER_LINEAR)

    diff_local = cv2.absdiff(stripe_free_roi, local_bg)
    _, region_mask = cv2.threshold(diff_local, threshold, 255, cv2.THRESH_BINARY)
    return region_mask


def _from_contour(contour: np.ndarray, geometry: Geometry) -> Detection | None:
    area = float(cv2.contourArea(contour))
    if area < geometry.min_area or area > geometry.max_area:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    if w > 4.5 * max(h, 1) or h > 4.5 * max(w, 1):
        return None
    moments = cv2.moments(contour)
    if moments["m00"] <= 0:
        return None
    centroid_x = float(moments["m10"] / moments["m00"])
    centroid_y = float(moments["m01"] / moments["m00"])
    return Detection(centroid_x, centroid_y, (int(x), int(y), int(w), int(h)), area)


def _split_touching(contour: np.ndarray) -> list[np.ndarray]:
    """Split touching objects using distance-transform peaks with saddle validation."""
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
    if max_dist < 5.0:
        return [contour]

    radius = int(max(7, min(17, round(0.55 * max_dist))))
    if radius % 2 == 0:
        radius += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))
    dilated = cv2.dilate(dist, kernel)
    min_peak_dist = max(5.5, 0.30 * max_dist)
    peaks = ((dist >= dilated - 1e-3) & (dist >= min_peak_dist)).astype(np.uint8)
    count, labels = cv2.connectedComponents(peaks)
    if count - 1 < 2 or count - 1 > 6:
        return [contour]

    raw_peaks: list[tuple[float, float, float]] = []
    for label_id in range(1, count):
        ys, xs = np.nonzero(labels == label_id)
        if len(xs) == 0:
            continue
        px = float(xs.mean())
        py = float(ys.mean())
        pr = float(dist[int(round(py)), int(round(px))])
        raw_peaks.append((px, py, max(pr, 1.0)))

    validated = _merge_unseparated_peaks(raw_peaks, dist)
    if len(validated) < 2:
        return [contour]

    ys, xs = np.nonzero(obj)
    coords_x = xs.astype(np.float32)
    coords_y = ys.astype(np.float32)

    # Radius-normalized (Laguerre-like) assignment preserves true neck boundaries
    # even when a large object touches a smaller object.
    scores = []
    for px, py, pr in validated:
        norm_d2 = ((coords_x - px) ** 2 + (coords_y - py) ** 2) / (pr * pr)
        scores.append(norm_d2)
    nearest = np.argmin(np.stack(scores, axis=1), axis=1)

    pieces: list[np.ndarray] = []
    for index in range(len(validated)):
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


def _merge_unseparated_peaks(
    peaks: list[tuple[float, float, float]],
    dist: np.ndarray,
) -> list[tuple[float, float, float]]:
    """Keep only peaks separated by a genuine valley (neck) in the distance map."""
    if len(peaks) < 2:
        return peaks

    # Sort strongest peak first; keep a candidate only if it has a valley from all kept peaks.
    ordered = sorted(peaks, key=lambda p: p[2], reverse=True)
    kept: list[tuple[float, float, float]] = [ordered[0]]
    h, w = dist.shape

    for cand in ordered[1:]:
        cx, cy, cr = cand
        separated_from_all = True
        for kx, ky, kr in kept:
            if np.hypot(cx - kx, cy - ky) < 6.0:
                separated_from_all = False
                break
            ts = np.linspace(0.0, 1.0, 16)
            sx = np.clip(np.round(kx + ts * (cx - kx)).astype(int), 0, w - 1)
            sy = np.clip(np.round(ky + ts * (cy - ky)).astype(int), 0, h - 1)
            saddle = float(dist[sy, sx].min())
            if saddle > 0.74 * min(cr, kr):
                separated_from_all = False
                break
        if separated_from_all:
            kept.append(cand)
    return kept
