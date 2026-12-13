"""Batch video analysis service powering the TrackFlowAI dashboard.

Strictly delegates detection, tracking, counting, object speed, belt speed,
and rendering to the existing TrackFlowAI pipeline modules without duplicating
any computer-vision algorithms.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from trackflow.calibration import Scale
from trackflow.config import Config
from trackflow.pipeline import FrameReport, MonitorPipeline, MonitorSummary, resolve_scale
from trackflow.video_io import VideoMetadata, VideoSource, VideoWriter, inspect_video
from trackflow.visualize import DashboardRenderer


@dataclass
class ObjectMetrics:
    """Aggregated telemetry for one confirmed tracked object."""

    object_id: int
    first_detection_time: float
    last_detection_time: float
    avg_speed_px_s: float | None
    max_speed_px_s: float | None
    last_speed_px_s: float | None
    counted: bool
    reverse_crossed: bool
    observations: int


@dataclass
class AnalysisResult:
    """Complete output of a dashboard video analysis run."""

    metadata: VideoMetadata
    summary: MonitorSummary
    processing_duration_sec: float
    annotated_video_path: Path
    report_json_path: Path
    codec_used: str
    avg_object_speed_px_s: float | None
    dominant_belt_status: str
    final_belt_status: str
    objects: list[ObjectMetrics]
    timeseries: list[dict[str, Any]]
    object_speed_series: list[dict[str, Any]]
    report_dict: dict[str, Any]


ProgressCallback = Callable[[int, int, FrameReport], None]


def render_roi_preview(frame: np.ndarray, config: Config) -> np.ndarray:
    """Draw the configured Belt ROI and counting line onto a preview frame."""
    work = frame.copy()
    if config.max_width is not None and work.shape[1] > config.max_width:
        ratio = config.max_width / float(work.shape[1])
        new_h = max(32, int(round(work.shape[0] * ratio)))
        work = cv2.resize(work, (config.max_width, new_h), interpolation=cv2.INTER_AREA)

    h, w = work.shape[:2]
    geom = config.resolve(w, h)

    bx1, by1, bx2, by2 = geom.belt
    cv2.rectangle(work, (bx1, by1), (bx2, by2), (45, 190, 220), 2)
    roi_text = (
        f"Detection + belt-speed ROI ({bx1},{by1})-({bx2},{by2})"
        if geom.belt_roi == geom.belt
        else f"Detection ROI ({bx1},{by1})-({bx2},{by2})"
    )
    cv2.putText(
        work,
        roi_text,
        (bx1 + 8, max(by1 + 20, 22)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (90, 225, 255),
        2,
        cv2.LINE_AA,
    )

    if geom.belt_roi != geom.belt:
        rx1, ry1, rx2, ry2 = geom.belt_roi
        cv2.rectangle(work, (rx1, ry1), (rx2, ry2), (110, 235, 160), 2)
        cv2.putText(
            work,
            f"Belt-speed ROI ({rx1},{ry1})-({rx2},{ry2})",
            (rx1 + 6, max(ry1 - 6, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (110, 235, 160),
            2,
            cv2.LINE_AA,
        )

    if geom.is_vertical:
        ly = geom.counting_line_y
        cv2.line(work, (bx1, ly), (bx2, ly), (0, 230, 255), 3)
        arrow = "v" if geom.direction == "top_to_bottom" else "^"
        cv2.putText(
            work,
            f"Count Line y={ly} {arrow}",
            (bx1 + 8, max(ly - 10, 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 230, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        lx = geom.counting_line_x
        cv2.line(work, (lx, by1), (lx, by2), (0, 230, 255), 3)
        arrow = "->" if geom.direction == "left_to_right" else "<-"
        cv2.putText(
            work,
            f"Count Line x={lx} {arrow}",
            (max(8, min(lx - 70, w - 180)), max(by1 - 10, 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 230, 255),
            2,
            cv2.LINE_AA,
        )
    return work


def run_video_analysis(
    video_path: str | Path,
    config: Config,
    output_video_path: str | Path,
    output_json_path: str | Path,
    scale: Scale | None = None,
    progress_callback: ProgressCallback | None = None,
) -> AnalysisResult:
    """Process `video_path` incrementally using `MonitorPipeline`, saving MP4 & JSON."""
    t_wall_start = time.perf_counter()
    metadata, _ = inspect_video(video_path)
    resolved_scale = scale if scale is not None else resolve_scale(config)

    pipeline = MonitorPipeline(config=config, scale=resolved_scale)
    renderer = DashboardRenderer()

    out_video = Path(output_video_path)
    out_json = Path(output_json_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    object_acc: dict[int, dict[str, Any]] = {}
    reverse_ids: set[int] = set()
    timeseries: list[dict[str, Any]] = []
    object_speed_series: list[dict[str, Any]] = []

    writer: VideoWriter | None = None
    codec_used = "mp4v"
    last_belt_status = "warming_up"

    with VideoSource(path=video_path) as source:
        total_frames = max(metadata.frame_count, source.frame_count)
        try:
            while True:
                ok, frame, timestamp = source.read()
                if not ok or frame is None:
                    break

                image, report = pipeline.process_frame(frame, timestamp)
                assert pipeline.geometry is not None
                annotated = renderer.render(
                    image,
                    report,
                    pipeline.geometry,
                    pipeline.scale,
                    config,
                )

                if writer is None:
                    ah, aw = annotated.shape[:2]
                    writer = VideoWriter(
                        out_video,
                        source.fps,
                        (aw, ah),
                        browser_friendly=True,
                    )
                    codec_used = writer.codec_used
                writer.write(annotated)

                last_belt_status = report.belt.status
                active_speeds: list[float] = []

                for track in report.tracks:
                    if not track.confirmed:
                        continue
                    oid = track.object_id
                    acc = object_acc.get(oid)
                    if acc is None:
                        acc = {
                            "first_t": timestamp,
                            "last_t": timestamp,
                            "avg_speed": None,
                            "max_speed": None,
                            "last_speed": None,
                            "counted": False,
                            "observations": 0,
                        }
                        object_acc[oid] = acc

                    acc["last_t"] = timestamp
                    if track.measured:
                        acc["observations"] += 1
                    if track.counted:
                        acc["counted"] = True

                    if track.speed.average_px_s is not None:
                        acc["avg_speed"] = track.speed.average_px_s
                    if track.speed.smoothed_px_s is not None:
                        spd = track.speed.smoothed_px_s
                        acc["last_speed"] = spd
                        if acc["max_speed"] is None or spd > acc["max_speed"]:
                            acc["max_speed"] = spd
                        if track.measured:
                            active_speeds.append(spd)
                            object_speed_series.append(
                                {
                                    "timestamp": round(timestamp, 3),
                                    "frame_index": report.frame_index,
                                    "object_id": f"ID {oid}",
                                    "object_num": oid,
                                    "speed_px_s": round(spd, 2),
                                    "speed_m_s": (
                                        None
                                        if resolved_scale is None
                                        else round(resolved_scale.to_meters_per_second(spd), 4)
                                    ),
                                }
                            )

                if report.reverse_events > len(reverse_ids):
                    for track in report.tracks:
                        if not track.counted:
                            continue
                        g = pipeline.geometry
                        if (
                            (g.direction == "left_to_right" and track.centroid_x < g.counting_line_x)
                            or (g.direction == "right_to_left" and track.centroid_x > g.counting_line_x)
                            or (g.direction == "top_to_bottom" and track.centroid_y < g.counting_line_y)
                            or (g.direction == "bottom_to_top" and track.centroid_y > g.counting_line_y)
                        ):
                            reverse_ids.add(track.object_id)

                mean_obj_spd = float(np.mean(active_speeds)) if active_speeds else None
                belt_spd = report.belt.speed_px_per_sec
                timeseries.append(
                    {
                        "timestamp": round(timestamp, 3),
                        "frame_index": report.frame_index,
                        "cumulative_count": report.total_count,
                        "belt_speed_px_s": None if belt_spd is None else round(belt_spd, 2),
                        "belt_speed_m_s": (
                            None
                            if belt_spd is None or resolved_scale is None
                            else round(resolved_scale.to_meters_per_second(belt_spd), 4)
                        ),
                        "belt_status": report.belt.status,
                        "belt_confidence": round(report.belt.response, 3),
                        "mean_object_speed_px_s": None if mean_obj_spd is None else round(mean_obj_spd, 2),
                        "mean_object_speed_m_s": (
                            None
                            if mean_obj_spd is None or resolved_scale is None
                            else round(resolved_scale.to_meters_per_second(mean_obj_spd), 4)
                        ),
                        "active_tracks": sum(1 for t in report.tracks if t.confirmed),
                        "detections": len(report.detections),
                        "candidate_crossings": report.candidate_crossings,
                        "rejected_crossings": report.rejected_crossings,
                        "pending_crossings": report.pending_crossings,
                        "processing_fps": round(report.processing_fps, 2),
                    }
                )

                if progress_callback is not None:
                    progress_callback(report.frame_index + 1, total_frames, report)
        finally:
            if writer is not None:
                writer.release()

    processing_duration = time.perf_counter() - t_wall_start
    summary = pipeline.summary()

    # Exact duration fallback if container metadata reported 0
    if metadata.duration_sec <= 0.0 and timeseries:
        metadata = VideoMetadata(
            filename=metadata.filename,
            width=metadata.width,
            height=metadata.height,
            fps=metadata.fps,
            frame_count=summary.frames_processed,
            duration_sec=float(timeseries[-1]["timestamp"]),
        )

    objects: list[ObjectMetrics] = []
    avg_obj_speeds: list[float] = []
    for oid in sorted(object_acc):
        acc = object_acc[oid]
        avg_spd = acc["avg_speed"]
        if avg_spd is not None:
            avg_obj_speeds.append(avg_spd)
        objects.append(
            ObjectMetrics(
                object_id=oid,
                first_detection_time=round(float(acc["first_t"]), 3),
                last_detection_time=round(float(acc["last_t"]), 3),
                avg_speed_px_s=None if avg_spd is None else round(float(avg_spd), 2),
                max_speed_px_s=None if acc["max_speed"] is None else round(float(acc["max_speed"]), 2),
                last_speed_px_s=None if acc["last_speed"] is None else round(float(acc["last_speed"]), 2),
                counted=bool(acc["counted"]),
                reverse_crossed=oid in reverse_ids,
                observations=int(acc["observations"]),
            )
        )

    avg_object_speed_px_s = float(np.mean(avg_obj_speeds)) if avg_obj_speeds else None

    operational_statuses = {
        k: v
        for k, v in summary.belt_status_counts.items()
        if k != "warming_up"
    }
    dominant_belt_status = (
        max(operational_statuses, key=lambda k: operational_statuses[k])
        if operational_statuses
        else last_belt_status
    )
    line_ratio = None
    if pipeline.geometry is not None:
        line_ratio = round(
            pipeline.geometry.counting_line_pos
            / (pipeline.geometry.height if pipeline.geometry.is_vertical else pipeline.geometry.width),
            4,
        )

    report_dict: dict[str, Any] = {
        "video_metadata": asdict(metadata),
        "calibration": {
            "calibrated": resolved_scale is not None,
            "pixels_per_meter": None if resolved_scale is None else round(resolved_scale.pixels_per_meter, 4),
            "unit": "m/s" if resolved_scale is not None else "px/s",
        },
        "configuration": {
            "line_ratio": line_ratio,
            "counting_line_axis": (
                "vertical" if pipeline.geometry is not None and pipeline.geometry.is_vertical else "horizontal"
            ),
            "counting_line_position": (
                None if pipeline.geometry is None else pipeline.geometry.counting_line_pos
            ),
            "counting_line_x": None if pipeline.geometry is None else pipeline.geometry.counting_line_x,
            "counting_line_y": None if pipeline.geometry is None else pipeline.geometry.counting_line_y,
            "detection_roi_bounds": None if pipeline.geometry is None else list(pipeline.geometry.belt),
            "belt_speed_roi_bounds": None if pipeline.geometry is None else list(pipeline.geometry.belt_roi),
            # Keep legacy keys available for reports produced by older dashboards.
            "belt_bounds": None if pipeline.geometry is None else list(pipeline.geometry.belt),
            "belt_roi_bounds": None if pipeline.geometry is None else list(pipeline.geometry.belt_roi),
            "direction": config.direction,
            "min_area": config.min_area,
            "max_area": config.max_area,
            "stripe_median_kernel": config.stripe_median_kernel,
            "max_width": config.max_width,
        },
        "summary": {
            "frames_processed": summary.frames_processed,
            "total_unique_objects_counted": summary.total_count,
            "reverse_events": summary.reverse_events,
            "unique_tracks_seen": summary.unique_tracks_seen,
            "total_detections": summary.total_detections,
            "unique_track_ids_seen": summary.unique_track_ids_seen,
            "active_tracks": summary.active_tracks,
            "peak_active_tracks": summary.peak_active_tracks,
            "candidate_crossings": summary.candidate_crossings,
            "confirmed_crossings": summary.total_count,
            "rejected_crossings": summary.rejected_crossings,
            "pending_crossings": summary.pending_crossings,
            "tracks_without_crossing": summary.tracks_without_crossing,
            "crossing_rejection_reasons": summary.crossing_rejection_reasons,
            "avg_object_speed_px_s": (
                None if avg_object_speed_px_s is None else round(avg_object_speed_px_s, 2)
            ),
            "avg_object_speed_m_s": (
                None
                if avg_object_speed_px_s is None or resolved_scale is None
                else round(resolved_scale.to_meters_per_second(avg_object_speed_px_s), 4)
            ),
            "avg_belt_speed_px_s": (
                None
                if summary.avg_belt_speed_px_s is None
                else round(summary.avg_belt_speed_px_s, 2)
            ),
            "avg_belt_speed_m_s": (
                None
                if summary.avg_belt_speed_px_s is None or resolved_scale is None
                else round(resolved_scale.to_meters_per_second(summary.avg_belt_speed_px_s), 4)
            ),
            "dominant_belt_status": dominant_belt_status,
            "final_belt_status": last_belt_status,
            "belt_status_counts": summary.belt_status_counts,
            "avg_processing_fps": round(summary.avg_processing_fps, 2),
            "processing_duration_sec": round(processing_duration, 2),
            "codec_used": codec_used,
        },
        "objects": [asdict(o) for o in objects],
        "timeseries": timeseries,
    }
    out_json.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")

    return AnalysisResult(
        metadata=metadata,
        summary=summary,
        processing_duration_sec=processing_duration,
        annotated_video_path=out_video,
        report_json_path=out_json,
        codec_used=codec_used,
        avg_object_speed_px_s=avg_object_speed_px_s,
        dominant_belt_status=dominant_belt_status,
        final_belt_status=last_belt_status,
        objects=objects,
        timeseries=timeseries,
        object_speed_series=object_speed_series,
        report_dict=report_dict,
    )


def compare_with_ground_truth(result: AnalysisResult, gt_path: str | Path) -> dict[str, Any]:
    """Compare an `AnalysisResult` against a synthetic ground-truth JSON file."""
    gt = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    gt_frames = gt.get("frames", [])
    belt_errs: list[float] = []
    gt_belt_speeds: list[float] = []

    for row in result.timeseries:
        idx = int(row["frame_index"])
        if idx >= len(gt_frames):
            continue
        gt_b = float(gt_frames[idx]["belt_speed_px_s"])
        gt_belt_speeds.append(gt_b)
        if row["belt_speed_px_s"] is not None and idx > 5:
            belt_errs.append(abs(float(row["belt_speed_px_s"]) - gt_b))

    return {
        "expected_total_count": int(gt.get("expected_total_count", 0)),
        "measured_total_count": result.summary.total_count,
        "count_exact_match": result.summary.total_count == int(gt.get("expected_total_count", 0)),
        "gt_avg_belt_speed_px_s": round(float(np.mean(gt_belt_speeds)), 2) if gt_belt_speeds else None,
        "measured_avg_belt_speed_px_s": (
            None
            if result.summary.avg_belt_speed_px_s is None
            else round(result.summary.avg_belt_speed_px_s, 2)
        ),
        "belt_mae_px_s": round(float(np.mean(belt_errs)), 2) if belt_errs else None,
        "belt_median_ae_px_s": round(float(np.median(belt_errs)), 2) if belt_errs else None,
    }
