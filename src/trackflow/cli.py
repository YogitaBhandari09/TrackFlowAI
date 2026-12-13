"""Command-line interface for TrackFlowAI conveyor monitoring."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2

from trackflow.calibration import Scale, interactive_calibrate, save_calibration
from trackflow.config import Config
from trackflow.pipeline import MonitorPipeline, resolve_scale
from trackflow.synthetic import generate_demo_video
from trackflow.video_io import VideoError, VideoSource, VideoWriter
from trackflow.visualize import DashboardRenderer

logger = logging.getLogger("trackflow")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trackflow",
        description="TrackFlowAI — Real-time conveyor object counting and speed monitoring",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=str, help="Path to a recorded input video file")
    source.add_argument("--camera", type=int, help="Webcam device index (e.g. 0)")
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate (if missing) and run on the synthetic multi-scenario demo video",
    )

    parser.add_argument(
        "--regen-synthetic",
        action="store_true",
        help="Force regeneration of the synthetic demo video before running",
    )
    parser.add_argument("--output", type=str, default=None, help="Optional annotated MP4 output path")
    parser.add_argument("--no-display", action="store_true", help="Run headless without OpenCV GUI windows")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (useful for camera tests)")
    parser.add_argument("--line-x", type=int, default=None, help="Counting line X coordinate in pixels")
    parser.add_argument("--line-y", type=int, default=None, help="Counting line Y coordinate in pixels")
    parser.add_argument(
        "--direction",
        choices=("left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top"),
        default="left_to_right",
        help="Conveyor object travel direction",
    )
    parser.add_argument(
        "--belt-bounds",
        type=int,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        default=None,
        help="Explicit object detection ROI rectangle (x1 y1 x2 y2)",
    )
    parser.add_argument(
        "--belt-roi-bounds",
        type=int,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        default=None,
        help="Optional separate belt surface patch rectangle (x1 y1 x2 y2)",
    )
    parser.add_argument("--min-area", type=float, default=350.0, help="Min object area at 800x450")
    parser.add_argument("--max-area", type=float, default=45000.0, help="Max object area at 800x450")
    parser.add_argument("--pixels-per-meter", type=float, default=None, help="Calibration scale in px/m")
    parser.add_argument("--reference-px", type=float, default=None, help="Calibration reference span in pixels")
    parser.add_argument("--reference-cm", type=float, default=None, help="Calibration reference length in cm")
    parser.add_argument("--calibration-file", type=str, default=None, help="Path to calibration JSON file")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Interactively click 2 points on the first frame to calibrate real-world units",
    )
    parser.add_argument(
        "--save-calibration",
        type=str,
        default=None,
        help="Save calibration JSON to this path when calibrating",
    )
    parser.add_argument("--max-width", type=int, default=None, help="Resize frames wider than this width")
    parser.add_argument("--no-mask-inset", action="store_true", help="Hide foreground mask inset")
    parser.add_argument("--save-report", type=str, default=None, help="Write run summary JSON to this path")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    video_path = args.video
    camera_index = args.camera
    if args.synthetic or (video_path is None and camera_index is None):
        default_demo = Path("data/raw/conveyor_simulation.mp4")
        if args.regen_synthetic or not default_demo.exists():
            logger.info("Generating synthetic multi-scenario video at %s", default_demo)
            generate_demo_video(default_demo)
        video_path = str(default_demo)

    config = Config(
        counting_line_x=args.line_x,
        counting_line_y=args.line_y,
        direction=args.direction,
        belt_bounds=tuple(args.belt_bounds) if args.belt_bounds else None,
        belt_roi_bounds=tuple(args.belt_roi_bounds) if args.belt_roi_bounds else None,
        min_area=args.min_area,
        max_area=args.max_area,
        pixels_per_meter=args.pixels_per_meter,
        reference_px=args.reference_px,
        reference_cm=args.reference_cm,
        calibration_file=args.calibration_file,
        max_width=args.max_width,
        show_mask_inset=not args.no_mask_inset,
    )

    try:
        scale = resolve_scale(config)
        with VideoSource(path=video_path, camera_index=camera_index) as source:
            first_frame: tuple[bool, object, float] | None = None
            if args.calibrate:
                ok, frame0, ts0 = source.read()
                if not ok or frame0 is None:
                    raise VideoError("Could not read initial frame for calibration")
                scale, ref_px, ref_cm = interactive_calibrate(frame0)
                if args.save_calibration:
                    save_calibration(args.save_calibration, scale, ref_px, ref_cm)
                first_frame = (ok, frame0, ts0)

            pipeline = MonitorPipeline(config=config, scale=scale)
            renderer = DashboardRenderer()
            writer: VideoWriter | None = None

            try:
                while True:
                    if args.max_frames is not None and pipeline._frame_index >= args.max_frames:
                        break
                    if first_frame is not None:
                        ok, frame, timestamp = first_frame
                        first_frame = None
                    else:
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

                    if args.output is not None:
                        if writer is None:
                            h, w = annotated.shape[:2]
                            writer = VideoWriter(args.output, source.fps, (w, h))
                        writer.write(annotated)

                    if not args.no_display:
                        cv2.imshow("TrackFlowAI - Conveyor Monitoring", annotated)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            break
            finally:
                if writer is not None:
                    writer.release()
                if not args.no_display:
                    cv2.destroyAllWindows()

        summary = pipeline.summary()
        logger.info(
            "Completed: frames=%d, total_count=%d, reverse_events=%d, avg_fps=%.1f",
            summary.frames_processed,
            summary.total_count,
            summary.reverse_events,
            summary.avg_processing_fps,
        )
        if args.save_report:
            report_path = Path(args.save_report)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(
                    {
                        "frames_processed": summary.frames_processed,
                        "total_count": summary.total_count,
                        "reverse_events": summary.reverse_events,
                        "avg_processing_fps": round(summary.avg_processing_fps, 2),
                        "unique_tracks_seen": summary.unique_tracks_seen,
                        "avg_belt_speed_px_s": (
                            None
                            if summary.avg_belt_speed_px_s is None
                            else round(summary.avg_belt_speed_px_s, 2)
                        ),
                        "belt_status_counts": summary.belt_status_counts,
                        "pixels_per_meter": summary.pixels_per_meter,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    except (VideoError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
