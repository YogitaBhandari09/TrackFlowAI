"""TrackFlowAI — Real-Time Conveyor Monitoring Web Dashboard (Streamlit).

Launch with:
    streamlit run dashboard.py
"""

from __future__ import annotations

import atexit
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from trackflow.analysis import (  # noqa: E402
    AnalysisResult,
    render_roi_preview,
    run_video_analysis,
)
from trackflow.calibration import Scale, format_speed  # noqa: E402
from trackflow.config import Config  # noqa: E402
from trackflow.video_io import VideoError, VideoMetadata, inspect_video  # noqa: E402

_DEFAULT_DEMO_PATH = Path("data/raw/conveyor_simulation.mp4")

_DARK_INDUSTRIAL_CSS = """
<style>
    .stApp {
        background-color: #0B1016;
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background-color: #101720;
        border-right: 1px solid #1E293B;
    }
    .tf-header {
        background: linear-gradient(90deg, #111A24 0%, #152230 100%);
        border: 1px solid #233042;
        border-left: 4px solid #22D3EE;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .tf-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        color: #F8FAFC;
        margin: 0;
    }
    .tf-subtitle {
        font-size: 0.9rem;
        color: #94A3B8;
        margin: 0.2rem 0 0 0;
    }
    .tf-card {
        background-color: #131B24;
        border: 1px solid #223042;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.6rem;
    }
    .tf-card-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .tf-card-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #F8FAFC;
        font-variant-numeric: tabular-nums;
    }
    .tf-card-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.2rem;
    }
    .tf-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.05em;
    }
    .tf-moving { background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid #10B981; }
    .tf-slowing { background: rgba(245, 158, 11, 0.16); color: #FBBF24; border: 1px solid #F59E0B; }
    .tf-stopped { background: rgba(239, 68, 68, 0.16); color: #F87171; border: 1px solid #EF4444; }
    .tf-unavailable { background: rgba(148, 163, 184, 0.16); color: #CBD5E1; border: 1px solid #64748B; }
</style>
"""


def _register_temp_cleanup(path_str: str) -> None:
    tracked = st.session_state.setdefault("_temp_dirs", set())
    tracked.add(path_str)


def _cleanup_all_session_temps() -> None:
    for d in list(st.session_state.get("_temp_dirs", [])):
        shutil.rmtree(d, ignore_errors=True)


def _cleanup_dir(path_str: str | None) -> None:
    if path_str:
        shutil.rmtree(path_str, ignore_errors=True)
        tracked = st.session_state.get("_temp_dirs")
        if tracked and path_str in tracked:
            tracked.discard(path_str)


@st.cache_data(show_spinner=False)
def _cached_inspect_video(path_str: str, size_bytes: int, mtime_ns: int) -> tuple[VideoMetadata, np.ndarray]:
    """Validate readability and cache metadata + first BGR frame."""
    del size_bytes, mtime_ns
    return inspect_video(path_str)


def _render_metric_card(label: str, value: str, sub: str = "", badge_status: str | None = None) -> None:
    badge_html = ""
    if badge_status is not None:
        cls = {
            "moving": "tf-moving",
            "slowing": "tf-slowing",
            "stopped": "tf-stopped",
        }.get(badge_status.lower(), "tf-unavailable")
        badge_html = f'<span class="tf-badge {cls}">{badge_status.upper()}</span>'
        value_html = badge_html
    else:
        value_html = f'<div class="tf-card-value">{value}</div>'

    sub_html = f'<div class="tf-card-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="tf-card">
            <div class="tf-card-label">{label}</div>
            {value_html}
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _persist_uploaded_video(uploaded_file: Any) -> Path:
    """Save Streamlit UploadedFile to disk only when its signature changes."""
    head = bytes(uploaded_file.getbuffer()[:65536])
    sig = f"{uploaded_file.name}:{uploaded_file.size}:{hashlib.sha256(head).hexdigest()[:12]}"

    if (
        st.session_state.get("upload_sig") == sig
        and st.session_state.get("upload_path")
        and Path(st.session_state["upload_path"]).is_file()
    ):
        return Path(st.session_state["upload_path"])

    _cleanup_dir(st.session_state.get("upload_dir"))
    tmp_dir = tempfile.mkdtemp(prefix="trackflow_upload_")
    _register_temp_cleanup(tmp_dir)
    atexit.register(lambda p=tmp_dir: shutil.rmtree(p, ignore_errors=True))

    safe_name = Path(uploaded_file.name).name
    dest = Path(tmp_dir) / safe_name
    with open(dest, "wb") as handle:
        handle.write(uploaded_file.getbuffer())

    st.session_state["upload_sig"] = sig
    st.session_state["upload_dir"] = tmp_dir
    st.session_state["upload_path"] = str(dest)
    return dest


def _build_charts(result: AnalysisResult, scale: Scale | None) -> None:
    ts_df = pd.DataFrame(result.timeseries)
    if ts_df.empty:
        st.info("No per-frame telemetry was recorded for this video.")
        return

    unit_label = "m/s" if scale is not None else "px/s"
    belt_col = "belt_speed_m_s" if scale is not None else "belt_speed_px_s"
    mean_obj_col = "mean_object_speed_m_s" if scale is not None else "mean_object_speed_px_s"
    obj_col = "speed_m_s" if scale is not None else "speed_px_s"

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Belt Speed Over Time (Independent)")
        belt_df = ts_df[["timestamp", belt_col, "belt_status", "belt_confidence"]].copy()
        valid_belt = belt_df.dropna(subset=[belt_col])
        if valid_belt.empty:
            st.warning(
                "Belt speed remained unavailable across the video (insufficient belt texture or low phase-correlation confidence)."
            )
        else:
            belt_chart = (
                alt.Chart(belt_df)
                .mark_line(color="#22D3EE", strokeWidth=2.2)
                .encode(
                    x=alt.X("timestamp:Q", title="Time (s)"),
                    y=alt.Y(f"{belt_col}:Q", title=f"Belt Speed ({unit_label})"),
                    tooltip=[
                        alt.Tooltip("timestamp:Q", title="Time (s)", format=".2f"),
                        alt.Tooltip(f"{belt_col}:Q", title=f"Speed ({unit_label})", format=".3f"),
                        alt.Tooltip("belt_status:N", title="State"),
                        alt.Tooltip("belt_confidence:Q", title="Confidence", format=".2f"),
                    ],
                )
                .properties(height=280)
                .configure_view(stroke="#233042")
                .configure_axis(gridColor="#1E293B", labelColor="#94A3B8", titleColor="#CBD5E1")
            )
            st.altair_chart(belt_chart, use_container_width=True)

    with col_right:
        st.subheader("Cumulative Object Count Over Time")
        count_chart = (
            alt.Chart(ts_df)
            .mark_area(
                interpolate="step-after",
                line={"color": "#34D399", "width": 2.2},
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(color="rgba(52, 211, 153, 0.35)", offset=0),
                        alt.GradientStop(color="rgba(52, 211, 153, 0.02)", offset=1),
                    ],
                    x1=1,
                    x2=1,
                    y1=0,
                    y2=1,
                ),
            )
            .encode(
                x=alt.X("timestamp:Q", title="Time (s)"),
                y=alt.Y("cumulative_count:Q", title="Total Count", axis=alt.Axis(tickMinStep=1)),
                tooltip=[
                    alt.Tooltip("timestamp:Q", title="Time (s)", format=".2f"),
                    alt.Tooltip("cumulative_count:Q", title="Total Count"),
                    alt.Tooltip("active_tracks:Q", title="Active Tracks"),
                ],
            )
            .properties(height=280)
            .configure_view(stroke="#233042")
            .configure_axis(gridColor="#1E293B", labelColor="#94A3B8", titleColor="#CBD5E1")
        )
        st.altair_chart(count_chart, use_container_width=True)

    st.subheader("Individual Object Speeds Over Time")
    obj_df = pd.DataFrame(result.object_speed_series)
    if obj_df.empty:
        mean_valid = ts_df.dropna(subset=[mean_obj_col])
        if mean_valid.empty:
            st.info("No individual object speed samples were measured.")
            return
        fallback_chart = (
            alt.Chart(mean_valid)
            .mark_line(color="#FBBF24", strokeWidth=2)
            .encode(
                x=alt.X("timestamp:Q", title="Time (s)"),
                y=alt.Y(f"{mean_obj_col}:Q", title=f"Mean Object Speed ({unit_label})"),
            )
            .properties(height=290)
        )
        st.altair_chart(fallback_chart, use_container_width=True)
    else:
        obj_chart = (
            alt.Chart(obj_df)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("timestamp:Q", title="Time (s)"),
                y=alt.Y(f"{obj_col}:Q", title=f"Object Speed ({unit_label})"),
                color=alt.Color("object_id:N", title="Track ID"),
                tooltip=[
                    alt.Tooltip("object_id:N", title="Object"),
                    alt.Tooltip("timestamp:Q", title="Time (s)", format=".2f"),
                    alt.Tooltip(f"{obj_col}:Q", title=f"Speed ({unit_label})", format=".3f"),
                ],
            )
            .properties(height=300)
            .configure_view(stroke="#233042")
            .configure_axis(gridColor="#1E293B", labelColor="#94A3B8", titleColor="#CBD5E1")
            .configure_legend(labelColor="#CBD5E1", titleColor="#CBD5E1")
        )
        st.altair_chart(obj_chart, use_container_width=True)


def _build_object_table(result: AnalysisResult, scale: Scale | None) -> None:
    st.subheader("Individual Tracked Objects")
    if not result.objects:
        st.info("No confirmed objects were tracked in this video.")
        return

    rows = []
    for obj in result.objects:
        status_text = "Counted" if obj.counted else "Not Counted"
        if obj.reverse_crossed:
            status_text += " (Reversed)"
        rows.append(
            {
                "Object ID": obj.object_id,
                "Average Speed": format_speed(obj.avg_speed_px_s, scale),
                "Maximum Speed": format_speed(obj.max_speed_px_s, scale),
                "First Detection Time (s)": round(obj.first_detection_time, 2),
                "Counting Status": status_text,
                "Measured Frames": obj.observations,
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="TrackFlowAI | Industrial Conveyor Monitor",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_DARK_INDUSTRIAL_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="tf-header">
            <p class="tf-title">TrackFlowAI — Industrial Conveyor Belt Monitoring</p>
            <p class="tf-subtitle">
                Classical Computer Vision Telemetry: Object Counting, Individual Object Speeds &amp; Independent Belt Motion
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.header("1. Video Input")
        uploaded = st.file_uploader(
            "Upload Conveyor Video",
            type=["mp4", "avi", "mov"],
            help="Supported formats: MP4, AVI, MOV",
        )

        use_demo = False
        if _DEFAULT_DEMO_PATH.is_file():
            use_demo = st.checkbox(
                "Use local synthetic demo video",
                value=uploaded is None,
                help=f"Loads {_DEFAULT_DEMO_PATH.as_posix()} through the same analysis pipeline.",
            )

        st.divider()
        st.header("2. Calibration Settings")
        enable_cal = st.checkbox("Enable physical unit calibration", value=False)
        scale: Scale | None = None
        ref_px: float | None = None
        ref_cm: float | None = None
        if enable_cal:
            ref_unit = st.radio("Reference unit", ["cm", "m"], horizontal=True)
            default_len = 10.0 if ref_unit == "cm" else 0.10
            ref_len = st.number_input(
                f"Known physical reference length ({ref_unit})",
                min_value=0.01,
                value=default_len,
                step=0.5 if ref_unit == "cm" else 0.05,
            )
            ref_px = float(
                st.number_input(
                    "Reference span in frame (pixels)",
                    min_value=1.0,
                    value=100.0,
                    step=5.0,
                )
            )
            ref_cm = float(ref_len * 100.0) if ref_unit == "m" else float(ref_len)
            scale = Scale.from_reference(ref_px, ref_cm)
            st.caption(f"Scale: {scale.pixels_per_cm:.2f} px/cm ({scale.pixels_per_meter:.1f} px/m)")
        else:
            st.caption("Uncalibrated mode: all speeds reported strictly in px/s.")

        st.divider()
        st.header("3. Analysis Configuration")
        line_pct = st.slider(
            "Counting line position (% width)",
            min_value=10.0,
            max_value=90.0,
            value=81.25,
            step=0.25,
        )
        direction = st.selectbox(
            "Conveyor travel direction",
            options=["left_to_right", "right_to_left"],
            format_func=lambda d: "Left → Right" if d == "left_to_right" else "Right → Left",
        )
        roi_mode = st.selectbox(
            "Belt region of interest (ROI)",
            options=["Default Conveyor Band", "Full Frame", "Custom ROI (%)"],
        )
        if roi_mode == "Default Conveyor Band":
            belt_ratio = Config.belt_ratio
        elif roi_mode == "Full Frame":
            belt_ratio = (0.0, 0.0, 1.0, 1.0)
        else:
            c1, c2 = st.columns(2)
            left_pct = c1.slider("Left %", 0, 80, 5)
            right_pct = c2.slider("Right %", 20, 100, 95)
            top_pct = c1.slider("Top %", 0, 80, 27)
            bottom_pct = c2.slider("Bottom %", 20, 100, 76)
            if right_pct <= left_pct + 5 or bottom_pct <= top_pct + 5:
                st.error("Custom ROI right/bottom must exceed left/top by at least 5%.")
                belt_ratio = Config.belt_ratio
            else:
                belt_ratio = (left_pct / 100.0, top_pct / 100.0, right_pct / 100.0, bottom_pct / 100.0)

        with st.expander("Detection Area Filter", expanded=False):
            min_area = float(st.number_input("Min object area (px² at 800×450)", min_value=50, max_value=20000, value=350, step=50))
            max_area = float(st.number_input("Max object area (px² at 800×450)", min_value=500, max_value=250000, value=45000, step=500))
            if max_area <= min_area:
                st.error("Max area must be greater than Min area.")
                max_area = min_area + 500.0

        st.divider()
        st.header("4. Processing Controls")
        max_width_choice = st.selectbox(
            "Max processing width",
            options=["Original", "960 px", "800 px", "640 px"],
            index=0,
            help="Downscale high-resolution (e.g., 1080p) uploads for faster CPU throughput.",
        )
        max_width = None if max_width_choice == "Original" else int(max_width_choice.split()[0])
        show_mask = st.checkbox("Show foreground mask inset", value=True)
        show_trails = st.checkbox("Show object motion trails", value=True)

        start_clicked = st.button("▶ Start Analysis", type="primary", use_container_width=True)

    # ---------------- RESOLVE ACTIVE VIDEO ----------------
    active_video_path: Path | None = None
    active_video_sig: str | None = None
    if uploaded is not None:
        active_video_path = _persist_uploaded_video(uploaded)
        active_video_sig = st.session_state["upload_sig"]
    elif use_demo and _DEFAULT_DEMO_PATH.is_file():
        stat = _DEFAULT_DEMO_PATH.stat()
        active_video_path = _DEFAULT_DEMO_PATH
        active_video_sig = f"demo:{stat.st_size}:{stat.st_mtime_ns}"

    if active_video_path is None:
        st.info("Upload an MP4, AVI, or MOV conveyor video in the sidebar to begin.")
        return

    # Validate video readability & load metadata
    try:
        vstat = active_video_path.stat()
        metadata, first_frame = _cached_inspect_video(
            str(active_video_path),
            vstat.st_size,
            vstat.st_mtime_ns,
        )
    except VideoError as exc:
        st.error(f"Uploaded video could not be read: {exc}")
        return

    config = Config(
        line_ratio=line_pct / 100.0,
        belt_ratio=belt_ratio,
        min_area=min_area,
        max_area=max_area,
        direction=direction,
        reference_px=ref_px,
        reference_cm=ref_cm,
        max_width=max_width,
        show_mask_inset=show_mask,
        show_trails=show_trails,
    )

    # ---------------- METADATA & PREVIEW ----------------
    st.subheader("Input Video & Configuration Preview")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        _render_metric_card("Filename", metadata.filename)
    with m2:
        _render_metric_card("Duration", f"{metadata.duration_sec:.2f} s", f"{metadata.frame_count} frames")
    with m3:
        _render_metric_card("Frame Rate", f"{metadata.fps:.2f} FPS")
    with m4:
        _render_metric_card("Resolution", f"{metadata.width} × {metadata.height}")

    prev_col1, prev_col2 = st.columns(2)
    with prev_col1:
        st.caption("Original Video")
        st.video(str(active_video_path))
    with prev_col2:
        st.caption("Configured Belt ROI & Counting Line Preview (Frame 0)")
        preview_bgr = render_roi_preview(first_frame, config)
        preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
        st.image(preview_rgb, use_container_width=True)

    # ---------------- RUN ANALYSIS ----------------
    run_sig = (
        active_video_sig,
        round(config.line_ratio, 4),
        config.belt_ratio,
        config.direction,
        config.min_area,
        config.max_area,
        config.max_width,
        config.show_mask_inset,
        config.show_trails,
        None if scale is None else round(scale.pixels_per_meter, 4),
    )

    if start_clicked:
        existing_res: AnalysisResult | None = st.session_state.get("analysis_result")
        if (
            st.session_state.get("analysis_sig") == run_sig
            and existing_res is not None
            and existing_res.annotated_video_path.is_file()
            and existing_res.report_json_path.is_file()
        ):
            st.info("Showing cached results for this exact video and configuration.")
        else:
            _cleanup_dir(st.session_state.get("output_dir"))
            out_dir = tempfile.mkdtemp(prefix="trackflow_out_")
            _register_temp_cleanup(out_dir)
            atexit.register(lambda p=out_dir: shutil.rmtree(p, ignore_errors=True))

            out_mp4 = Path(out_dir) / f"{Path(metadata.filename).stem}_annotated.mp4"
            out_json = Path(out_dir) / f"{Path(metadata.filename).stem}_report.json"

            progress_bar = st.progress(0.0, text="Initializing TrackFlowAI pipeline...")
            status_slot = st.empty()
            total_est = max(1, metadata.frame_count)

            def _on_progress(frame_num: int, total_f: int, rep: Any) -> None:
                denom = max(1, total_f)
                if frame_num == 1 or frame_num % 10 == 0 or frame_num >= denom:
                    frac = min(1.0, frame_num / denom)
                    belt_txt = format_speed(rep.belt.speed_px_per_sec, scale)
                    progress_bar.progress(
                        frac,
                        text=f"Processing frame {frame_num}/{denom} ({frac * 100:.0f}%)",
                    )
                    status_slot.caption(
                        f"Live telemetry — Count: {rep.total_count} | "
                        f"Belt: {belt_txt} [{rep.belt.status.upper()}] | "
                        f"Proc FPS: {rep.processing_fps:.1f}"
                    )

            try:
                result = run_video_analysis(
                    video_path=active_video_path,
                    config=config,
                    output_video_path=out_mp4,
                    output_json_path=out_json,
                    scale=scale,
                    progress_callback=_on_progress,
                )
            except (VideoError, ValueError, RuntimeError) as exc:
                progress_bar.empty()
                status_slot.empty()
                st.error(f"Analysis failed: {exc}")
                return

            progress_bar.progress(1.0, text="Analysis complete.")
            status_slot.empty()
            st.session_state["output_dir"] = out_dir
            st.session_state["analysis_result"] = result
            st.session_state["analysis_sig"] = run_sig
            st.session_state["analysis_scale"] = scale

    # ---------------- DISPLAY RESULTS ----------------
    result: AnalysisResult | None = st.session_state.get("analysis_result")
    result_scale: Scale | None = st.session_state.get("analysis_scale")
    if result is None:
        return

    if st.session_state.get("analysis_sig") != run_sig:
        st.warning("Configuration or video changed since the last run. Click **Start Analysis** to update results.")

    st.divider()
    st.header("Monitoring Telemetry & Results")

    unavail_frames = result.summary.belt_status_counts.get("unavailable", 0)
    if unavail_frames > 0:
        st.warning(
            f"Belt speed was marked UNAVAILABLE on {unavail_frames} of {result.summary.frames_processed} frames "
            "due to insufficient visible belt texture, heavy occlusion, or low correlation confidence."
        )

    # Row 1 KPI cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        rev_note = (
            f"Reverse crossings: {result.summary.reverse_events}"
            if result.summary.reverse_events > 0
            else "Each tracked ID counted once"
        )
        _render_metric_card(
            "Total Unique Objects Counted",
            str(result.summary.total_count),
            rev_note,
        )
    with k2:
        _render_metric_card(
            "Average Object Speed",
            format_speed(result.avg_object_speed_px_s, result_scale),
            f"{len(result.objects)} confirmed track(s)",
        )
    with k3:
        _render_metric_card(
            "Average Belt Speed",
            format_speed(result.summary.avg_belt_speed_px_s, result_scale),
            "Estimated independently from belt surface",
        )
    with k4:
        _render_metric_card(
            "Belt State (Dominant / Final)",
            "",
            f"Final frame: {result.final_belt_status.upper()}",
            badge_status=result.dominant_belt_status,
        )

    # Row 2 KPI cards
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        _render_metric_card("Processing FPS", f"{result.summary.avg_processing_fps:.1f} FPS")
    with p2:
        _render_metric_card("Video Duration", f"{result.metadata.duration_sec:.2f} s", f"{result.summary.frames_processed} frames processed")
    with p3:
        _render_metric_card("Processing Duration", f"{result.processing_duration_sec:.2f} s", f"Codec: {result.codec_used}")
    with p4:
        _render_metric_card(
            "Tracking Statistics",
            f"{result.summary.unique_tracks_seen} tracks",
            f"Counted: {sum(1 for o in result.objects if o.counted)} | Uncounted: {sum(1 for o in result.objects if not o.counted)}",
        )

    # Charts
    _build_charts(result, result_scale)

    # Individual Object Table
    _build_object_table(result, result_scale)

    # Processed Video & Downloads
    st.subheader("Annotated Output Video & Exports")
    if result.annotated_video_path.is_file():
        st.video(str(result.annotated_video_path))
    else:
        st.error("Annotated output video file is missing.")

    dl1, dl2 = st.columns(2)
    with dl1:
        if result.annotated_video_path.is_file():
            st.download_button(
                label="⬇ Download Annotated MP4",
                data=result.annotated_video_path.read_bytes(),
                file_name=result.annotated_video_path.name,
                mime="video/mp4",
                use_container_width=True,
            )
    with dl2:
        if result.report_json_path.is_file():
            st.download_button(
                label="⬇ Download JSON Report",
                data=result.report_json_path.read_bytes(),
                file_name=result.report_json_path.name,
                mime="application/json",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
