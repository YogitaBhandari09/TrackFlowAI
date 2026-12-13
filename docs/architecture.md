# TrackFlowAI — System Architecture

## 1. Package Layout

```text
TrackFlowAI/
├── main.py                      # Root CLI wrapper (runs trackflow.cli:main)
├── generate_video.py            # Generates synthetic multi-scenario video + ground truth JSON
├── pyproject.toml               # Package metadata, console entrypoint, pytest config
├── requirements.txt             # Runtime & test dependencies
├── src/trackflow/
│   ├── config.py                # Config & resolution-scaled Geometry dataclasses
│   ├── detection.py             # Classical HSV + local-contrast segmentation & touching split
│   ├── tracking.py              # Constant-velocity Kalman filter + Hungarian assignment
│   ├── counting.py              # Virtual counting line with hysteresis & reverse detection
│   ├── speed.py                 # Timestamped EMA + average object speed estimator
│   ├── belt.py                  # Independent phase-correlation belt speed & state estimator
│   ├── calibration.py           # Linear scale conversion, JSON I/O & 2-point interactive UI
│   ├── video_io.py              # Context-managed VideoSource (file/camera) & VideoWriter
│   ├── pipeline.py              # MonitorPipeline orchestrating all stages + telemetry
│   ├── visualize.py             # OpenCV HUD dashboard renderer
│   ├── synthetic.py             # Deterministic multi-scenario conveyor generator
│   └── cli.py                   # CLI argument parsing & execution loop
├── tests/                       # Pytest unit and end-to-end integration tests
├── data/raw/                    # Generated or recorded input videos
├── outputs/                     # Annotated output videos and JSON reports
└── docs/                        # Engineering documentation, action plan, testing, reflection
```

The Streamlit dashboard (`dashboard.py`) uses `streamlit-drawable-canvas` to draw normalized detection and optional belt-speed ROI rectangles over a video frame. These ratios are passed through `Config` to the existing analysis pipeline. The dashboard follows ROI selection → direction/line configuration → run; area limits, processing mode, mask inset, and trails remain in collapsed Advanced Settings.

The counting-line control is expressed along the selected travel direction within the detection ROI. `Config.resolve()` rejects lines outside that ROI or without enough downstream space for the hysteresis margin. Balanced mode uses 800 px and the 7× stripe filter; Quick mode uses 640 px and a 5× filter. Quick mode is an explicit speed/detail trade-off and may change detections and belt-speed precision.

## 2. Processing Pipeline (Per Frame)

1. **Frame Acquisition (`video_io.py`):**
   - Recorded files use `CAP_PROP_POS_MSEC` when strictly increasing, falling back to `frame_index / fps`.
   - Live cameras (`--camera`) use monotonic `time.perf_counter()` elapsed timestamps so variable webcam frame rates do not corrupt speed calculations.

2. **Object Detection (`detection.py`):**
   - Crops to `geometry.belt` before color conversion and filtering to cut CPU work roughly in half.
   - **Why not MOG2/KNN background subtraction?** Moving belt slats/texture move continuously, causing temporal pixel background models to classify the belt surface itself as foreground.
   - Combines:
     - **HSV saturation mask** (`S >= 65, V >= 35`) for coloured objects under exposure variation.
     - **Illumination-compensated contrast mask:** applies a configurable 7×7 (Balanced) or 5×5 (Quick) median filter to erase thin belt stripes/grooves, masks out saturated objects, estimates a smooth local belt illumination surface via an 8× downsampled median + 5×5 Gaussian blur (preventing bright/dark neutral objects from bleeding halos into the background estimate), and thresholds `absdiff >= 30`. On neutral belts, luminance is derived from the already-smoothed image instead of applying another full-ROI median filter.
   - Applies a 3 px belt-border inset to ignore frame rails, morphological open/close (`3×3` ellipse), and **touching-object separation**:
     - Computes Euclidean `distanceTransform`, detects local peaks (`dist >= max(5.5, 0.30 * max_dist)`), validates genuine valleys/necks between peaks (`saddle <= 0.74 * min(r_a, r_b)` so solid rectangles are never over-split by minor contour notches), and partitions pixels by radius-normalized distance `d² / r²` so large and small touching objects split at their true contact boundary.
   - **Limitation:** Two identically coloured flat rectangles pressed completely flush with zero indentation form a single flat ridge in the distance transform and cannot be separated by silhouette alone.

3. **Multi-Object Tracking (`tracking.py`):**
   - Each track maintains a 4-state Kalman filter `[x, y, vx, vy]` with high initial velocity variance (`1e6`) so new objects lock onto belt motion on their second observation.
   - Associations within `match_gate_px` (plus a small `0.10 * (|Δw| + |Δh|)` size-consistency cost) are solved globally using an exact pure-NumPy Hungarian solver (`_hungarian`), avoiding greedy ID swaps when objects travel close together.
   - Tracks require `min_track_hits = 2` to become confirmed; unconfirmed 1-frame noise drops immediately, while confirmed tracks coast up to `max_missed_frames = 12` with mild velocity damping (`0.92×` per missed frame). IDs are not automatically re-identified after longer losses because proximity-only matching can merge neighboring objects.

4. **Counting (`counting.py`) & Object Speed (`speed.py`):**
   - `LineCounter` uses the coordinate on the active travel axis: X for left/right directions and Y for top/bottom directions. Direction-aware defaults place the line inside the detection ROI; an explicit line outside that ROI is rejected during geometry resolution. The dashboard positions the line as a percentage of the selected ROI along the configured direction. A confirmed track must start upstream and cross forward; it is counted after either reaching the configured margin or remaining downstream for two track updates. Retreats and track losses while a candidate is pending are recorded with reasons. Each ID is counted at most once; backward crossings after a count increment `reverse_events`.
   - Summary and JSON diagnostics keep per-frame detection instances, unique/confirmed IDs, peak/current active tracks, candidate/confirmed/rejected/pending crossings, and rejection reasons separate. These counts are not treated as ground truth for unlabeled video.
   - `SpeedSeries` measures displacement along the configured horizontal or vertical conveyor axis, strictly from measured detections (never Kalman coasting) and only when the object is fully inside the frame (`_fully_visible`, avoiding artificial half-speed clipping at frame borders). When an object reappears after occlusion, speed spans the true elapsed gap `t_curr - t_prev`.

5. **Independent Conveyor Belt Speed (`belt.py`):**
   - **Why phase correlation instead of dense optical flow or corner tracking?**
     - Dense Farneback optical flow collapses toward zero when flat regions between belt slats dominate the median.
     - Corner trackers (`goodFeaturesToTrack`) fail on straight 1D belt stripes (aperture problem).
   - Object detection runs inside the configurable detection ROI. Belt-speed estimation can share that region or use its own independent ROI; the estimator dilates the foreground mask (`9×9`), combines previous + current masks, replaces masked pixels with the unmasked belt median, and applies a box-filter high-pass normalization + Hann window before calling `cv2.phaseCorrelate`.
   - **Full-X / Y-downsampled geometry:** Preserves full horizontal resolution (`ew`) while downsampling vertically (`dh <= 72`) so thin vertical slats do not suffer odd-even spatial aliasing blur while keeping 2D FFT latency low (~10 ms/frame).
   - **Camera-shake compensation:** Checks `geometry.static` outside the belt; if textured (`texture >= texture_std_min`) and confident (`response >= response_min`), subtracts static shift from belt shift.
   - **Honest states & failure guards:**
     - Rejects low-texture surfaces (`highpass_std < 2.0`), heavy belt occlusion (`unmasked_ratio < 0.20`), low correlation peaks (`response < 0.08`), or impossible single-frame wrap-around jumps, reporting `status = "unavailable"` and `speed_px_per_sec = None` instead of fabricating `0.0`.
     - Distinguishes `moving`, `slowing` (recent speed drop ≥ 15% or sub-threshold shift before stop confirmation), and `stopped` (`|shift| <= stop_shift_px` for `>= 3` consecutive frames).

6. **Calibration & Perspective Limitations (`calibration.py`):**
   - Supports scalar calibration via `--pixels-per-meter`, `--reference-px` + `--reference-cm`, JSON config (`--calibration-file`), or interactive two-point selection (`--calibrate`).
   - **Perspective Assumption:** A single `pixels_per_meter` scalar assumes a roughly perpendicular camera mounting where object centroids lie close to the calibrated belt plane. For tilted/oblique CCTV mounts where near-belt and far-belt scales differ noticeably, a 4-point planar homography (`cv2.getPerspectiveTransform`) should replace scalar scaling.
