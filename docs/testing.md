# TrackFlowAI — Testing & Validation Report

## 1. Automated Test Suite (`pytest`)
The automated suite covers the core pipeline, dashboard analysis, and dashboard configuration, including the interactive ROI canvas. Run compilation, the full suite, and the whitespace check with:

```bash
python -m compileall -q src tests dashboard.py
python -m pytest -q
git diff --check
```

Latest validation: `compileall` passed, the full `pytest` suite reported **56 passed in 36.32 s**, and `git diff --check` passed.

### Core Coverage Matrix
| Test File | Test Case | Requirement Verified | Result |
|---|---|---|---|
| `tests/test_calibration_and_config.py` | `test_scale_from_reference_and_conversions` | `px/cm`, `px/m`, `m/s`, `cm/s` conversions | PASSED |
| `tests/test_calibration_and_config.py` | `test_format_speed_never_invents_physical_units_without_scale` | Uncalibrated runs display `px/s` only; `None` displays `unavailable` | PASSED |
| `tests/test_calibration_and_config.py` | `test_calibration_file_roundtrip` | JSON save/load & invalid schema rejection | PASSED |
| `tests/test_calibration_and_config.py` | `test_config_validation_and_geometry_scaling` | Invalid parameter guards & resolution scaling | PASSED |
| `tests/test_calibration_and_config.py` | `test_default_counting_line_is_inside_detection_roi_for_each_direction` | Direction-aware defaults remain inside the detection ROI | PASSED |
| `tests/test_calibration_and_config.py` | `test_config_rejects_counting_line_outside_detection_roi` | Invalid line/ROI combinations fail explicitly | PASSED |
| `tests/test_detection_and_tracking.py` | `test_detect_multiple_sizes_and_achromatic_under_shadow` | Small/large + coloured/grey/charcoal detection under shadow & dimming | PASSED |
| `tests/test_detection_and_tracking.py` | `test_split_touching_objects_of_different_sizes` | Touching large + small objects split cleanly | PASSED |
| `tests/test_detection_and_tracking.py` | `test_invalid_frames_raise_value_error` | Empty/wrong-size frame error handling | PASSED |
| `tests/test_detection_and_tracking.py` | `test_tracker_persistent_ids_and_temporary_occlusion` | Persistent IDs across a 4-frame detection dropout | PASSED |
| `tests/test_counting_and_speed.py` | `test_line_counter_counts_once_and_ignores_flicker` | Single count + hysteresis against line jitter | PASSED |
| `tests/test_counting_and_speed.py` | `test_line_counter_reverse_crossing_does_not_recount` | Reverse crossing logged without double-counting in all directions | PASSED |
| `tests/test_counting_and_speed.py` | `test_temporary_detection_loss_near_counting_line` | Coasting across a 3-frame dropout in all directions | PASSED |
| `tests/test_counting_and_speed.py` | Directional two-downstream-position and rejection tests | Confirm crossings that do not reach the full margin; explain retreats and lost pending tracks | PASSED |
| `tests/test_counting_and_speed.py` | `test_speed_series_uses_timestamps_and_handles_missed_frames` | Variable `dt` and multi-frame gap speed accuracy | PASSED |
| `tests/test_belt_and_video_io.py` | `test_belt_moving_slowing_and_stopped_states` | Independent `moving` → `slowing` → `stopped` transitions | PASSED |
| `tests/test_belt_and_video_io.py` | `test_belt_stationary_reports_stopped_zero` | Stationary textured belt reports `stopped` (0.0 px/s) | PASSED |
| `tests/test_belt_and_video_io.py` | `test_low_texture_belt_reports_unavailable_honestly` | Featureless belt returns `unavailable` (`None`), never `0.0` | PASSED |
| `tests/test_belt_and_video_io.py` | `test_belt_speed_independent_of_object_speed_and_camera_shake` | Belt speed ignores faster object and cancels camera shake | PASSED |
| `tests/test_belt_and_video_io.py` | `test_invalid_video_input_raises_video_error` | Missing/corrupt video files raise `VideoError` cleanly | PASSED |
| `tests/test_pipeline_integration.py` | `test_full_multi_scenario_synthetic_pipeline` | End-to-end 570-frame synthetic validation | PASSED |
| `tests/test_pipeline_integration.py` | `test_pipeline_counts_each_tracked_id_once_across_dropout_and_reverse` | Pipeline-level count, track ID, dropout, and duplicate prevention in all directions | PASSED |

Dashboard configuration tests additionally verify all four direction options, direction-aware line positioning, collapsed Advanced Settings, normalized ROI rectangle coordinates, and that the Streamlit-compatible drawing canvas mounts without runtime errors.

## 2. Quantitative Validation on Synthetic Multi-Scenario Benchmark
**Dataset:** `data/raw/conveyor_simulation.mp4` (800×450, 30 FPS, 570 frames / 19.0 s, calibrated at `100 px = 10.0 cm` → `1000 px/m`), generated with deterministic ground truth in `data/raw/conveyor_simulation_gt.json`.

**Scenarios included:** normal spacing, mixed sizes (`34×28` to `74×50`), coloured and achromatic (light grey and dark charcoal) objects, touching objects of different sizes, uneven spacing, 5-frame occlusion near the counting line, belt acceleration (`120 → 210 px/s`), deceleration (`210 → 0 px/s`), complete stop (`0 px/s` for 1.5 s), restart (`0 → 150 px/s`), multiplicative ambient lighting drift (`±25%`), and a `-30%` soft shadow band.

### Latest Balanced End-to-End Run
| Metric | Ground Truth | Measured |
|---|---:|---:|
| Objects counted | 9 | **9 / 9** (100%) |
| Unique confirmed tracks | 9 | **9** |
| Average belt speed | 119.18 px/s | 119.44 px/s |
| Belt speed MAE / Median AE | — | **3.11 px/s** / **1.81 px/s** |
| Full analysis time (annotated MP4 + JSON) | — | **36.067 s** (570 frames; 15.80 end-to-end FPS) |

> **Honesty Note (Synthetic vs. Real Camera Testing):** All quantitative metrics above are from synthetic ground-truth validation, not physical factory footage. Probing camera index `0` in this environment raised `VideoError: Could not open camera 0` (no live webcam attached in this session), so live webcam capture and physical tabletop validation remain to be executed on a workstation with a connected camera.

## 3. Counting Investigation, CPU Measurements, and Assignment-Clip Smoke Test

The local `data/raw/assignment_video.mp4` is a 613-frame, 1920×1080 clip at 30 FPS. It has no object ground truth, so its counts are smoke-test observations, not accuracy measurements.

### Counting behavior and root cause
Earlier track histories showed confirmed tracks crossing the line but disappearing or leaving the detection ROI before reaching the old 14.4 px downstream hysteresis margin (for example, one track reached about 399.8 px while its margin threshold was 408 px). The counter now accepts either the existing margin or two consecutive downstream track positions. This preserves directional crossing checks and once-per-ID duplicate prevention while tolerating a short track tail after the line. Pending candidates that retreat or disappear are rejected and diagnosed rather than counted.

With the previously recorded top-to-bottom assignment settings at 960 px width, the run before this confirmation change produced **138 counts / 201 confirmed IDs**; the updated run produced **141 counts / 201 confirmed IDs**. The latest run recorded 2,251 detection instances, 148 crossing attempts, 141 confirmed crossings, 7 rejected attempts (5 retreats and 2 lost before confirmation), no pending crossings, and 58 confirmed IDs with no observed forward crossing. These are diagnostics, not a manually verified object total. The reported 20–30 count case was not reproduced with these saved settings; counts varied substantially with ROI, line, resolution, and filter settings. Tracking IDs are not equivalent to objects and are not used as the count.

### CPU measurements
The dashboard offers Balanced (800 px, 7× filter), Quick (640 px, 5× filter), and Full detail (source width) modes. An unprofiled assignment-clip run measured Balanced at **16.18 s / 37.88 end-to-end FPS** (146 counts / 208 IDs) and Quick at **8.91 s / 68.79 FPS** (147 counts / 205 IDs). The clip is unlabeled; the different counts do not establish which setting is more accurate. A separate Balanced synthetic run took **36.067 s / 15.80 FPS**, showing substantial timing variation in this shared environment.

A matched 960 px assignment run (same ROI, direction, line, area filters, and outputs; only stripe median kernel changed) measured:

| Filter | Wall time | End-to-end FPS | Pipeline FPS | Count / IDs / detections |
|---|---:|---:|---:|---:|
| 7× (conservative) | 43.576 s | 14.07 | 20.09 | 141 / 201 / 2,251 |
| 5× (faster setting) | 15.795 s | 38.81 | 68.58 | 142 / 204 / 2,159 |

This was one sequential pair, not a repeated controlled benchmark; timings varied greatly across otherwise similar runs in this environment. Treat these numbers as observed measurements, **not a stable speedup claim**. The smaller Quick mode reduces the workload but may alter detections and belt-speed estimates: on synthetic footage it still counted 9/9, while its belt-speed MAE was 25.56 px/s versus 3.11 px/s in the 800 px Balanced run. Use Balanced for final measurements; use Quick only when throughput is more important and validate against labeled footage.

An optimization avoids a second full-ROI median blur when deriving luminance on the neutral-belt path. The earlier cProfile hotspot was `medianBlur` within foreground-mask construction; no process-global OpenCV thread override was added because thread-count gains were not material in prior end-to-end tests. A reliable hardware speedup or real-camera accuracy claim remains unverified.
