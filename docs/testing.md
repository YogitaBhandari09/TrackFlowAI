# TrackFlowAI — Testing & Validation Report

## 1. Automated Test Suite (`pytest`)
All 18 automated tests pass on Python 3.10.10 (`pytest 8.4.1`, `opencv-python 4.9.0.80`, `numpy 1.26.4`), and Python 3.13.9 syntax/bytecode compilation (`python -m compileall`) passes across `src/`, `tests/`, `main.py`, and `generate_video.py`.

Command run:
```bash
python -m pytest -v
```

### Coverage Matrix
| Test File | Test Case | Requirement Verified | Result |
|---|---|---|---|
| `tests/test_calibration_and_config.py` | `test_scale_from_reference_and_conversions` | `px/cm`, `px/m`, `m/s`, `cm/s` conversions | PASSED |
| `tests/test_calibration_and_config.py` | `test_format_speed_never_invents_physical_units_without_scale` | Uncalibrated runs display `px/s` only; `None` displays `unavailable` | PASSED |
| `tests/test_calibration_and_config.py` | `test_calibration_file_roundtrip` | JSON save/load & invalid schema rejection | PASSED |
| `tests/test_calibration_and_config.py` | `test_config_validation_and_geometry_scaling` | Invalid parameter guards & resolution scaling | PASSED |
| `tests/test_detection_and_tracking.py` | `test_detect_multiple_sizes_and_achromatic_under_shadow` | Small/large + coloured/grey/charcoal detection under shadow & dimming | PASSED |
| `tests/test_detection_and_tracking.py` | `test_split_touching_objects_of_different_sizes` | Touching large + small objects split cleanly | PASSED |
| `tests/test_detection_and_tracking.py` | `test_invalid_frames_raise_value_error` | Empty/wrong-size frame error handling | PASSED |
| `tests/test_detection_and_tracking.py` | `test_tracker_persistent_ids_and_temporary_occlusion` | Persistent IDs across a 4-frame detection dropout | PASSED |
| `tests/test_counting_and_speed.py` | `test_line_counter_counts_once_and_ignores_flicker` | Single count + hysteresis against line jitter | PASSED |
| `tests/test_counting_and_speed.py` | `test_line_counter_reverse_crossing_does_not_recount` | Reverse crossing logged without double counting | PASSED |
| `tests/test_counting_and_speed.py` | `test_temporary_detection_loss_near_counting_line` | Coasting across line during 3-frame dropout preserves count | PASSED |
| `tests/test_counting_and_speed.py` | `test_speed_series_uses_timestamps_and_handles_missed_frames` | Variable `dt` and multi-frame gap speed accuracy | PASSED |
| `tests/test_belt_and_video_io.py` | `test_belt_moving_slowing_and_stopped_states` | Independent `moving` → `slowing` → `stopped` transitions | PASSED |
| `tests/test_belt_and_video_io.py` | `test_belt_stationary_reports_stopped_zero` | Stationary textured belt reports `stopped` (0.0 px/s) | PASSED |
| `tests/test_belt_and_video_io.py` | `test_low_texture_belt_reports_unavailable_honestly` | Featureless belt returns `unavailable` (`None`), never `0.0` | PASSED |
| `tests/test_belt_and_video_io.py` | `test_belt_speed_independent_of_object_speed_and_camera_shake` | Belt speed ignores faster object and cancels camera shake | PASSED |
| `tests/test_belt_and_video_io.py` | `test_invalid_video_input_raises_video_error` | Missing/corrupt video files raise `VideoError` cleanly | PASSED |
| `tests/test_pipeline_integration.py` | `test_full_multi_scenario_synthetic_pipeline` | End-to-end 570-frame synthetic validation | PASSED |

## 2. Quantitative Validation on Synthetic Multi-Scenario Benchmark
**Dataset:** `data/raw/conveyor_simulation.mp4` (800×450, 30 FPS, 570 frames / 19.0 s, calibrated at `100 px = 10.0 cm` → `1000 px/m`), generated with deterministic ground truth in `data/raw/conveyor_simulation_gt.json`.

**Scenarios included:** normal spacing, mixed sizes (`34×28` to `74×50`), coloured and achromatic (light grey and dark charcoal) objects, touching objects of different sizes, uneven spacing, 5-frame occlusion near the counting line, belt acceleration (`120 → 210 px/s`), deceleration (`210 → 0 px/s`), complete stop (`0 px/s` for 1.5 s), restart (`0 → 150 px/s`), multiplicative ambient lighting drift (`±25%`), and a `-30%` soft shadow band.

### Measured Results
| Metric | Ground Truth | Measured |
|---|---:|---:|
| Objects counted | 9 | **9 / 9** (100%) |
| Unique confirmed tracks | 9 | **9** (zero duplicate/lost IDs) |
| Reverse crossing false triggers | 0 | **0** |
| Average belt speed | 119.18 px/s | **119.12 px/s** |
| Belt speed MAE / Median AE | — | **2.79 px/s** / **1.52 px/s** |
| Individual object speed MAE / Median AE | — | **10.57 px/s** / **4.03 px/s** |
| Belt status counts | moving, slowing, stopped | `moving`: 485, `slowing`: 37, `stopped`: 47, `warming_up`: 1, `unavailable`: **0** |
| End-to-end processing speed (with dashboard + MP4 write) | — | **27.01 FPS** (headless core stages: ~40.7 FPS) |

> **Honesty Note (Synthetic vs. Real Camera Testing):** All quantitative metrics above are from synthetic ground-truth validation, not physical factory footage. Probing camera index `0` in this environment raised `VideoError: Could not open camera 0` (no live webcam attached in this session), so live webcam capture and physical tabletop validation remain to be executed on a workstation with a connected camera.
