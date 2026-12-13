# TrackFlowAI — Action Plan

## 1. Problem Statement
A fixed overhead CCTV camera monitors a conveyor belt. The plant manager requires three live, reliable measurements in real time on standard CPU hardware:
1. Total number of objects that have passed a virtual counting point (without double-counting or missing objects during brief detection gaps).
2. Speed of each individual object (in px/s, or m/s and cm/s once calibrated).
3. Speed and operational state (`moving`, `slowing`, `stopped`, `unavailable`) of the conveyor belt itself, measured independently of objects riding on it.

## 2. Engineering Approach
- **Classical, CPU-first Computer Vision:** Use OpenCV and NumPy without GPU or heavy deep-learning dependencies so the pipeline runs reliably on a standard Windows 11 laptop.
- **Object Detection (`detection.py`):** Combine HSV saturation thresholding with illumination-compensated local contrast (median-filtered background illumination + stripe-erasing 7×7 median blur) to handle both coloured and achromatic objects under changing lighting and soft shadows, plus saddle-validated distance-transform splitting for touching objects of different sizes.
- **Multi-Object Tracking (`tracking.py`):** 4-state `[x, y, vx, vy]` constant-velocity Kalman filter with optimal Hungarian assignment, tentative track filtering (`min_hits = 2`), and velocity-dampened coasting across temporary occlusions.
- **Counting & Speed (`counting.py`, `speed.py`):** Hysteresis-guarded virtual counting line with reverse-crossing detection, paired with timestamp-based EMA-smoothed horizontal speed calculation.
- **Independent Belt Estimation (`belt.py`):** Foreground-masked, high-pass normalized 2D phase correlation (`cv2.phaseCorrelate`) across full-X/Y-downsampled belt patches, static-region camera-shake compensation, and honest `unavailable` reporting when surface texture or correlation confidence is insufficient.
- **Calibration (`calibration.py`):** Reference-distance calibration (`Scale.from_reference`) via CLI flags, JSON config, or interactive two-point click tool, strictly separating `px/s` from physical `m/s` / `cm/s`.

## 3. Development Stages
1. **Stage 1 — Repository Audit:** Inspected Git history (`master` and nested `TrackFlowAI` repo), identified the flattened vs nested `src/trackflow/src/trackflow/` path bug, and flagged the incomplete `belt.py` stub and monolithic `main.py`.
2. **Stage 2 — Structure Repair & Packaging:** Flattened `src/trackflow/` to match `pyproject.toml`, cleaned dependencies (`numpy`, `opencv-python`, `pytest`), and preserved existing code conventions.
3. **Stage 3 — Core Pipeline Implementation:** Completed `BeltSpeedEstimator`, upgraded `detection.py` (8× median illumination model, border inset, saddle-validated Laguerre splitting), upgraded `tracking.py` (pure-NumPy Hungarian assignment + confirmation gating), and built `pipeline.py`, `visualize.py`, `cli.py`, and `synthetic.py`.
4. **Stage 4 — Validation & Benchmarking:** Built an 18-test `pytest` suite covering edge cases and a 570-frame multi-scenario synthetic benchmark with ground-truth JSON. Diagnosed and resolved background halo artifacts and 0.5× odd-even stripe aliasing in phase correlation.
5. **Stage 5 — Submission Deliverables:** Generated the annotated demo video (`outputs/demo_annotated.mp4`), recorded measured metrics, and completed technical documentation, action plan, and personal reflection.

## 4. Planned Improvements
- Record and validate against physical tabletop conveyor footage using a laptop/smartphone camera and a visible printed ruler.
- Add optional 4-point planar homography calibration (`cv2.getPerspectiveTransform`) for angled overhead cameras where perspective foreshortening is significant.
- Evaluate adaptive multi-strip or feature-assisted belt tracking on non-horizontal or curved conveyor layouts.
