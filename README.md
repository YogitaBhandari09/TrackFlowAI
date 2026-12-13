# TrackFlowAI — Real-Time Conveyor Belt Monitoring System

TrackFlowAI is a modular, CPU-friendly Python and OpenCV computer vision system that monitors a conveyor belt and produces three live measurements:

1. **Total object count** crossing a configurable virtual counting line (a confirmed track must cross in the configured direction; it is committed after two downstream track positions or the hysteresis margin).
2. **Individual object speeds** calculated from measured centroid displacement and real frame timestamps (with EMA smoothing and multi-frame occlusion handling).
3. **Independent conveyor belt speed and state** (`moving`, `slowing`, `stopped`, or `unavailable`) estimated from surface texture using high-pass phase correlation—never by averaging object speeds.

---

## Project Structure

```text
TrackFlowAI/
├── main.py                  # Root CLI entrypoint
├── dashboard.py             # Streamlit web monitoring dashboard
├── generate_video.py        # Multi-scenario synthetic video + ground-truth generator
├── pyproject.toml           # Package metadata & pytest config
├── requirements.txt         # Runtime, dashboard & test dependencies
├── src/trackflow/           # Core modular Python package
│   ├── analysis.py          # Dashboard batch analysis service & report builder
│   ├── belt.py              # Independent phase-correlation belt estimator
│   ├── calibration.py       # Scale conversion, JSON I/O, 2-point interactive calibrator
│   ├── cli.py               # Command-line runner
│   ├── config.py            # Config & resolution-scaled Geometry
│   ├── counting.py          # Hysteresis LineCounter
│   ├── detection.py         # HSV + median-illumination contrast + touching-object split
│   ├── pipeline.py          # Stateful MonitorPipeline + FrameReport / MonitorSummary
│   ├── speed.py             # Timestamped SpeedSeries
│   ├── synthetic.py         # Synthetic conveyor benchmark generator
│   ├── tracking.py          # Constant-velocity Kalman filter + Hungarian assignment
│   ├── video_io.py          # Context-managed VideoSource & VideoWriter
│   └── visualize.py         # Real-time OpenCV HUD dashboard
├── tests/                   # Automated pytest unit & integration tests
├── data/raw/                # Generated or recorded input videos
├── outputs/                 # Annotated demo videos and summary reports
└── docs/                    # Action plan, architecture, testing report, reflection
```

---

## Installation

Python **3.10+** (verified on Python 3.13.9 and Python 3.10.10) with standard CPU hardware (no GPU required).

```bash
pip install -r requirements.txt
```

Optional editable install (exposes the `trackflow` CLI command):

```bash
pip install -e . --no-build-isolation
```

---

## Running TrackFlowAI

### 1. Interactive Web Dashboard (Streamlit)
Launch the dark industrial web dashboard to upload MP4/AVI/MOV videos, visually select the detection ROI, configure one of the four travel directions and its counting line, optionally draw an independent belt-speed ROI, and calibrate physical units. Counting diagnostics distinguish per-frame detections, active and unique track IDs, candidate crossings, confirmed counts, rejected candidates, and rejection reasons. The dashboard retains per-object and belt telemetry charts, annotated video playback, and MP4/JSON downloads:

```bash
streamlit run dashboard.py
```

The dashboard uses `streamlit-drawable-canvas` for the interactive ROI rectangles and requires Streamlit 1.53 or newer. **Balanced** is the default (800 px, conservative 7× stripe filter). **Quick** uses 640 px and a 5× filter; it runs faster but may change counts and belt-speed precision, so use Balanced for final measurements and compare any mode against manually reviewed footage. **Full detail** uses the source width and more CPU/memory.

### 2. Synthetic Multi-Scenario Demo (CLI)
Generate the 19-second (570-frame) synthetic conveyor simulation and run calibrated monitoring:

```bash
python generate_video.py
python main.py --synthetic --reference-px 100 --reference-cm 10 --output outputs/demo_annotated.mp4 --save-report outputs/demo_report.json
```

Add `--no-display` for headless batch execution:

```bash
python main.py --synthetic --no-display --reference-px 100 --reference-cm 10 --output outputs/demo_annotated.mp4
```

### 2. Recorded Real Video
```bash
python main.py --video path/to/conveyor.mp4 --output outputs/annotated.mp4
```

### 3. Live Webcam Input
```bash
python main.py --camera 0
```

### 4. Interactive Calibration (Click Two Reference Points)
Run with `--calibrate` to click two endpoints of a known physical reference object (e.g. a ruler on the belt) on the first frame, enter its length in cm, and optionally save it to JSON:

```bash
python main.py --video path/to/conveyor.mp4 --calibrate --save-calibration outputs/calib.json
```

Reuse saved calibration later:

```bash
python main.py --video path/to/conveyor.mp4 --calibration-file outputs/calib.json
```

> **Unit Honesty:** Without calibration (`--pixels-per-meter`, `--reference-px/--reference-cm`, `--calibration-file`, or `--calibrate`), all speeds are reported strictly in `px/s` and never mislabelled as `m/s` or `cm/s`.

Press `q` or `ESC` to exit the live display window.

---

## Running Tests

```bash
python -m pytest -v
```

See [docs/testing.md](docs/testing.md) for the automated validation matrix, synthetic ground-truth results, and CPU profile, [docs/architecture.md](docs/architecture.md) for algorithm design and perspective/classical-CV limitations, [docs/action_plan.md](docs/action_plan.md) for the engineering plan, and [docs/reflection.md](docs/reflection.md) for the personal reflection.

---

## Known Limitations

- **Classical silhouette limitation:** Two identically coloured objects pressed completely flush with zero indentation form a single distance-transform ridge and are not split.
- **Single-scale perspective assumption:** Calibration assumes a roughly top-down camera plane; oblique camera angles with strong foreshortening require a 4-point planar homography.
- **Periodic texture aliasing:** Phase correlation can wrap around if single-frame belt displacement exceeds half the dominant stripe spacing (`P / 2`), though outlier gating flags extreme wrap-arounds.
- **Synthetic vs. real camera scope:** Current end-to-end validation was performed on synthetic ground-truth video (`data/raw/conveyor_simulation.mp4`); real-camera tabletop testing should be run with lighting/ROI tuning for your physical setup.
- **Long-gap identity changes:** Confirmed tracks coast through short detection dropouts, but distinct track IDs are not automatically merged after long occlusions; merging by proximity alone could incorrectly combine neighboring objects.
