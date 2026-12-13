# TrackFlow AI

TrackFlow AI is a small computer-vision project scaffold for generating and
processing conveyor-belt footage.

## Layout

- `src/trackflow/`: application package and command-line interface
- `data/raw/`: source videos (generated locally, not committed)
- `data/processed/`: derived data (generated locally, not committed)
- `outputs/`: reports and rendered results (generated locally, not committed)
- `docs/`: project documentation

## Setup

Use Python 3.10 or newer, then install the project:

```powershell
python -m pip install -e .
```

## Commands

Generate a sample conveyor video:

```powershell
python main.py generate-video
```

The video is written to `data/raw/conveyor_simulation.mp4`. The legacy
`python generate_video.py` command produces the same file.
