"""Generate the TrackFlowAI multi-scenario synthetic conveyor video."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from trackflow.synthetic import generate_demo_video  # noqa: E402


def main() -> None:
    gt = generate_demo_video()
    print(
        f"Generated {gt['video']} ({gt['total_frames']} frames @ {gt['fps']} FPS, "
        f"expected count: {gt['expected_total_count']})"
    )


if __name__ == "__main__":
    main()
