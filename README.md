# TrackFlowAI
### Computer Vision-Based Conveyor Belt Monitoring System

TrackFlowAI is a Python and OpenCV-based prototype that demonstrates automated object monitoring on a simulated conveyor belt.

The system uses computer vision techniques to detect moving objects, assign tracking IDs, count objects crossing a virtual line, and estimate object and conveyor belt movement speeds.

## Features

- **Object Detection:** HSV colour segmentation and contour detection.
- **Object Tracking:** Centroid-based tracking with unique object IDs.
- **Object Counting:** Virtual-line crossing mechanism.
- **Object Speed Estimation:** Centroid displacement over time.
- **Conveyor Speed Estimation:** Optical flow-based motion estimation.
- **Video Simulation:** Generates a synthetic conveyor video for reproducible testing.

## Technology Stack

- Python
- OpenCV
- NumPy
- Matplotlib
- Git and GitHub

## Project Architecture

```text
TrackFlowAI/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
├── docs/
├── outputs/
│
├── generate_video.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How It Works

1. A synthetic conveyor video is generated using OpenCV.
2. Video frames are converted from BGR to HSV.
3. Colour segmentation isolates objects from the conveyor background.
4. Contour detection extracts object regions.
5. Centroid matching assigns persistent IDs to detected objects.
6. A virtual line identifies objects passing through the counting region.
7. Object displacement over time estimates individual object speeds.
8. Farneback optical flow estimates conveyor texture movement independently.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd TrackFlowAI
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate the test video:

```bash
python generate_video.py
```

Run the monitoring application:

```bash
python main.py
```

Press `q` to close the application.

## Testing

The project uses a controlled synthetic video containing three coloured objects with different movement speeds.

Expected simulation parameters:

| Parameter | Value |
|---|---:|
| Resolution | 800 × 450 |
| Frame rate | 30 FPS |
| Duration | 10 seconds |
| Number of objects | 3 |
| Object speeds | 90, 120, 150 px/s |
| Belt texture speed | 150 px/s |

These are simulation ground-truth parameters, not experimentally validated measurement results.

## Limitations

- Currently designed for a controlled synthetic environment.
- Colour-based detection is sensitive to changes in lighting and object colours.
- Centroid tracking may fail during occlusion or missed detections.
- Speed measurements are currently in pixels per second.
- Physical calibration is required to convert pixel displacement into centimetres or metres.
- Optical flow estimates require further validation against physical measurements.
- Real industrial conveyor testing has not yet been performed.

## Future Improvements

- Deep-learning-based object detection.
- More robust tracking using ByteTrack or SORT.
- Improved handling of occlusion and missed detections.
- Camera calibration and perspective correction.
- Physical speed measurements in cm/s or m/s.
- Real-time camera input.
- Performance evaluation under different conveyor conditions.

## Project Status

Working prototype with synthetic video generation, colour-based object detection, centroid tracking, virtual-line counting and motion estimation.

Real-world industrial validation remains future work.
