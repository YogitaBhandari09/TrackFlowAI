import cv2
import numpy as np

WIDTH = 800
HEIGHT = 450
FPS = 30
TOTAL_FRAMES = 300

output_path = "data/raw/conveyor_simulation.mp4"

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video = cv2.VideoWriter(output_path, fourcc, FPS, (WIDTH, HEIGHT))

if not video.isOpened():
    raise RuntimeError("Could not create video!")

# Each object: starting x, y, speed, color
objects = [
    (-80, 150, 3, (0, 0, 255)),
    (100, 215, 4, (0, 255, 0)),
    (280, 280, 5, (255, 0, 0))
]

for frame_no in range(TOTAL_FRAMES):

    # Create a blank image
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    # Draw conveyor belt
    cv2.rectangle(frame, (40, 120), (760, 340), (65, 65, 65), -1)

    # Moving belt texture
    for stripe in range(0, 700, 50):
        x = 50 + (stripe + frame_no * 5) % 700
        cv2.line(frame, (x, 125), (x, 335), (120, 120, 120), 2)

    # Draw objects
    for start_x, y, speed, color in objects:
        x = start_x + frame_no * speed

        if -60 < x < WIDTH:
            cv2.rectangle(frame, (x, y), (x + 60, y + 40), color, -1)

    # Virtual counting line
    cv2.line(frame, (650, 120), (650, 340), (255, 255, 255), 2)

    cv2.putText(
        frame,
        "ConveyIQ - Conveyor Simulation",
        (150, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    video.write(frame)

video.release()

print("Video generated successfully!")