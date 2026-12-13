
import cv2
import numpy as np
import math

# ---------------- CONFIGURATION ----------------

VIDEO_PATH = "data/raw/conveyor_simulation.mp4"

WIDTH = 800
HEIGHT = 450
FPS = 30

COUNTING_LINE_X = 650
MIN_OBJECT_AREA = 500
MAX_MATCH_DISTANCE = 60

# Synthetic video: known belt texture movement
BELT_SPEED_PX_PER_FRAME = 5

# ---------------- VIDEO INPUT ----------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open conveyor video!")

actual_fps = cap.get(cv2.CAP_PROP_FPS)
if actual_fps <= 0:
    actual_fps = FPS

# ---------------- TRACKING VARIABLES ----------------

next_object_id = 1
tracked_objects = {}

total_count = 0
counted_ids = set()

previous_gray = None
belt_speed = 0.0

# ---------------- MAIN LOOP ----------------

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Detect colourful objects
    lower = np.array([0, 100, 80])
    upper = np.array([179, 255, 255])

    mask = cv2.inRange(hsv, lower, upper)

    # Remove small noise
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Find object contours
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detections = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area > MIN_OBJECT_AREA:

            x, y, w, h = cv2.boundingRect(contour)

            cx = x + w // 2
            cy = y + h // 2

            detections.append((cx, cy, x, y, w, h))

    # ---------------- CENTROID TRACKING ----------------

    updated_tracks = {}
    used_ids = set()

    for cx, cy, x, y, w, h in detections:

        matched_id = None
        min_distance = MAX_MATCH_DISTANCE

        for object_id, track in tracked_objects.items():

            if object_id in used_ids:
                continue

            old_x, old_y = track["center"]

            distance = math.sqrt(
                (cx - old_x) ** 2 +
                (cy - old_y) ** 2
            )

            if distance < min_distance:
                min_distance = distance
                matched_id = object_id

        if matched_id is None:

            matched_id = next_object_id
            next_object_id += 1

            tracked_objects[matched_id] = {
                "center": (cx, cy),
                "previous_center": (cx, cy),
                "previous_time": frame_time,
                "speed": 0.0,
                "counted": False
            }

        track = tracked_objects[matched_id]

        old_cx, old_cy = track["center"]

        # Object speed in pixels per second
        dt = frame_time - track["previous_time"]

        if dt > 0:
            displacement = math.sqrt(
                (cx - old_cx) ** 2 +
                (cy - old_cy) ** 2
            )

            track["speed"] = displacement / dt

        track["previous_center"] = track["center"]
        track["previous_time"] = frame_time
        track["center"] = (cx, cy)

        updated_tracks[matched_id] = track
        used_ids.add(matched_id)

        # ---------------- UNIQUE OBJECT COUNTING ----------------

        if (
            old_cx < COUNTING_LINE_X <= cx
            and matched_id not in counted_ids
        ):
            total_count += 1
            counted_ids.add(matched_id)

        # ---------------- DRAW TRACKING RESULTS ----------------

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (255, 255, 255),
            2
        )

        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)

        cv2.putText(
            frame,
            f"ID: {matched_id}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Speed: {track['speed']:.1f} px/s",
            (x, y + h + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

    # Keep only tracks observed in the current frame
    tracked_objects = updated_tracks

    # ---------------- INDEPENDENT BELT SPEED ----------------

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Exclude the central object lanes as much as possible.
    # Use a belt texture ROI near the top edge.
    belt_roi = gray[122:145, 50:750]

    if previous_gray is not None:

        previous_roi = previous_gray[122:145, 50:750]

        flow = cv2.calcOpticalFlowFarneback(
            previous_roi,
            belt_roi,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0
        )

        horizontal_flow = flow[:, :, 0]

        belt_speed = np.median(horizontal_flow) * actual_fps

    previous_gray = gray.copy()

    # ---------------- DASHBOARD ----------------

    cv2.line(
        frame,
        (COUNTING_LINE_X, 120),
        (COUNTING_LINE_X, 340),
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Total Count: {total_count}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Belt Speed: {belt_speed:.1f} px/s",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Time: {frame_time:.2f}s",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("TrackFlowAI - Monitoring", frame)
    cv2.imshow("Object Mask", mask)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------------- CLEANUP ----------------

cap.release()
cv2.destroyAllWindows()

print("\nMonitoring completed!")
print("Total objects counted:", total_count)
print("Expected objects in simulation: 3")
