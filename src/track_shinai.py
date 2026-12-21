from collections import deque
import math
from pathlib import Path
import cv2
import numpy as np


# TODO: Replace these placeholder values with the calibrated outputs from hsv_tuner.py
TIP_LOWER = np.array([35, 20, 100])    # e.g., Fluorescent Green tape at shinai tip
TIP_UPPER = np.array([85, 255, 255])

BASE_LOWER = np.array([22, 22, 29])  # e.g., Bright Blue tape near tsuba/tsuka
BASE_UPPER = np.array([114, 255, 55])


def find_marker_centroid(
    hsv_frame: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    min_area: int = 50,
) -> tuple[int, int] | None:
    """Detect the largest color blob within HSV bounds and return its (x, y) centroid."""
    mask = cv2.inRange(hsv_frame, lower, upper)

    # Remove noise and close small gaps caused by motion blur
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) < min_area:
        return None

    moments = cv2.moments(largest_contour)
    if moments["m00"] == 0:
        return None

    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    return (cx, cy)


def main():
    base_dir = Path(__file__).resolve().parent.parent
    input_path = base_dir / "videos" / "VID_20261220_014534.mp4"
    output_path = base_dir / "videos" / "output_mvp.mp4"

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"Error: Could not open video at {input_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    trail_length = 20
    tip_trail: deque[tuple[int, int]] = deque(maxlen=trail_length)
    prev_tip: tuple[int, int] | None = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        tip_pt = find_marker_centroid(hsv, TIP_LOWER, TIP_UPPER)
        base_pt = find_marker_centroid(hsv, BASE_LOWER, BASE_UPPER)

        velocity_px_s = 0.0
        if tip_pt is not None:
            tip_trail.appendleft(tip_pt)
            cv2.circle(frame, tip_pt, 8, (0, 255, 0), -1)

            if prev_tip is not None:
                dist = math.hypot(tip_pt[0] - prev_tip[0], tip_pt[1] - prev_tip[1])
                velocity_px_s = dist * fps
            prev_tip = tip_pt
        else:
            prev_tip = None

        if base_pt is not None:
            cv2.circle(frame, base_pt, 8, (255, 100, 0), -1)

        # Draw shinai vector and HUD telemetry
        if tip_pt is not None and base_pt is not None:
            cv2.line(frame, base_pt, tip_pt, (0, 255, 255), 4)

            dx = tip_pt[0] - base_pt[0]
            dy = base_pt[1] - tip_pt[1]  # Inverted Y-axis in image coordinates
            angle_deg = math.degrees(math.atan2(dy, dx))

            cv2.putText(
                frame,
                f"Angle: {angle_deg:6.1f} deg",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Tip Speed: {velocity_px_s:7.1f} px/s",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )

        # Draw fading motion trail for the shinai tip
        for i in range(1, len(tip_trail)):
            thickness = max(1, int(np.sqrt(trail_length / float(i + 1)) * 2.5))
            cv2.line(frame, tip_trail[i - 1], tip_trail[i], (0, 180, 255), thickness)

        out.write(frame)

        # Display scaled preview so it fits comfortably on screen
        preview = cv2.resize(frame, (960, 540))
        cv2.imshow("Kendo Shinai Tracker (Q to quit)", preview)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Done! Processed video saved to: {output_path}")


if __name__ == "__main__":
    main()