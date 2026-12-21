from pathlib import Path
import cv2
import numpy as np


def nothing(x):
    pass


def main():
    # Automatically locate the project root and video file
    base_dir = Path(__file__).resolve().parent.parent
    video_path = base_dir / "videos" / "VID_20261220_014534.mp4"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video at {video_path}")
        return

    window_name = "HSV Tuner (Space: Pause/Play | Q: Quit & Print)"
    cv2.namedWindow(window_name)
    cv2.createTrackbar("H Min", window_name, 0, 179, nothing)
    cv2.createTrackbar("H Max", window_name, 179, 179, nothing)
    cv2.createTrackbar("S Min", window_name, 0, 255, nothing)
    cv2.createTrackbar("S Max", window_name, 255, 255, nothing)
    cv2.createTrackbar("V Min", window_name, 0, 255, nothing)
    cv2.createTrackbar("V Max", window_name, 255, 255, nothing)

    paused = False
    ret, frame = cap.read()

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        h_min = cv2.getTrackbarPos("H Min", window_name)
        h_max = cv2.getTrackbarPos("H Max", window_name)
        s_min = cv2.getTrackbarPos("S Min", window_name)
        s_max = cv2.getTrackbarPos("S Max", window_name)
        v_min = cv2.getTrackbarPos("V Min", window_name)
        v_max = cv2.getTrackbarPos("V Max", window_name)

        lower = np.array([h_min, s_min, v_min])
        upper = np.array([h_max, s_max, v_max])

        mask = cv2.inRange(hsv, lower, upper)
        result = cv2.bitwise_and(frame, frame, mask=mask)

        # Resize for convenient side-by-side viewing
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        combined = np.hstack((cv2.resize(mask_bgr, (640, 360)), cv2.resize(result, (640, 360))))
        cv2.imshow(window_name, combined)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            print("\n--- Copy these values into track_shinai.py ---")
            print(f"LOWER = np.array([{h_min}, {s_min}, {v_min}])")
            print(f"UPPER = np.array([{h_max}, {s_max}, {v_max}])")
            break
        elif key == ord(" "):
            paused = not paused

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()