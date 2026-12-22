from pathlib import Path
import cv2
import numpy as np


def main():
    base_dir = Path(__file__).resolve().parent.parent
    v2_path = base_dir / "videos" / "output_v3.05.mp4"
    v3_path = base_dir / "videos" / "output_v3.1.mp4"
    assets_dir = base_dir / "assets"
    assets_dir.mkdir(exist_ok=True)

    cap2 = cv2.VideoCapture(str(v2_path))
    cap3 = cv2.VideoCapture(str(v3_path))

    if not cap2.isOpened() or not cap3.isOpened():
        print(f"Error: 無法開啟影片，請確認路徑:\n  {v2_path}\n  {v3_path}")
        return

    fps = cap2.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = min(
        int(cap2.get(cv2.CAP_PROP_FRAME_COUNT)),
        int(cap3.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    if total_frames <= 0:
        print("Error: 無法讀取影片總幀數")
        return

    win_name = "Frame Comparator (A/D: -1/+1 | J/L: -10/+10 | Space: Play | S: Save | Q: Quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    state = {"target": 0, "current": -1, "playing": False, "last_read": -1}

    def on_trackbar(pos: int):
        if pos != state["current"]:
            state["target"] = pos
            state["playing"] = False

    cv2.createTrackbar("Frame", win_name, 0, total_frames - 1, on_trackbar)

    def read_pair(idx: int):
        # Sequential read when stepping +1 frame for instant, exact alignment
        if idx != state["last_read"] + 1:
            cap2.set(cv2.CAP_PROP_POS_FRAMES, idx)
            cap3.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret2, f2 = cap2.read()
        ret3, f3 = cap3.read()
        state["last_read"] = idx
        return (f2, f3) if (ret2 and ret3) else (None, None)

    combined = None

    while True:
        if state["playing"]:
            if state["current"] < total_frames - 1:
                state["target"] = state["current"] + 1
            else:
                state["playing"] = False

        if state["target"] != state["current"]:
            idx = max(0, min(total_frames - 1, state["target"]))
            f2, f3 = read_pair(idx)
            if f2 is not None and f3 is not None:
                if f3.shape[:2] != f2.shape[:2]:
                    f3 = cv2.resize(f3, (f2.shape[1], f2.shape[0]))

                ts = idx / fps
                label = f"Frame {idx}/{total_frames - 1} ({ts:.3f}s)"
                """
                cv2.putText(f2, f"v2: Kalman | {label}", (20, 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
                            """
                cv2.putText(f2, f"v3: Rigid-Body | {label}", (20, 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 255, 140), 2)
                cv2.putText(
                    f3, f"v3.1: Rigid-Body | {label}", (20, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 255, 140), 2
                )

                raw_combined = np.hstack((f2, f3))
                # Draw thin vertical separator between left and right videos
                mid_x = f2.shape[1]
                cv2.line(raw_combined, (mid_x, 0), (mid_x, raw_combined.shape[0]), (255, 255, 255), 2)

                # Scale down smoothly to fit laptop screen (max width ~1440px)
                scale = min(1.0, 1440 / raw_combined.shape[1])
                if scale < 1.0:
                    combined = cv2.resize(
                        raw_combined,
                        (int(raw_combined.shape[1] * scale), int(raw_combined.shape[0] * scale)),
                    )
                else:
                    combined = raw_combined

                state["current"] = idx
                state["target"] = idx
                cv2.setTrackbarPos("Frame", win_name, idx)

        if combined is not None:
            cv2.imshow(win_name, combined)

        # Keep waitKey non-zero even when paused so Trackbar mouse dragging updates immediately
        key = cv2.waitKey(16 if state["playing"] else 30) & 0xFF
        if key in (ord("q"), 27):  # Q or Esc
            break
        elif key == ord(" "):
            state["playing"] = not state["playing"]
        elif key in (ord("d"), ord(".")):
            state["playing"] = False
            state["target"] = min(total_frames - 1, state["current"] + 1)
        elif key in (ord("a"), ord(",")):
            state["playing"] = False
            state["target"] = max(0, state["current"] - 1)
        elif key == ord("l"):
            state["playing"] = False
            state["target"] = min(total_frames - 1, state["current"] + 10)
        elif key == ord("j"):
            state["playing"] = False
            state["target"] = max(0, state["current"] - 10)
        elif key == ord("s") and combined is not None:
            save_path = assets_dir / f"compare_frame_{state['current']:04d}.png"
            cv2.imwrite(str(save_path), combined)
            print(f"Saved snapshot: {save_path}")

    cap2.release()
    cap3.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()