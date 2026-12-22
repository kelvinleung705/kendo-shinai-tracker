from pathlib import Path
import cv2

base_dir = Path(__file__).resolve().parent.parent

for filename in [
    "VID_20261220_014534.mp4",
    "output_v2.mp4",
    "output_v3.mp4",
]:
    video_path = base_dir / "videos" / filename
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"找不到或無法開啟: {video_path}")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frames / fps if fps > 0 else 0
    print(f"{filename}: {frames} frames | {fps:.4f} fps | {duration:.3f}s")
    cap.release()