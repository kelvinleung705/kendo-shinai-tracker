from collections import deque
import math
from pathlib import Path
import cv2
import numpy as np


# TODO: Paste your calibrated HSV values from v1 here!
TIP_LOWER = np.array([35, 20, 100])    # e.g., Fluorescent Green tape at shinai tip
TIP_UPPER = np.array([85, 255, 255])

BASE_LOWER = np.array([22, 22, 29])  # e.g., Bright Blue tape near tsuba/tsuka
BASE_UPPER = np.array([114, 255, 55])

ENABLE_KALMAN = False

class PointKalmanFilter:
    """2D Constant-Velocity Kalman Filter to handle motion blur and brief occlusions."""

    def __init__(self, max_lost_frames: int = 5):
        self.kf = cv2.KalmanFilter(4, 2)
        # State: [x, y, vx, vy], Measurement: [x, y]
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0],
             [0, 1, 0, 1],
             [0, 0, 1, 0],
             [0, 0, 0, 1]],
            dtype=np.float32,
        )
        self.kf.measurementMatrix = np.array(
            [[1, 0, 0, 0],
             [0, 1, 0, 0]],
            dtype=np.float32,
        )
        # Higher process noise on velocity allows fast adaptation during sudden kendo snaps
        self.kf.processNoiseCov = np.diag([1.0, 1.0, 8.0, 8.0]).astype(np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.1
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 10.0

        self.initialized = False
        self.lost_frames = 0
        self.max_lost_frames = max_lost_frames

    def step(self, measurement: tuple[int, int] | None) -> tuple[tuple[int, int] | None, bool]:
        if measurement is not None:
            mx, my = float(measurement[0]), float(measurement[1])
            if not self.initialized:
                self.kf.statePost = np.array([[mx], [my], [0.0], [0.0]], dtype=np.float32)
                self.kf.statePre = self.kf.statePost.copy()
                self.initialized = True
                self.lost_frames = 0
                return measurement, False

            self.kf.predict()
            meas_mat = np.array([[mx], [my]], dtype=np.float32)
            self.kf.correct(meas_mat)
            self.lost_frames = 0
            # 有抓到就 100% 回傳原本沒濾波器時的座標，絕不修改！
            return measurement, False

        # 只有「真的完全偵測不到 (None)」才會走到這裡！
        # max_lost_frames 建議設 2，超過 2 幀就強制重置，避免舊速度亂飄
        if not self.initialized or self.lost_frames >= self.max_lost_frames:
            self.initialized = False
            self.lost_frames += 1
            return None, False

        pred = self.kf.predict()
        self.kf.statePost = pred.copy()
        self.lost_frames += 1
        return (int(pred[0, 0]), int(pred[1, 0])), True


def find_marker_centroid(
    hsv_frame: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    min_area: int = 40,
    exclude_center: tuple[int, int] | None = None,
    exclude_radius: int = 0,
) -> tuple[int, int] | None:
    mask = cv2.inRange(hsv_frame, lower, upper)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)

    # 把 TIP 周圍挖黑，避免淺綠貼紙的陰影被 BASE 誤認！
    if exclude_center is not None and exclude_radius > 0:
        cv2.circle(mask, exclude_center, exclude_radius, 0, -1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None

    moments = cv2.moments(largest)
    if moments["m00"] == 0:
        return None

    return int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])


def draw_dashboard(
    width: int,
    bar_height: int,
    strikes: int,
    elevation_deg: float | None,
    speed_px_s: float,
    peak_speed: float,
    state: str,
    is_kalman_active: bool,
    speed_history: deque[float],
) -> np.ndarray:
    """Create a dark telemetry bar with KPIs on the left and a live velocity plot on the right."""
    panel = np.full((bar_height, width, 3), (24, 24, 28), dtype=np.uint8)
    cv2.line(panel, (0, 0), (width, 0), (70, 70, 80), 2)

    # Left side: Telemetry Metrics
    cv2.putText(panel, f"STRIKES: {strikes}", (30, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 220, 255), 2)

    elev_str = f"{elevation_deg:5.1f} deg" if elevation_deg is not None else "  --  "
    cv2.putText(panel, f"Elevation: {elev_str}", (30, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (230, 230, 230), 2)
    cv2.putText(panel, f"Tip Speed: {speed_px_s:6.0f} px/s", (30, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100, 255, 140), 2)

    cv2.putText(panel, f"Last Peak: {peak_speed:6.0f} px/s", (360, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 190, 80), 2)
    cv2.putText(panel, f"Phase: {state}", (360, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 255), 2)

    status_text = "TRACKING: KALMAN PREDICTED" if is_kalman_active else "TRACKING: LOCKED (HSV)"
    status_color = (0, 140, 255) if is_kalman_active else (100, 255, 140)
    cv2.putText(panel, status_text, (360, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

    # Right side: Live Tip Velocity Plot
    plot_x0 = int(width * 0.56)
    plot_x1 = width - 30
    plot_y0 = 22
    plot_y1 = bar_height - 20
    plot_w = plot_x1 - plot_x0
    plot_h = plot_y1 - plot_y0

    cv2.rectangle(panel, (plot_x0, plot_y0), (plot_x1, plot_y1), (38, 38, 45), -1)
    cv2.rectangle(panel, (plot_x0, plot_y0), (plot_x1, plot_y1), (80, 80, 95), 1)
    cv2.putText(panel, "Tip Velocity (px/s)", (plot_x0 + 10, plot_y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 190), 1)

    max_plot_speed = 4500.0
    if len(speed_history) >= 2:
        pts = []
        n = len(speed_history)
        for idx, val in enumerate(speed_history):
            px = plot_x0 + int((idx / max(1, speed_history.maxlen - 1)) * plot_w)
            clamped = min(val, max_plot_speed)
            py = plot_y1 - int((clamped / max_plot_speed) * (plot_h - 25))
            pts.append((px, py))
        cv2.polylines(panel, [np.array(pts, dtype=np.int32)], False, (0, 210, 255), 2)

    return panel

def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def main():
    base_dir = Path(__file__).resolve().parent.parent
    input_path = base_dir / "videos" / "VID_20261220_014534.mp4"
    output_path = base_dir / "videos" / "output_v3.05.mp4"

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"Error: Could not open video at {input_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    bar_height = 155

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height + bar_height))

    tip_kf = PointKalmanFilter(max_lost_frames=6)
    base_kf = PointKalmanFilter(max_lost_frames=6)

    trail_length = 22
    tip_trail: deque[tuple[int, int]] = deque(maxlen=trail_length)
    speed_history: deque[float] = deque(maxlen=150)

    prev_tip: tuple[int, int] | None = None
    strike_count = 0
    swing_state = "READY"  # READY -> RAISED -> STRUCK
    current_swing_peak = 0.0
    last_strike_peak = 0.0
    last_theta: float | None = None
    last_len: float | None = None
    last_d_len: float = 0.0
    last_omega: float = 0.0
    base_len_ref: float | None = None
    prev_raw_tip: tuple[int, int] | None = None
    prev_raw_base: tuple[int, int] | None = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


        raw_tip = find_marker_centroid(hsv, TIP_LOWER, TIP_UPPER)
        # 8% of the previous frame tip
        exclude_r = int(height * 0.08)
        raw_base = find_marker_centroid(
            hsv,
            BASE_LOWER,
            BASE_UPPER,
            exclude_center=raw_tip,
            exclude_radius=exclude_r,
        )

        if raw_tip is not None and raw_base is not None:
            dx, dy = raw_tip[0] - raw_base[0], raw_tip[1] - raw_base[1]
            curr_len = math.hypot(dx, dy)
            curr_theta = math.atan2(dy, dx)

            if last_theta is not None:
                last_omega = wrap_angle(curr_theta - last_theta)
            if last_len is not None:
                last_d_len = 0.3 * (curr_len - last_len)

            last_theta = curr_theta
            last_len = curr_len if last_len is None else (
                        0.7 * last_len + 0.3 * curr_len)
            base_len_ref = last_len if base_len_ref is None else (
                        0.95 * base_len_ref + 0.05 * curr_len)
            tip_pt, base_pt, is_pred = raw_tip, raw_base, False

        elif raw_tip is not None and raw_base is None and last_theta is not None and last_len is not None:
            if prev_raw_tip is not None:
                nx, ny = -math.sin(last_theta), math.cos(last_theta)
                d_perp = (
                    (raw_tip[0] - prev_raw_tip[0]) * nx + (
                            raw_tip[1] - prev_raw_tip[1]) * ny
                )
                d_theta = d_perp / (4.2 * last_len)
            else:
                d_theta = last_omega

            last_theta = wrap_angle(last_theta + d_theta)
            last_omega = d_theta
            last_len = float(
                np.clip(last_len + last_d_len, base_len_ref * 0.85, base_len_ref * 1.15)
            )
            last_d_len *= 0.5

            base_pt = (
                int(raw_tip[0] - last_len * math.cos(last_theta)),
                int(raw_tip[1] - last_len * math.sin(last_theta)),
            )
            tip_pt, is_pred = raw_tip, True

        elif raw_base is not None and raw_tip is None and last_theta is not None and last_len is not None:
            if prev_raw_base is not None:
                nx, ny = -math.sin(last_theta), math.cos(last_theta)
                d_perp = (
                    (raw_base[0] - prev_raw_base[0]) * nx + (
                            raw_base[1] - prev_raw_base[1]) * ny
                )
                d_theta = d_perp / (2.0 * last_len)
            else:
                d_theta = last_omega

            last_theta = wrap_angle(last_theta + d_theta)
            last_omega = d_theta
            last_len = float(
                np.clip(last_len + last_d_len, base_len_ref * 0.85, base_len_ref * 1.15)
            )
            last_d_len *= 0.5

            tip_pt = (
                int(raw_base[0] + last_len * math.cos(last_theta)),
                int(raw_base[1] + last_len * math.sin(last_theta)),
            )
            base_pt, is_pred = raw_base, True

        else:
            # 兩點都失聯，或尚未初始化完成
            tip_pt, base_pt, is_pred = raw_tip, raw_base, False

        prev_raw_tip = raw_tip
        prev_raw_base = raw_base

        # 銜接你後面原本的畫圓與儀表板變數
        tip_pred = is_pred and (raw_tip is None)
        base_pred = is_pred and (raw_base is None)
        kalman_active = is_pred


        speed_px_s = 0.0
        if tip_pt is not None:
            tip_trail.appendleft(tip_pt)
            if prev_tip is not None:
                dist = math.hypot(tip_pt[0] - prev_tip[0], tip_pt[1] - prev_tip[1])
                speed_px_s = dist * fps
            prev_tip = tip_pt

            # Green solid dot for HSV detection; hollow orange ring when Kalman is predicting
            if tip_pred:
                cv2.circle(frame, tip_pt, 10, (0, 140, 255), 3)
            else:
                cv2.circle(frame, tip_pt, 8, (0, 255, 0), -1)
        else:
            prev_tip = None

        speed_history.append(speed_px_s)

        if base_pt is not None:
            if base_pred:
                cv2.circle(frame, base_pt, 10, (0, 140, 255), 3)
            else:
                cv2.circle(frame, base_pt, 8, (255, 100, 0), -1)

        elevation_deg = None
        if tip_pt is not None and base_pt is not None:
            line_color = (0, 165, 255) if kalman_active else (0, 255, 255)
            cv2.line(frame, base_pt, tip_pt, line_color, 4)

            # Elevation relative to horizontal (0 deg = horizontal, +90 deg = pointing straight up)
            dx = abs(tip_pt[0] - base_pt[0])
            dy = base_pt[1] - tip_pt[1]
            elevation_deg = math.degrees(math.atan2(dy, dx))

            # Strike Counter State Machine
            if elevation_deg > 50.0:
                if swing_state != "RAISED":
                    swing_state = "RAISED"
                    current_swing_peak = speed_px_s
                else:
                    current_swing_peak = max(current_swing_peak, speed_px_s)
            elif swing_state == "RAISED":
                current_swing_peak = max(current_swing_peak, speed_px_s)
                if elevation_deg < 20.0:
                    strike_count += 1
                    last_strike_peak = current_swing_peak
                    swing_state = "STRUCK"

        # Draw motion trail
        for i in range(1, len(tip_trail)):
            thickness = max(1, int(np.sqrt(trail_length / float(i + 1)) * 2.5))
            cv2.line(frame, tip_trail[i - 1], tip_trail[i], (0, 180, 255), thickness)

        dashboard = draw_dashboard(
            width=width,
            bar_height=bar_height,
            strikes=strike_count,
            elevation_deg=elevation_deg,
            speed_px_s=speed_px_s,
            peak_speed=last_strike_peak,
            state=swing_state,
            is_kalman_active=kalman_active,
            speed_history=speed_history,
        )

        combined = np.vstack((frame, dashboard))
        out.write(combined)

        preview = cv2.resize(combined, (960, int(960 * (height + bar_height) / width)))
        cv2.imshow("Kendo Tracker v3 (Q to quit)", preview)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Done! v2 output saved to: {output_path}")


if __name__ == "__main__":
    main()