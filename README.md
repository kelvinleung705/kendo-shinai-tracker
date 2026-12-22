# 🥋 Kendo Shinai Computer Vision Tracker

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)

A lightweight, real-time computer vision pipeline designed to track Kendo shinai (bamboo sword) kinematics using a standard 30fps webcam. Built as an automated training assistant to visualize strike trajectories, blade angles, and prepare for future biomechanical form feedback (Men / Kote analysis).

## 🎥 Demo

![Shinai Tracking Demo](assets/demo_original.gif)![Shinai Tracking Demo](assets/demo.gif)

## 💡 Engineering Decisions & Challenges Solved

Instead of jumping straight to heavy Deep Learning models, this MVP prioritizes **low-latency CPU inference (>30 FPS)** and rapid iteration:

1. **Color-Space Engineering (HSV vs. RGB)**: Standard white tsuka/sakigawa blends into white backgrounds. By applying high-contrast markers and operating in the **HSV color space**, the tracker remains robust against indoor lighting variations.
2. **Noise Reduction**: Applied morphological operations (`MORPH_OPEN` & `MORPH_DILATE`) to eliminate false positives from bright background lamps and skin tones.
3. **Handling 30fps Motion Blur**: Fast Kendo strikes cause severe motion blur on consumer webcams. *(Note: Add Kalman Filter here once implemented!)*

## 🚀 Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/kendo-shinai-cv-tracker.git
   cd kendo-shinai-cv-tracker
   

## ⚡ v2.0 Update: Kalman Filter, Telemetry Dashboard & Motion Modeling

While v1.0 tracked clean HSV markers reliably, fast 60fps Kendo swings introduced brief motion-blur dropouts and occasional marker collisions (shadows on the tip marker triggering the darker base mask). v2.0 upgrades both the **tracking pipeline** and **visual telemetry**:

*(Tip: Replace with a short GIF showing the bottom telemetry bar & velocity spike!)*
![Kendo Tracker v2 Demo](assets/demo_v2.gif)

### What's New in v2.0

* **2D Constant-Velocity Kalman Filter (`PointKalmanFilter`)**:
  * Models each marker's state as $[x, y, v_x, v_y]$ with observed measurements $[x, y]$.
  * **High-Responsiveness Tuning**: Set higher velocity **process noise** (`8.0`) relative to **measurement noise** (`0.1`) so the filter adapts quickly to explosive downward strikes and sudden stops rather than lagging behind.
  * **Zero-Lag Detection Priority**: When HSV successfully locks onto a marker, the tracker trusts the exact raw measurement (`return measurement`) while updating Kalman state in the background; prediction acts strictly as a fallback when a marker drops out (`None`).
  * **Timeout Reset Guard**: Resets filter initialization after losing track beyond `max_lost_frames` to prevent stale velocity jumps upon re-acquisition.
* **Same-Frame Mask Exclusion**: Masks out a circular exclusion zone (8% of frame height) around the detected tip before searching for the base marker, preventing shadowed edges of the bright tip sticker from being misclassified as the darker middle marker.
* **Live Telemetry Dashboard & Strike State Machine**:
  * Added a dedicated bottom HUD bar (non-intrusive to the swing area) featuring a real-time scrolling **tip velocity plot** (`px/s`).
  * Normalized blade angle to intuitive **elevation** ($0^\circ$ = horizontal strike, $90^\circ$ = vertical raise) regardless of facing direction.
  * Implemented a `READY → RAISED → STRUCK` state machine to count strikes automatically and record peak swing velocity per strike.

### Engineering Lesson: Why Linear Kalman Wasn't Enough

Frame-by-frame analysis of high-speed swings revealed a key limitation of **independent linear Kalman filters** on circular strikes:
* At the **direction-reversal point** (top of *furikaburi*), the stale linear velocity of a lost `base` marker points slightly up/right even after the locked `tip` has already begun plunging down-left.
* Left decoupled, the predicted `base` drifts tangent to the arc and can flatten the estimated blade angle enough to trigger a false `STRUCK` phase transition.

**The Fix (v3.0 and 3.05 — Coupled Rigid-Body Estimation):**
Rather than letting both markers predict independently, missing-marker fallback now couples the two points using rigid-body geometry anchored to the detected marker:
* Computes instantaneous angular change directly from the **visible marker's perpendicular displacement** ($\Delta\theta_t = \frac{d_\perp}{r}$).
* Tracks blade segment length $L$ with EMA smoothing, damped length-change rate ($\dot{L}$), and safety clamping ($\pm 15\%$) to prevent HSV jitter from stretching or shrinking the shinai.
* v3 and v3.05 are just a parameter change on the blade ratio (blade segment length : shinai tip-to -point-of-rotation length) that represent in a more accurate manner

**Next Update (v3.5 - Dynamic blade ratio)**
* Because the point of rotation differs in different stage, and different types of strike (Men (面), Kote (小手), Dō (胴)). Dynamic blade ratio is needed to better represent the movement alongside with a better Coupled Rigid-Body Estimation.