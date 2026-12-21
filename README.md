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