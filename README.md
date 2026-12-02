# 應用特徵式知識蒸餾技術提升 YOLOv11-OBB 辨識效能之機械手臂抓取系統

**Feature-based Knowledge Distillation for YOLOv11-OBB in a Vision-Guided Robotic Pick-and-Place System**

---

## Overview

A top-down camera detects red, green and blue blocks with YOLOv11-OBB. Pixel coordinates are undistorted (Zhang's calibration) and mapped to robot coordinates with a 9-point homography, and a WLKATA Mirobot picks, aligns and sorts the blocks. Feature-based knowledge distillation (YOLOv11s-OBB → YOLOv11n-OBB) improves the lightweight student model so it can run on a Raspberry Pi 4.

## Hardware

| Item | Model |
|---|---|
| Robot arm | WLKATA Mirobot 6-axis arm with suction cup |
| Camera | Logitech C270, top-down view (3D-printed mount) |
| Edge device | Raspberry Pi 4 |
| Training | Google Colab (Tesla T4); local laptop with RTX 4050 |

## Repository Structure

Run the steps in order to reproduce the whole system:

```
├── step1_camera_calibration/     Zhang's calibration: chessboard images → camera intrinsics and distortion
├── step2_dataset/                Capture training images
├── step3_training/               Colab training log: teacher/student training and knowledge distillation
├── step4_hand_eye_calibration/   Hand-eye calibration: 9 pixel points → homography matrix H
├── step5_robot_experiment/       Robot pick-and-place experiment (30-frame average), saved as CSV
├── step6_deploy_pi/              Raspberry Pi demo
└── requirements.txt              Python dependencies
```

`calib/` (calibration files) and `dataset/` (captured images) are created automatically when the scripts run. Create `models/` yourself (see Step 3).

## Environment Setup

1. Download this repo (green **Code** button → **Download ZIP**) and unzip it.
2. Open **Anaconda Prompt**, go to the unzipped folder, and create an environment:
   ```bash
   conda create -n yolo-env1 python=3.11 -y
   conda activate yolo-env1
   ```
3. If you have an NVIDIA GPU, install the CUDA version of PyTorch first, using the command from [pytorch.org](https://pytorch.org/get-started/locally/) for your system. Without this step, PyTorch runs on the CPU only (slower, but it still works).
4. Install the other dependencies:
   ```bash
   pip install -r requirements.txt
   ```

Run each step below with the commands in Anaconda Prompt (with `yolo-env1` activated), or install Spyder in this environment (`conda install spyder`), open the script, and press **F5**.

## Usage

### Step 1: Camera Calibration (Zhang's Method)
Scripts: [`capture_chessboard.py`](step1_camera_calibration/capture_chessboard.py), [`zhang_calibration.py`](step1_camera_calibration/zhang_calibration.py)
```bash
python step1_camera_calibration/capture_chessboard.py   # Press Space to capture; take ~20 chessboard images from different angles
python step1_camera_calibration/zhang_calibration.py    # Outputs calib/camera_calib_data.npz
```
The chessboard has 8×6 inner corners and 20 mm squares; change these at the top of `zhang_calibration.py`.

### Step 2: Dataset Collection
Script: [`collect_images.py`](step2_dataset/collect_images.py)
```bash
python step2_dataset/collect_images.py                  # Images are saved to dataset/images/
```
Label rotated bounding boxes with [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling). Classes: red, green, blue.

### Step 3: Training and Knowledge Distillation (Google Colab)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ericchu915/YOLOv11-OBB-KD-Robot-Grasping/blob/main/step3_training/Train_YOLO11_OBB_KD.ipynb)

Open [`step3_training/Train_YOLO11_OBB_KD.ipynb`](step3_training/Train_YOLO11_OBB_KD.ipynb), select a T4 GPU, and run the cells from top to bottom.
The default parameters reproduce the final model. All combinations tested in this project (teacher s/m/l, dis 0.5–4.0, seed 0–2) are listed in the comments of the parameter cell (Section 4); edit that cell to reproduce them.
After training, the notebook downloads a zip of the trained models. Create a `models/` folder in the repo root and put the extracted `KD_s_dis2.0_seed0.pt` in it. Steps 4 and 5 load this file.

### Step 4: Hand-Eye Calibration (9-Point Homography)
Scripts: [`pick_9_points.py`](step4_hand_eye_calibration/pick_9_points.py), [`compute_homography.py`](step4_hand_eye_calibration/compute_homography.py)
```bash
python step4_hand_eye_calibration/pick_9_points.py      # Click the block center at each of the 9 positions in order
python step4_hand_eye_calibration/compute_homography.py # Outputs calib/homography_matrix.npy
```
Paste the `pts_pixel` printed by `pick_9_points.py` into `compute_homography.py`. `pts_robot` holds the robot coordinates (mm) of the 9 positions.

### Step 5: Robot Pick-and-Place Experiment
Script: [`experiment_log.py`](step5_robot_experiment/experiment_log.py)
```bash
python step5_robot_experiment/experiment_log.py
```
Each round averages YOLO detections over 30 frames, then picks, aligns and places the blocks in the order red → blue → green. Position and angle errors, inference time and FPS are saved to CSV. Set the arm's serial port with `COM_PORT` at the top of the file.

### Step 6: Raspberry Pi Demo
Scripts: [`pi_sort_demo.py`](step6_deploy_pi/pi_sort_demo.py), [`pi_sort_demo_log.py`](step6_deploy_pi/pi_sort_demo_log.py)

Install the same dependencies on the Raspberry Pi:
```bash
pip install -r requirements.txt
```

Copy `pi_sort_demo.py` and the following files to the Raspberry Pi. **All of them are required to run the demo:**
- Camera calibration: `calib/camera_calib_data.npz` → `~/Desktop/`
- Homography matrix: `calib/homography_matrix.npy` → `~/Desktop/`
- Model weights: `models/KD_s_dis2.0_seed0.pt` → `~/Desktop/dataset2/models/`

These paths are set at the top of the script; change them there if you use a different folder. The arm's serial port is set by `PORT = '/dev/ttyUSB0'`. Then run:
```bash
python3 pi_sort_demo.py        # Picks and sorts a block once it stays still in the pick area
python3 pi_sort_demo_log.py    # Same as above, and also logs inference speed, CPU usage and temperature
```

## References

- The training workflow is based on [Train-and-Deploy-YOLO-Models](https://github.com/EdjeElectronics/Train-and-Deploy-YOLO-Models) by Evan Juras (EJ Technology Consultants), licensed under Apache-2.0.
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and its [knowledge distillation feature](https://docs.ultralytics.com/guides/knowledge-distillation).
- [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling): rotated bounding box annotation tool.
- Z. Zhang, "A flexible new technique for camera calibration," *IEEE TPAMI*, 2000.
