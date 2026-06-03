import os
import torch
import numpy as np

# Camera Intrinsics Matrix K (Pinhole camera model)
# Standard calibrated focal lengths and optical centers for 1280x720 video frames
FOCAL_LENGTH_X = 718.0
FOCAL_LENGTH_Y = 718.0
OPTICAL_CENTER_X = 640.0
OPTICAL_CENTER_Y = 360.0

K = np.array([
    [FOCAL_LENGTH_X, 0, OPTICAL_CENTER_X],
    [0, FOCAL_LENGTH_Y, OPTICAL_CENTER_Y],
    [0, 0, 1]
], dtype=np.float32)

# Hardware and Multi-threading configurations
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16 = DEVICE == "cuda"  # Leverage Float16 precision only on Nvidia GPUs
QUEUE_MAXSIZE = 2             # Constrain queues to prevent raw frames from bloating system RAM

# Model configuration paths
# Nano yolo model (only 12MB size) minimizes download time and disk footprint
YOLO_MODEL_NAME = "yolov8n.pt" 
# Small Depth-Anything V2 HF model yields good relative depth maps rapidly
DEPTH_MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"

# Metric scale mappings: Z = DEPTH_MULTIPLIER / (median_relative_depth + 1e-5)
# This maps inverse relative depth output (disparity) to realistic distance in meters
DEPTH_MULTIPLIER = 15.0

# Tracking properties
DT = 1.0 / 30.0               # Time step (sec) matching a standard 30 FPS video
TRACK_MAX_LOST_FRAMES = 30    # Automatically purge filters if an object is unseen for 1 second
MIN_TRACK_CONFIDENCE = 0.3    # Ignore tracks below this confidence
