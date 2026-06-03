# Real-Time Monocular 3D Object Detection & Temporal Tracking Pipeline

A hardware-optimized, Python-based perception pipeline designed to process a monocular 2D camera feed, estimate target depths, project detections into 3D camera-space coordinates, track objects temporally, and forecast their trajectory paths.

Designed for resource-constrained systems (e.g., RTX 4050 6GB VRAM, limited RAM/Storage), this pipeline features multi-threaded ingestion/inference queues and an automatic fallback to a high-fidelity synthetic highway simulation when live video devices are unavailable.

> [!NOTE]  
> A compile-ready LaTeX version of this documentation containing mathematical typesetting is available at [README.tex](file:///d:/mono3d_tracker/README.tex).

---

## 🏗️ Pipeline Architecture & Data Flow

The system separates processing tasks into distinct, clean components:

```mermaid
graph TD
    App[app.py - Streamlit UI] --> Pipeline[main.py - Pipeline Orchestrator]
    App --> Visual[src/visualization.py - Plotly 3D Map Maker]
    Pipeline --> Ingest[VideoIngestionThread]
    Pipeline --> Inference[PipelineInferenceThread]
    Inference --> Detect[src/detection.py - YOLOv8 & BYTETracker]
    Inference --> Depth[src/depth.py - Depth-Anything-V2]
    Inference --> Projection[src/projection.py - 2D-to-3D Projection]
    Inference --> Prediction[src/prediction.py - 3D Kalman Filter]
    Inference --> Sim[src/simulation.py - Synthetic Scene Generator]
```

1. **Ingestion Thread**: Reads camera or video frames at configured framerates and pushes resized inputs (1280 x 720 pixels) to a bounded queue.
2. **Inference Thread**: 
   - **Depth Mapping**: Performs forward-pass depth estimation.
   - **2D Bounding Box Tracking**: Runs object detection and associates labels across frames.
   - **3D Coordinates & Prediction**: Combines box positions with estimated depth values, projects them to 3D space, updates Kalman Filters, and generates forecasted paths.
3. **Streamlit UI**: Renders the output stream overlay frame alongside an interactive, camera-space Plotly 3D scatter plot of active targets.

---

## 🧮 Logic & Mathematical Foundations

This pipeline integrates computer vision geometry and state estimation dynamics. Below is each core equation presented in clean programming-style plain text.

### 1. Relative Disparity to Metric Depth Conversion
Monocular depth networks output relative depth maps where pixel values represent relative disparity (d). To scale this into metric distance (Z, in meters) along the optical axis, we extract the median disparity from the cropped bounding box region of the target:

```text
Z = DEPTH_MULTIPLIER / max(0.001, median(disparity))
```

*   **median(disparity)**: Calculated over the target bounding box region to provide spatial robustness against outliers.
*   **DEPTH_MULTIPLIER**: Calibration scale factor (default: 15.0) mapping relative network scales to metric meters.
*   **0.001 (epsilon)**: Safety boundary floor to prevent division-by-zero or negative distance estimates.

---

### 2. 2D-to-3D Perspective Projection
Using a pinhole camera model, we map 2D image coordinates (u, v) and the estimated metric depth Z to 3D coordinates (X, Y, Z) in camera coordinate space:

```text
X = ((u - cx) * Z) / fx
Y = ((v - cy) * Z) / fy
```

Where:
*   **u, v**: Pixel column and row of the object's bounding box center.
*   **fx, fy**: Focal lengths of the camera sensor in pixels (configured in config.py).
*   **cx, cy**: Principal point (optical center) coordinates of the image plane in pixels.
*   **X, Y, Z**: Projected 3D coordinate vectors (in meters) relative to the camera origin (0, 0, 0).

---

### 3. 3D Kalman Filter State Tracking & Path Forecasting
To model motion over time and smooth out sensor noise, the tracker maintains a 6-state linear Kalman Filter for each tracked entity.

#### State Vector (x)
Represents 3D position and velocity:

```text
State vector x = [
  X,   # 3D position along lateral axis (meters)
  Y,   # 3D position along elevation axis (meters)
  Z,   # 3D position along depth axis (meters)
  Vx,  # velocity along lateral axis (meters/second)
  Vy,  # velocity along elevation axis (meters/second)
  Vz   # velocity along depth axis (meters/second)
]
```

#### State Transition Matrix (F)
Constructed under a Constant Velocity Model to compute the next state based on time step (dt):

```text
F = [
  [1.0,  0.0,  0.0,   dt,  0.0,  0.0],  # X_new = X + Vx * dt
  [0.0,  1.0,  0.0,  0.0,   dt,  0.0],  # Y_new = Y + Vy * dt
  [0.0,  0.0,  1.0,  0.0,  0.0,   dt],  # Z_new = Z + Vz * dt
  [0.0,  0.0,  0.0,  1.0,  0.0,  0.0],  # Vx_new = Vx
  [0.0,  0.0,  0.0,  0.0,  1.0,  0.0],  # Vy_new = Vy
  [0.0,  0.0,  0.0,  0.0,  0.0,  1.0]   # Vz_new = Vz
]
```
*Where dt = 1 / 30.0 seconds (matching 30 FPS video step inputs).*

#### Measurement Matrix (H)
Since we directly observe 3D position (X, Y, Z) from the depth-projection pipeline, we map the 6D state to 3D observations:

```text
H = [
  [1.0,  0.0,  0.0,  0.0,  0.0,  0.0],  # maps state to observed X
  [0.0,  1.0,  0.0,  0.0,  0.0,  0.0],  # maps state to observed Y
  [0.0,  0.0,  1.0,  0.0,  0.0,  0.0]   # maps state to observed Z
]
```

#### Filter Dynamics
The filter updates coordinates through predict and update stages:

```text
1. Predict Step (Project state and uncertainty forward):
   x_pred = F * x
   P_pred = F * P * F_transpose + Q

2. Update Step (Incorporate new 3D observation measurements):
   y = z - H * x_pred                    (Residual difference)
   S = H * P_pred * H_transpose + R      (System covariance)
   K = P_pred * H_transpose * inverse(S) (Kalman gain matrix)
   x_new = x_pred + K * y                (New state estimate)
   P_new = (I - K * H) * P_pred          (New error covariance)
```

Where:
*   **z**: Measured 3D position vector [X, Y, Z] from depth projection.
*   **P**: State error covariance matrix (uncertainty of state estimate).
*   **Q**: Process noise covariance matrix (system dynamic uncertainty).
*   **R**: Measurement noise covariance matrix (sensor reading uncertainty).
*   **I**: Identity matrix.

#### Future Path Forecasting
We project the state vector forward by n frames using repeated matrix multiplication of the transition matrix:

```text
x_future = F^n * x
```
(For example, multiplying the state by F ten times to predict a 10-frame future trajectory).

---

## ⚡ Hardware Optimizations (6GB VRAM & Limited RAM)

1. **FP16 Half-Precision Execution**:
   The `Depth-Anything-V2-Small` model is loaded and processed in float16 half precision (`model.half()`), halving GPU VRAM requirements and speeding up tensor computation on the RTX 4050.
2. **Bounded Queues**:
   Queues are bounded to a maximum size of 2 (`QUEUE_MAXSIZE = 2`). If the ingestion thread runs faster than the GPU inference step, excess frames are discarded to prevent memory bloat and CPU-starvation.
3. **Selective Deep Learning (Simulation Fallback)**:
   If video devices or sample streams are unreachable, the system triggers the `SyntheticSceneGenerator`. This bypasses heavy CUDA model initialization entirely and replaces processing with high-performance mathematical perspective projection overlays, allowing application validation without taxing hardware.
4. **VRAM Flushing**:
   `torch.cuda.empty_cache()` is called during startup and shutdown sequences to release unused memory allocations to the OS.

---

## 💼 Real-World Industrial Use Cases

### 1. Advanced Driver Assistance Systems (ADAS) & Safe Autonomy
- **Description**: Monocular camera setups are significantly cheaper than multi-LiDAR / Radar configurations.
- **Application**: Compact vehicles can run monocular networks on embedded processors to compute camera-space distances and velocities of surrounding vehicles, executing automatic emergency braking or lane-keep guidance based on Kalman path forecasts.

### 2. Intelligent Transportation Systems (ITS) & Smart Cities
- **Description**: Existing municipal infrastructure relies heavily on fixed 2D traffic cameras.
- **Application**: Upgrading cameras with this monocular 3D tracking pipeline enables cities to automatically measure vehicle speed profiles, detect tailgating incidents, monitor congestion lanes in 3D camera space, and log traffic patterns without deploying physical road sensors.

### 3. Drone Navigation & Collision Avoidance (UAVs)
- **Description**: Drones are highly payload-sensitive; carrying heavy active sensors (like LiDAR) reduces flight time.
- **Application**: A lightweight monocular camera running this pipeline allows a drone to calculate the relative position of obstacles in 3D, predict trajectory intersections, and dynamically plan collision-free flight paths.

### 4. Warehouse Robotics & AGVs (Automated Guided Vehicles)
- **Description**: Factory floors require robots to navigate around humans and other moving equipment.
- **Application**: Monocular tracking pipelines enable warehouse robots to estimate target coordinates, differentiate static shelves from moving operators, and predict trajectories to ensure safe, cooperative workspace traversal.

---

## 🚀 Setup & Execution

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Run Verification Script**:
   Validate equations, Kalman Filter updates, simulated scene projections, and Plotly trace structures:
   ```bash
   python verify_math.py
   ```
3. **Launch the Dashboard**:
   ```bash
   streamlit run app.py
   ```
   *Open `http://localhost:8501` to view the dual-view interface.*
