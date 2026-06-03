import streamlit as st
import cv2
import numpy as np
import time
import os

import config
from main import Mono3DPerceptionPipeline
from src.visualization import create_3d_trajectory_map

# 1. Page Configuration & Theme
st.set_page_config(
    page_title="Real-Time Monocular 3D Perception & Tracking",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enforce dark theme properties
st.markdown("""
    <style>
        .reportview-container {
            background: #030504;
        }
        .sidebar .sidebar-content {
            background: #070B09;
        }
        h1, h2, h3, h4, h5, h6, p, span {
            color: #FFFFFF;
        }
    </style>
""", unsafe_allow_html=True)

st.title("📹 Monocular 3D Perception & Trajectory Tracking Pipeline")
st.caption("RTX 4050 Hardware-Optimized • Monocular Depth-Anything-V2 + YOLOv8 + BYTETracker")

# 2. Sidebar Control Panel
st.sidebar.header("🎛️ Control Panel")

# Video Source Selector
video_source_type = st.sidebar.selectbox(
    "Select Video Source",
    options=["Local Webcam", "Video File Path"]
)

if video_source_type == "Local Webcam":
    video_source = st.sidebar.number_input("Webcam Device Index", min_value=0, max_value=5, value=0, step=1)
else:
    default_video = "sample.mp4"
    video_source = st.sidebar.text_input("Video File Path", value=default_video)
    # Warning check if file doesn't exist
    if not os.path.exists(video_source) and video_source == default_video:
        st.sidebar.warning(f"Default '{default_video}' not found. Enter your file path or use 'Local Webcam'.")

# Dynamic Parameter Adjusters
st.sidebar.subheader("📐 Depth Calibration")
depth_mult = st.sidebar.slider(
    "Metric Depth Multiplier",
    min_value=5.0,
    max_value=30.0,
    value=config.DEPTH_MULTIPLIER,
    step=1.0,
    help="Scale relative inverse depth outputs from Depth-Anything-V2 into realistic meters"
)
config.DEPTH_MULTIPLIER = depth_mult  # Dynamically update globally

# Statistics HUD
st.sidebar.subheader("📈 System Status")
fps_placeholder = st.sidebar.empty()
gpu_placeholder = st.sidebar.empty()

# 3. Pipeline Lifecycle Management
# Cache pipeline in streamlit session_state to prevent re-starting threads on page rerenders
if 'pipeline' not in st.session_state or st.session_state.current_source != video_source:
    # If a pipeline exists, shut it down cleanly before starting new source
    if 'pipeline' in st.session_state:
        st.session_state.pipeline.stop()
        
    st.session_state.pipeline = Mono3DPerceptionPipeline(video_source=video_source)
    st.session_state.pipeline.start()
    st.session_state.current_source = video_source

# Clean shutdown handler on exit
def cleanup():
    if 'pipeline' in st.session_state:
        st.session_state.pipeline.stop()

# 4. Main Panel Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🖥️ Processed 2D Camera Feed")
    image_placeholder = st.empty()

with col2:
    st.subheader("🌐 Interactive 3D Camera-Space Map")
    plot_placeholder = st.empty()

# Initialize frame rate counters
prev_time = time.perf_counter()

# Stream loop
try:
    while True:
        frame, tracks_3d = st.session_state.pipeline.get_latest_output()

        if frame is not None:
            # Measure frames per second
            curr_time = time.perf_counter()
            fps_val = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time

            # Update stats placeholders
            fps_placeholder.metric("Pipeline Frame Rate", f"{fps_val:.1f} FPS")
            gpu_placeholder.text(f"Device: {config.DEVICE.upper()}")

            # Render 2D Frame overlay image
            # OpenCV stores BGR, Streamlit expects RGB channels
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_placeholder.image(rgb_frame, use_column_width=True)

            # Generate Plotly 3D plot
            fig = create_3d_trajectory_map(tracks_3d)
            plot_placeholder.plotly_chart(fig, use_container_width=True)

        # Regulate processing interval to prevent CPU starvation
        time.sleep(0.01)

except KeyboardInterrupt:
    cleanup()
except Exception as e:
    st.error(f"Error in stream loop: {e}")
    cleanup()
