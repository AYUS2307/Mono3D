import threading
import queue
import time
import cv2
import torch
import numpy as np

import config
from src.detection import ObjectDetectorTracker
from src.depth import MonocularDepthEstimator
from src.projection import project_2d_to_3d
from src.prediction import ObjectTracker3D
from src.simulation import SyntheticSceneGenerator

class VideoIngestionThread(threading.Thread):
    """
    Handles frame reading from video capture devices or local files in a separate thread.
    Automatically falls back to synthetic mode if the source cannot be opened.
    """
    def __init__(self, video_source, input_queue, shutdown_event):
        super().__init__()
        self.video_source = video_source
        self.input_queue = input_queue
        self.shutdown_event = shutdown_event
        self.cap = None

    def run(self):
        is_live = isinstance(self.video_source, int) or "rtsp" in str(self.video_source)
        is_simulation = False
        
        # Test connection to video source
        try:
            self.cap = cv2.VideoCapture(self.video_source)
            if not self.cap.isOpened():
                is_simulation = True
            else:
                ret, frame = self.cap.read()
                if not ret:
                    is_simulation = True
                    self.cap.release()
                    self.cap = None
                else:
                    # Reset stream position for video files
                    if not is_live:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        except Exception:
            is_simulation = True

        if is_simulation:
            print("[Warning] Video source unavailable. Falling back to Synthetic Simulation Mode.")
            
        fps = 30.0
        if self.cap and not is_simulation:
            file_fps = self.cap.get(cv2.CAP_PROP_FPS)
            if file_fps > 0 and not np.isnan(file_fps):
                fps = file_fps
            
        frame_delay = 1.0 / fps

        while not self.shutdown_event.is_set():
            t_start = time.perf_counter()
            
            if is_simulation:
                # Provide a blank frame to the queue; generator will fill the details
                frame_resized = np.zeros((720, 1280, 3), dtype=np.uint8)
            else:
                ret, frame = self.cap.read()
                if not ret:
                    if not is_live:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    else:
                        time.sleep(0.1)
                        continue
                frame_resized = cv2.resize(frame, (1280, 720))

            # Push tuple containing (frame, is_simulation_flag) to input queue
            try:
                self.input_queue.put((frame_resized, is_simulation), timeout=0.1)
            except queue.Full:
                pass

            # Regulate frame rate
            if is_simulation or not is_live:
                elapsed = time.perf_counter() - t_start
                sleep_time = max(0, frame_delay - elapsed)
                time.sleep(sleep_time)

        if self.cap:
            self.cap.release()


class PipelineInferenceThread(threading.Thread):
    """
    Processes raw input frames using YOLO, Depth-Anything-V2, and 3D projection.
    Uses SyntheticSceneGenerator to bypass model runs in simulation mode.
    """
    def __init__(self, input_queue, output_queue, shutdown_event):
        super().__init__()
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.shutdown_event = shutdown_event
        self.simulator = SyntheticSceneGenerator()

    def run(self):
        # Initialize GPU deep learning models inside the target execution thread
        detector = ObjectDetectorTracker()
        depth_estimator = MonocularDepthEstimator()
        tracker_3d = ObjectTracker3D()

        # Clean VRAM cache on start
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        while not self.shutdown_event.is_set():
            try:
                item = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            frame, is_sim = item

            if is_sim:
                # Bypasses hardware-heavy models and generates synthetic highway stream
                frame, tracks, active_tracks_3d = self.simulator.generate_frame_and_tracks()
                tracking_results = tracker_3d.update(active_tracks_3d)
            else:
                # 1. Monocular Depth Map Inference
                depth_map = depth_estimator.estimate_depth_map(frame)

                # 2. 2D Object Detection & Bbox Association Tracking
                tracks = detector.process_frame(frame)

                active_tracks_3d = {}
                for row in tracks:
                    x1, y1, x2, y2 = row[0:4]
                    track_id = int(row[4])

                    # Get object bbox center pixel coordinates
                    u = (x1 + x2) / 2.0
                    v = (y1 + y2) / 2.0

                    # Crop relative depth and convert to physical distance (meters)
                    Z = depth_estimator.get_object_depth(depth_map, [x1, y1, x2, y2])

                    # Project 2D coordinate centers and depths to 3D space
                    X, Y, Z = project_2d_to_3d(u, v, Z)
                    active_tracks_3d[track_id] = [X, Y, Z]

                # 3. Temporal 3D Tracking & Future Path Prediction
                tracking_results = tracker_3d.update(active_tracks_3d)

            # 4. Render Visual Overlays onto 2D Frame
            overlay_frame = frame.copy()
            for row in tracks:
                x1, y1, x2, y2 = map(int, row[0:4])
                track_id = int(row[4])
                
                if track_id in tracking_results:
                    res = tracking_results[track_id]
                    depth_z = res['position'][2]
                    speed_kmh = res['speed']

                    # Beautiful emerald green box highlighting detected target
                    color = (79, 204, 0)  # BGR Emerald Green
                    cv2.rectangle(overlay_frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Print stats label: ID | Depth | Speed
                    label = f"ID:{track_id} | Z:{depth_z:.1f}m | {speed_kmh:.1f}km/h"
                    cv2.putText(overlay_frame, label, (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

            # Push processed overlay frame and current 3D data dictionary to output queue
            try:
                self.output_queue.put((overlay_frame, tracking_results), timeout=0.1)
            except queue.Full:
                try:
                    self.output_queue.get_nowait()
                except queue.Empty:
                    pass
                self.output_queue.put((overlay_frame, tracking_results))

        # Clear VRAM cache on exit
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class Mono3DPerceptionPipeline:
    """
    Main Orchestrator pipeline managing threads and frame ingestion queues.
    """
    def __init__(self, video_source=0):
        self.video_source = video_source
        self.input_queue = queue.Queue(maxsize=config.QUEUE_MAXSIZE)
        self.output_queue = queue.Queue(maxsize=config.QUEUE_MAXSIZE)
        self.shutdown_event = threading.Event()
        
        self.ingest_thread = None
        self.inference_thread = None

    def start(self):
        self.shutdown_event.clear()
        self.ingest_thread = VideoIngestionThread(self.video_source, self.input_queue, self.shutdown_event)
        self.inference_thread = PipelineInferenceThread(self.input_queue, self.output_queue, self.shutdown_event)
        
        self.ingest_thread.start()
        self.inference_thread.start()

    def get_latest_output(self):
        """
        Non-blocking check to retrieve the latest processed frame data.
        """
        try:
            return self.output_queue.get_nowait()
        except queue.Empty:
            return None, None

    def stop(self):
        self.shutdown_event.set()
        if self.ingest_thread:
            self.ingest_thread.join()
        if self.inference_thread:
            self.inference_thread.join()
