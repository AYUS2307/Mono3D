import numpy as np
from ultralytics import YOLO
from boxmot.trackers.bbox.bytetrack.bytetrack import ByteTrack
import config

class ObjectDetectorTracker:
    def __init__(self, yolo_model_name=config.YOLO_MODEL_NAME, device=config.DEVICE):
        self.device = device
        # Load pre-trained YOLO model (default: yolov8n.pt for nano scale storage & memory)
        self.model = YOLO(yolo_model_name)
        self.model.to(device)
        
        # Initialize the BoxMOT ByteTrack tracker
        # Requires: track_thresh, match_thresh, track_buffer, frame_rate
        self.tracker = ByteTrack(
            track_thresh=0.25,
            match_thresh=0.8,
            track_buffer=config.TRACK_MAX_LOST_FRAMES,
            frame_rate=30
        )

    def process_frame(self, frame):
        """
        Runs object detection on a frame and updates the temporal tracker.
        Returns:
            tracks: list of tracking results in format:
                    [x1, y1, x2, y2, track_id, conf, class_id, index]
        """
        # Perform YOLO inference. half=True runs FP16 on GPU (low memory)
        results = self.model(frame, half=config.USE_FP16, verbose=False)[0]
        
        boxes = results.boxes
        if len(boxes) == 0:
            # If no objects are detected, we must still call the tracker to predict internal states
            tracks = self.tracker.update(np.empty((0, 6)), frame)
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy()
        
        # Format detections as expected by BoxMOT: [N, 6] -> [x1, y1, x2, y2, confidence, class_id]
        detections = np.hstack((xyxy, conf[:, np.newaxis], cls[:, np.newaxis]))
        
        # Update BYTETracker tracking lists
        tracks = self.tracker.update(detections, frame)
        # Returns: (M, 8) numpy array of tracks: [x1, y1, x2, y2, id, conf, class_id, index]
        return tracks
