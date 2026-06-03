import torch
import numpy as np
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image
import config
import cv2

class MonocularDepthEstimator:
    def __init__(self, model_name=config.DEPTH_MODEL_NAME, device=config.DEVICE):
        self.device = device
        # Load HuggingFace processor and model configurations
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name)
        self.model.to(device)
        
        # Optimize model to half-precision FP16 on GPU (RTX 4050 6GB VRAM safety)
        if config.USE_FP16:
            self.model.half()
        
        self.model.eval()

    def estimate_depth_map(self, frame):
        """
        Generates a dense relative depth map from an input frame image.
        """
        # Convert OpenCV BGR to RGB PIL Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb_frame)
        
        # Process inputs
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Convert floating tensors to FP16 half precision to conserve VRAM
        if config.USE_FP16:
            inputs = {k: v.half() if torch.is_floating_point(v) else v for k, v in inputs.items()}
            
        # Inference Mode removes backpropagation graph overhead
        with torch.inference_mode():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth
            
        # Interpolate relative depth map back to original input frame size
        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=image.size[::-1],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        
        depth_map = prediction.cpu().numpy()
        return depth_map

    def get_object_depth(self, depth_map, bbox, multiplier=config.DEPTH_MULTIPLIER):
        """
        Crops the object bounding box, extracts the median disparity and projects metric depth.
        """
        x1, y1, x2, y2 = map(int, bbox)
        h, w = depth_map.shape
        
        # Bound the crop coordinates strictly within frame limits
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
            
        # Crop target object region
        crop = depth_map[y1:y2, x1:x2]
        if crop.size == 0:
            return 0.0
            
        # Extract median relative depth value (disparity)
        median_disp = np.median(crop)
        
        # Convert relative disparity (d) to metric depth (Z = scale / d)
        # We enforce a positive boundary of 1e-3 to prevent negative depths or division by zero
        stable_disp = max(1e-3, float(median_disp))
        depth_z = multiplier / stable_disp
        return depth_z
