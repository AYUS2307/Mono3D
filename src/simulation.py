import cv2
import numpy as np

class SyntheticSceneGenerator:
    """
    Generates synthetic road frames and mock vehicle tracking coordinates.
    Used as an automatic fallback when physical camera devices are unavailable.
    """
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.sim_frame_count = 0

    def generate_frame_and_tracks(self):
        """
        Generates one synthetic frame with road animations, projects simulated
        3D targets to 2D boxes, and outputs them alongside mock track lists.
        
        Returns:
            frame: np.ndarray frame representing the road perspective
            tracks: list of 2D coordinates [x1, y1, x2, y2, id, conf, class_id]
            active_tracks_3d: dict mapping {track_id: [X, Y, Z]}
        """
        self.sim_frame_count += 1
        
        # 1. Simulate 3D coordinates (X, Y, Z) in camera space
        # Car 1: Left lane, moving towards camera
        Z1 = 35.0 - (self.sim_frame_count * 0.20) % 30.0
        X1 = -2.0
        Y1 = 1.0  # Elevation relative to camera optical center

        # SUV 2: Right lane, moving away from camera
        Z2 = 8.0 + (self.sim_frame_count * 0.15) % 27.0
        X2 = 1.8
        Y2 = 1.0

        # 2. Project 3D coordinates back to 2D bounding boxes
        # Standard camera intrinsics calibration values:
        fx, fy = 718.0, 718.0
        cx, cy = 640.0, 360.0

        # Project Car 1 (1.7m width, 1.5m height)
        u1 = (X1 * fx) / Z1 + cx
        v1 = (Y1 * fy) / Z1 + cy
        W1 = (1.7 * fx) / Z1
        H1 = (1.5 * fy) / Z1

        # Project SUV 2 (1.8m width, 1.6m height)
        u2 = (X2 * fx) / Z2 + cx
        v2 = (Y2 * fy) / Z2 + cy
        W2 = (1.8 * fx) / Z2
        H2 = (1.6 * fy) / Z2

        # Format tracks: [x1, y1, x2, y2, id, conf, class_id] (class_id 2 = Car)
        tracks = [
            [u1 - W1 / 2, v1 - H1, u1 + W1 / 2, v1, 1, 0.95, 2],
            [u2 - W2 / 2, v2 - H2, u2 + W2 / 2, v2, 2, 0.98, 2]
        ]
        
        active_tracks_3d = {
            1: [X1, Y1, Z1],
            2: [X2, Y2, Z2]
        }

        # 3. Draw premium synthetic road scene
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:] = (18, 24, 20)  # Dark slate background color

        # Draw perspective road polygon
        road_pts = np.array([[610, 360], [670, 360], [1080, 720], [200, 720]], dtype=np.int32)
        cv2.fillPoly(frame, [road_pts], (36, 44, 40))

        # Draw lane markers with dynamic movement
        for y in range(360, 720, 20):
            shift_y = y + (self.sim_frame_count * 3) % 20
            w_factor = (shift_y - 360) / (720 - 360)
            
            # Center dashed lane divider
            cv2.line(frame, (640, int(shift_y)), (640, int(shift_y + 8 * w_factor)), (200, 200, 200), max(1, int(3 * w_factor)))
            # Left lane edge line
            lx = int(610 - (610 - 200) * w_factor)
            cv2.line(frame, (lx, int(shift_y)), (lx, int(shift_y + 15 * w_factor)), (79, 204, 0), max(1, int(2 * w_factor)))
            # Right lane edge line
            rx = int(670 + (1080 - 670) * w_factor)
            cv2.line(frame, (rx, int(shift_y)), (rx, int(shift_y + 15 * w_factor)), (79, 204, 0), max(1, int(2 * w_factor)))

        # Draw perspective terrain grid lines on the road shoulders (grass)
        for x_grid in range(-10, 11, 2):
            if x_grid == 0:
                continue
            # Ground is at Y = 1.5m below camera height axis
            u_z35 = (x_grid * fx) / 35.0 + cx
            v_z35 = (1.5 * fy) / 35.0 + cy
            u_z5 = (x_grid * fx) / 5.0 + cx
            v_z5 = (1.5 * fy) / 5.0 + cy
            cv2.line(frame, (int(u_z35), int(v_z35)), (int(u_z5), int(v_z5)), (30, 42, 34), 1)

        return frame, tracks, active_tracks_3d
