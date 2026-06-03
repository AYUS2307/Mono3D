import numpy as np
from filterpy.kalman import KalmanFilter
import config

class ObjectTracker3D:
    def __init__(self):
        # Dictionary mapping active ByteTrack track IDs to Kalman Filter instances
        self.filters = {}
        # Dictionary tracking last update frame numbers to prune inactive models
        self.last_seen = {}
        self.current_frame = 0

    def create_filter(self, init_pos):
        """
        Creates and configures a 6-state 3D Kalman Filter.
        State vector: x = [X, Y, Z, vx, vy, vz]^T
        """
        kf = KalmanFilter(dim_x=6, dim_z=3)
        dt = config.DT
        
        # State: position (X, Y, Z) and velocity (vx, vy, vz)
        kf.x = np.array([init_pos[0], init_pos[1], init_pos[2], 0.0, 0.0, 0.0])
        
        # State Transition Matrix F (Constant Velocity Model)
        kf.F = np.array([
            [1.0, 0.0, 0.0,  dt,  0.0,  0.0],
            [0.0, 1.0, 0.0, 0.0,   dt,  0.0],
            [0.0, 0.0, 1.0, 0.0,  0.0,   dt],
            [0.0, 0.0, 0.0, 1.0,  0.0,  0.0],
            [0.0, 0.0, 0.0, 0.0,  1.0,  0.0],
            [0.0, 0.0, 0.0, 0.0,  0.0,  1.0]
        ])
        
        # Measurement Matrix H (we observe position X, Y, Z directly)
        kf.H = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        ])
        
        # State Covariance Matrix P
        kf.P = np.diag([1.0, 1.0, 1.0, 10.0, 10.0, 10.0])
        
        # Process Noise Covariance Matrix Q
        kf.Q = np.diag([0.05, 0.05, 0.05, 0.2, 0.2, 0.2])
        
        # Measurement Noise Covariance Matrix R
        kf.R = np.eye(3) * 0.1
        
        return kf

    def update(self, active_tracks_3d):
        """
        Updates active tracks with new 3D observations.
        active_tracks_3d: dict mapping {track_id: [X, Y, Z]}
        """
        self.current_frame += 1
        results = {}

        # 1. Update/Initialize filters for all active tracks
        for track_id, pos in active_tracks_3d.items():
            if track_id not in self.filters:
                self.filters[track_id] = self.create_filter(pos)
                
            kf = self.filters[track_id]
            # Perform prediction step
            kf.predict()
            # Perform measurement update step
            kf.update(np.array(pos))
            
            self.last_seen[track_id] = self.current_frame
            
            # Extract state values
            X, Y, Z, vx, vy, vz = kf.x
            
            # Calculate speed: v = sqrt(vx^2 + vy^2 + vz^2) in meters/second
            speed_mps = np.linalg.norm([vx, vy, vz])
            speed_kmh = speed_mps * 3.6  # Convert to km/h for dashboard display
            
            # Predict future trajectory path (10 frames forward)
            trajectory = []
            curr_state = kf.x.copy()
            for _ in range(10):
                curr_state = np.dot(kf.F, curr_state)
                trajectory.append((float(curr_state[0]), float(curr_state[1]), float(curr_state[2])))
                
            results[track_id] = {
                'position': [float(X), float(Y), float(Z)],
                'velocity': [float(vx), float(vy), float(vz)],
                'speed': float(speed_kmh),
                'trajectory': trajectory
            }

        # 2. Prune old/stale tracks to conserve RAM and memory limits
        stale_ids = []
        for track_id in list(self.filters.keys()):
            if self.current_frame - self.last_seen[track_id] > config.TRACK_MAX_LOST_FRAMES:
                stale_ids.append(track_id)
                
        for track_id in stale_ids:
            del self.filters[track_id]
            del self.last_seen[track_id]

        return results
