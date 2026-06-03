import sys
import numpy as np

# Add project path to python module search space
sys.path.append('.')

from src.projection import project_2d_to_3d
from src.prediction import ObjectTracker3D
from src.detection import ObjectDetectorTracker
from src.depth import MonocularDepthEstimator
import config

def test_projection_math():
    print("Testing 2D to 3D Camera Projection Math...")
    
    # 1. Optical Center Test (should project directly down the Z optical axis)
    u, v, Z = config.OPTICAL_CENTER_X, config.OPTICAL_CENTER_Y, 10.0
    X, Y, Z_out = project_2d_to_3d(u, v, Z)
    assert np.isclose(X, 0.0) and np.isclose(Y, 0.0), f"Center optical projection failed: X={X}, Y={Y}"
    print(f"  Center: ({u}, {v}, Z={Z}m) -> ({X:.3f}, {Y:.3f}, {Z_out:.3f}) [PASS]")

    # 2. Positive X Displacement (u shifted right by fx pixels)
    u_shifted = config.OPTICAL_CENTER_X + config.FOCAL_LENGTH_X
    X, Y, Z_out = project_2d_to_3d(u_shifted, v, Z)
    assert np.isclose(X, Z), f"Focal shift projection failed: X={X}, expected={Z}"
    print(f"  Shifted Right: ({u_shifted}, {v}, Z={Z}m) -> ({X:.3f}, {Y:.3f}, {Z_out:.3f}) [PASS]")

    print("Projection Math Verification Successful!\n")

def test_kalman_filter():
    print("Testing 3D Kalman Filter Tracking & Forecasting...")
    tracker = ObjectTracker3D()
    
    # Simulate a constant velocity object moving along X and Z coordinates
    # Initial position: (0, 0, 10)
    # Velocity: dx = 3m/s (or 0.1m per frame at 30 FPS)
    init_pos = [0.0, 0.0, 10.0]
    track_id = 1
    
    # Perform updates across 60 frames
    for f in range(60):
        observed_x = 0.1 * f
        observed_y = 0.0
        observed_z = 10.0
        
        # update receives dictionary mapping {track_id: [X, Y, Z]}
        results = tracker.update({track_id: [observed_x, observed_y, observed_z]})
        
    res = results[track_id]
    pos = res['position']
    vel = res['velocity']
    speed = res['speed']
    traj = res['trajectory']

    # Verify that the tracker correctly filters position close to observation
    assert np.isclose(pos[0], 5.9, atol=0.15), f"Estimated X position incorrect: {pos[0]}"
    # Verify estimated velocity (should stabilize near 3.0 m/s)
    estimated_vx = vel[0]
    assert np.isclose(estimated_vx, 3.0, atol=0.5), f"Estimated X velocity incorrect: {estimated_vx}"
    
    print(f"  Pos: {pos}")
    print(f"  Vel: {vel} m/s (Speed: {speed:.2f} km/h)")
    print(f"  Predicted Future trajectory path (first 3 steps): {traj[:3]}")
    
    # Verify forecast trend (positions should continue linearly)
    assert traj[0][0] > pos[0], "Forecast direction incorrect (X coordinates should increase)"
    print("Kalman Filter Tracking Verification Successful!\n")
def test_synthetic_simulation():
    print("Testing Synthetic Scene Generator...")
    from src.simulation import SyntheticSceneGenerator
    generator = SyntheticSceneGenerator()
    frame, tracks, active_tracks_3d = generator.generate_frame_and_tracks()
    
    # Verify generator output structure
    assert frame.shape == (720, 1280, 3), f"Unexpected frame shape: {frame.shape}"
    assert len(tracks) > 0, "Expected tracks to contain simulated vehicle entities"
    assert len(active_tracks_3d) > 0, "Expected 3D track positions dictionary"
    # Inspect track fields [x1, y1, x2, y2, id, conf, class_id]
    for track in tracks:
        assert len(track) == 7, f"Expected 7 attributes in track elements, got {len(track)}"
        
    print("Synthetic Scene Generator Verification Successful!\n")

def test_visualization():
    print("Testing Plotly 3D Visualization Map Maker...")
    from src.visualization import create_3d_trajectory_map
    
    # Mock some 3D tracks returned from predictions/Kalman filter
    mock_tracks_3d = {
        1: {
            'position': [1.5, 0.0, 15.0],
            'trajectory': [[1.5, 0.0, 15.2], [1.5, 0.0, 15.4]],
            'speed': 45.0
        }
    }
    
    fig = create_3d_trajectory_map(mock_tracks_3d)
    assert fig is not None, "Plotly figure object cannot be None"
    # Ensure camera trace and vehicle trace were added
    assert len(fig.data) >= 2, f"Expected at least 2 trace items, got {len(fig.data)}"
    
    print("Plotly 3D Visualization Map Maker Verification Successful!\n")

if __name__ == "__main__":
    test_projection_math()
    test_kalman_filter()
    test_synthetic_simulation()
    test_visualization()
    print("All System Pipeline Math Tests Completed Successfully!")
