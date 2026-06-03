import config

def project_2d_to_3d(u, v, Z, fx=config.FOCAL_LENGTH_X, fy=config.FOCAL_LENGTH_Y, cx=config.OPTICAL_CENTER_X, cy=config.OPTICAL_CENTER_Y):
    """
    Projects 2D image coordinates (u, v) and depth Z to 3D camera coordinates (X, Y, Z).
    
    Equations:
        X = ((u - cx) * Z) / fx
        Y = ((v - cy) * Z) / fy
    
    Parameters:
        u: pixel column (X-axis in image plane)
        v: pixel row (Y-axis in image plane)
        Z: metric depth along camera optical axis (Z-axis in camera coordinates)
        
    Returns:
        (X, Y, Z) in meters
    """
    if Z <= 0:
        return 0.0, 0.0, 0.0
        
    X = ((u - cx) * Z) / fx
    Y = ((v - cy) * Z) / fy
    return float(X), float(Y), float(Z)
