import numpy as np

def calculate_movement(depth_frame, depth_scale=0.001):
    """
    Analyzes a 2D depth array to calculate the safest navigation command for the rover.
    The frame is split vertically into Left, Center, and Right zones.
    
    Args:
        depth_frame (numpy.ndarray): The raw depth frame from the RealSense camera (usually z16 format).
        depth_scale (float): Multiplier to convert raw depth pixel values to meters.
                             RealSense default is usually 0.001 (1 unit = 1 mm).
                             
    Returns:
        str: A navigation command ('FORWARD', 'TURN_LEFT', 'TURN_RIGHT', 'REVERSE', or 'STOP')
    """
    if depth_frame is None or depth_frame.size == 0:
        return 'STOP' # Fail-safe if camera drops frame
        
    height, width = depth_frame.shape
    
    # Split the frame horizontally into 3 equal vertical slices
    one_third = width // 3
    
    left_zone = depth_frame[:, :one_third]
    center_zone = depth_frame[:, one_third:2*one_third]
    right_zone = depth_frame[:, 2*one_third:]
    
    def get_avg_distance_meters(zone_array):
        """Calculates average distance in meters, ignoring 0 values (invalid depth)."""
        valid_pixels = zone_array[zone_array > 0]
        if valid_pixels.size == 0:
            return 0.0 # Assume blocked if the camera is blinded or too close
        return np.mean(valid_pixels) * depth_scale

    # Calculate average distance for each zone
    avg_left = get_avg_distance_meters(left_zone)
    avg_center = get_avg_distance_meters(center_zone)
    avg_right = get_avg_distance_meters(right_zone)
    
    print(f"[NAV DEBUG] Distances -> L: {avg_left:.2f}m | C: {avg_center:.2f}m | R: {avg_right:.2f}m")
    
    # Obstacle avoidance threshold
    SAFE_DISTANCE = 0.8
    
    # Navigation Logic Tree
    if avg_center >= SAFE_DISTANCE:
        return 'FORWARD'
    else:
        # The center path is blocked, evaluate alternative routes
        if avg_left < SAFE_DISTANCE and avg_right < SAFE_DISTANCE:
            # Boxed in: obstacles are closer than 0.8m in all 3 directions
            return 'REVERSE'
        elif avg_left > avg_right:
            # Left has more open space
            return 'TURN_LEFT'
        else:
            # Right has more open space
            return 'TURN_RIGHT'
