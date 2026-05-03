import cv2
import numpy as np
import pyrealsense2 as rs

class Camera3D:
    def __init__(self, width=640, height=480, fps=30):
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = None
        self.align = None
        self.connected = False
        
        self.initialize_camera()

    def initialize_camera(self):
        """Initializes the RealSense pipeline and aligns depth to color."""
        try:
            self.pipeline = rs.pipeline()
            config = rs.config()
            
            # Check if any RealSense devices are actually connected before starting
            context = rs.context()
            if len(context.devices) == 0:
                raise RuntimeError("No RealSense devices found.")

            # Enable Color and Depth streams
            config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            
            # Start streaming
            self.pipeline.start(config)
            
            # Create an align object to align depth frames to color frames
            # This ensures that depth pixels exactly match the RGB pixels
            align_to = rs.stream.color
            self.align = rs.align(align_to)
            
            self.connected = True
            print("RealSense camera successfully initialized.")
            
        except RuntimeError as e:
            self.connected = False
            self.pipeline = None
            print(f"Error: RealSense camera disconnected or failed to initialize. Details: {e}")
        except Exception as e:
            self.connected = False
            self.pipeline = None
            print(f"Unexpected error initializing camera: {e}")

    def get_aligned_frames(self):
        """
        Retrieves the next frame set, aligns them, and returns (rgb_frame, depth_frame).
        Returns (None, None) if the camera is disconnected or fails.
        """
        if not self.connected or self.pipeline is None:
            return None, None
            
        try:
            # Wait for the next set of frames from the camera
            frames = self.pipeline.wait_for_frames()
            
            # Align the depth frame to the color frame
            aligned_frames = self.align.process(frames)
            
            # Extract aligned frames
            aligned_depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not aligned_depth_frame or not color_frame:
                return None, None
                
            # Convert images to numpy arrays
            depth_image = np.asanyarray(aligned_depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            return color_image, depth_image
            
        except RuntimeError as e:
            print(f"Frame Read Error: Camera likely disconnected during operation. ({e})")
            self.connected = False
            return None, None

    def stop(self):
        """Stops the RealSense pipeline gracefully."""
        if self.pipeline and self.connected:
            self.pipeline.stop()
            self.connected = False
            print("RealSense camera pipeline stopped.")

if __name__ == "__main__":
    # Simple test loop
    cam = Camera3D()
    if cam.connected:
        print("Test passed: Camera connected.")
        cam.stop()
    else:
        print("Test failed: Camera not found. Please connect the Intel RealSense device.")
