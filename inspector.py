import os
import cv2
import json
import time
from datetime import datetime
from ultralytics import YOLO

class Inspector:
    def __init__(self, model_path='yolov8_cracks.pt', log_file='defects_log.json'):
        """
        Initializes the AI defect detection module.
        Creates required directories and the local JSON log.
        """
        # Note: If yolov8_cracks.pt doesn't exist locally, YOLO might try to download 
        # a base model or fail. Ensure the custom weights are provided before field deployment.
        self.model = YOLO(model_path)
        self.log_file = log_file
        self.defects_dir = 'defects_images'
        
        # Ensure the directory for storing cropped defect images exists
        os.makedirs(self.defects_dir, exist_ok=True)
        
        # Initialize the local JSON log file if it's a fresh run
        if not os.path.exists(self.log_file):
            with open(self.log_file, 'w') as f:
                json.dump([], f)

    def inspect_frame(self, rgb_frame, depth_frame, depth_scale=0.001):
        """
        Runs YOLOv8 inference on the RGB frame to find structural defects.
        If a 'crack' or 'corrosion' is found, it queries the depth map for its exact distance
        and logs the incident offline.
        
        Args:
            rgb_frame (numpy.ndarray): The BGR image from the camera.
            depth_frame (numpy.ndarray): The aligned depth map array.
            depth_scale (float): Multiplier to convert depth units to meters.
        """
        if rgb_frame is None or depth_frame is None:
            return
            
        # Run inference (verbose=False to keep the terminal clean)
        results = self.model(rgb_frame, verbose=False)
        
        new_defects = []
        
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
                
            for box in boxes:
                # Extract the class ID and look up its name
                cls_id = int(box.cls[0].item())
                
                # Use a safe lookup in case names dictionary is missing some keys
                class_name = self.model.names.get(cls_id, "unknown").lower()
                
                # Check if the detected object is a critical defect
                if class_name in ['crack', 'corrosion']:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    
                    # 1. Calculate the center (x, y) of the bounding box
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    
                    # Safety check: clamp coordinates to frame dimensions
                    height, width = depth_frame.shape
                    center_x = max(0, min(center_x, width - 1))
                    center_y = max(0, min(center_y, height - 1))
                    
                    # 2. Look up exact distance to that crack using the aligned depth frame
                    # Depth matrices are indexed via [row, column] which is [y, x]
                    raw_depth = depth_frame[center_y, center_x]
                    distance_m = float(raw_depth * depth_scale)
                    
                    # 3. Calculate crack bounding box size
                    box_width = x2 - x1
                    box_height = y2 - y1
                    size_pixels = box_width * box_height
                    
                    # 4. Save cropped image
                    crop = rgb_frame[y1:y2, x1:x2]
                    timestamp_ms = int(time.time() * 1000)
                    filename = f"{self.defects_dir}/{class_name}_{timestamp_ms}.jpg"
                    
                    if crop.size > 0:
                        cv2.imwrite(filename, crop)
                    
                    # Build event payload
                    event = {
                        "timestamp": datetime.now().isoformat(),
                        "type": class_name,
                        "center_coords": {"x": center_x, "y": center_y},
                        "size_pixels": size_pixels,
                        "distance_meters": round(distance_m, 3),
                        "image_path": filename
                    }
                    new_defects.append(event)
                    
        # 5. Offline Logging: Append new defects to the JSON file
        if new_defects:
            try:
                with open(self.log_file, 'r') as f:
                    log_data = json.load(f)
            except (json.JSONDecodeError, FileNotFoundError):
                log_data = []
                
            log_data.extend(new_defects)
            
            # Write back the updated log array
            with open(self.log_file, 'w') as f:
                json.dump(log_data, f, indent=4)
                
            print(f"[INSPECTOR] Logged {len(new_defects)} structural defect(s). Data saved locally.")
