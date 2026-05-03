import time
import threading
from vision_system import Camera3D
from rover_control import ChassisController
from inspector import Inspector
from navigator import calculate_movement

class RoverBrain:
    def __init__(self):
        print("Initializing Autonomous Rover Brain...")
        
        # Instantiate Hardware and Modules
        self.camera = Camera3D()
        self.chassis = ChassisController()
        
        try:
            self.inspector = Inspector(model_path='yolov8_cracks.pt', log_file='defects_log.json')
            self.ai_enabled = True
        except Exception as e:
            print(f"[WARNING] AI Inspector failed to load (Check if yolov8_cracks.pt exists). Error: {e}")
            self.ai_enabled = False

        self.running = True
        # Lock to ensure we only run one YOLO inference at a time, dropping frames if it's too slow
        self.ai_lock = threading.Lock()

    def _async_inspection(self, rgb_frame, depth_frame):
        """Background thread worker to prevent YOLO from stalling the motors."""
        # Non-blocking acquire: if YOLO is still busy with a previous frame, we just skip this one.
        # This guarantees navigation ALWAYS gets the CPU priority it needs.
        if self.ai_lock.acquire(blocking=False):
            try:
                self.inspector.inspect_frame(rgb_frame, depth_frame)
            finally:
                self.ai_lock.release()

    def run(self):
        """The main execution loop for the rover."""
        print("--- ROVER IS NOW AUTONOMOUS ---")
        print("Press Ctrl+C to trigger Emergency Stop.")
        
        try:
            while self.running:
                loop_start = time.time()
                
                # 1. Grab sensor data
                rgb_frame, depth_frame = self.camera.get_aligned_frames()
                
                if rgb_frame is None or depth_frame is None:
                    # Failsafe: If camera crashes, immediately halt the rover
                    self.chassis.send_command('STOP')
                    time.sleep(0.05)
                    continue

                # 2. [CRITICAL PRIORITY] Calculate Movement & Drive
                # This executes instantly using fast Numpy array slicing
                movement_command = calculate_movement(depth_frame)
                self.chassis.send_command(movement_command)
                
                # 3. [SECONDARY PRIORITY] Defect Inspection
                # We spawn a daemon thread. We pass a .copy() of the arrays so the camera 
                # buffer can be safely overwritten in the next loop iteration.
                if self.ai_enabled:
                    ai_thread = threading.Thread(
                        target=self._async_inspection,
                        args=(rgb_frame.copy(), depth_frame.copy())
                    )
                    ai_thread.daemon = True
                    ai_thread.start()
                
                # Cap loop at ~30Hz to prevent 100% CPU usage
                elapsed = time.time() - loop_start
                if elapsed < 0.033:
                    time.sleep(0.033 - elapsed)
                    
        except KeyboardInterrupt:
            print("\n[OPERATOR OVERRIDE] Interrupt received.")
        except Exception as e:
            print(f"\n[FATAL ERROR] Main loop crashed: {e}")
        finally:
            self.shutdown()

    def shutdown(self):
        """Safely powers down all hardware."""
        print("Initiating shutdown sequence...")
        self.running = False
        self.chassis.close()
        self.camera.stop()
        print("System fully offline.")

if __name__ == '__main__':
    brain = RoverBrain()
    brain.run()
