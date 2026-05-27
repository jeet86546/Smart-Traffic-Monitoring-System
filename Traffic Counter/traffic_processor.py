"""
Refactored traffic counting module for web interface integration
"""
import numpy as np
from ultralytics import YOLO
import cv2
import cvzone
import math
import os
import sys

# Add current directory to path for sort import
sys.path.insert(0, os.path.dirname(__file__))
from sort import Sort


class TrafficCounter:
    def __init__(self, model_path=None):
        """Initialize the traffic counter with YOLOv8 model"""
        if model_path is None:
            # Try to find model relative to this file or root
            current_dir = os.path.dirname(__file__)
            model_path = os.path.join(current_dir, "../Yolo-Weights/yolov8m.pt")
            
            # If not found, try current working directory
            if not os.path.exists(model_path):
                model_path = "Yolo-Weights/yolov8m.pt"
            
            # If still not found, try absolute path from project root
            if not os.path.exists(model_path):
                project_root = os.path.dirname(os.path.dirname(current_dir))
                model_path = os.path.join(project_root, "Yolo-Weights/yolov8m.pt")
        
        print(f"Loading model from: {model_path}")
        self.model = YOLO(model_path)
        self.classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
                          "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
                          "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
                          "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
                          "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
                          "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
                          "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
                          "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
                          "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
                          "teddy bear", "hair drier", "toothbrush"]
        self.tracker = None
        self.counted_ids = set()
        self.frame_count = 0

    def process_video(self, video_path, output_dir, limits=[240, 297, 673, 297], progress_callback=None):
        """
        Process video and count vehicles
        
        Args:
            video_path: Path to input video
            output_dir: Directory to save outputs
            limits: [x1, y1, x2, y2] coordinates of counting line
            progress_callback: Function to report progress (frame_num, total_frames)
            
        Returns:
            dict with results including vehicle_count, output paths, etc.
        """
        self.tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)
        self.counted_ids = set()
        self.frame_count = 0
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Setup video writer
        output_video_path = os.path.join(output_dir, "traffic_output.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        # Setup summary file
        output_summary_path = os.path.join(output_dir, "detection_summary.txt")
        summary_file = open(output_summary_path, "w")
        
        # Process frames
        while True:
            success, img = cap.read()
            if not success:
                break
            
            self.frame_count += 1
            
            # Report progress
            if progress_callback:
                progress_callback(self.frame_count, total_frames)
            
            # Run YOLOv8 detection
            results = self.model(img, stream=True)
            
            # Collect detections
            detections = np.empty((0, 5))
            
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    w, h = x2 - x1, y2 - y1
                    
                    conf = math.ceil((box.conf[0] * 100)) / 100
                    cls = int(box.cls[0])
                    currentClass = self.classNames[cls]
                    
                    # Detect only cars
                    if currentClass == "car" and conf > 0.3:
                        currentArray = np.array([x1, y1, x2, y2, conf])
                        detections = np.vstack((detections, currentArray))
            
            # Update tracker
            resultsTracker = self.tracker.update(detections)
            
            # Draw counting line
            cv2.line(img, (limits[0], limits[3]), (limits[2], limits[3]), (0, 0, 255), 4)
            
            # Process tracked vehicles
            for result in resultsTracker:
                x1, y1, x2, y2, id = result
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                w, h = x2 - x1, y2 - y1
                
                # Draw bounding box
                cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 255))
                cvzone.putTextRect(img, f'vid: {int(id)}', (max(0, x1), max(35, y1)), 
                                 scale=1.5, thickness=2, colorT=(0, 0, 0), 
                                 colorR=(240, 255, 255), offset=5)
                
                # Draw center point
                cx, cy = x1 + w // 2, y1 + h // 2
                cv2.circle(img, (cx, cy), 3, (255, 255, 0), cv2.FILLED)
                
                # Count unique vehicle IDs
                if int(id) not in self.counted_ids:
                    self.counted_ids.add(int(id))
            
            # Draw vehicle count
            vehicle_count = len(self.counted_ids)
            cvzone.putTextRect(img, f'Car Count: {vehicle_count}', (25, 50), 
                             scale=3, thickness=2, colorT=(75, 0, 130),
                             colorR=(230, 230, 250), font=cv2.FONT_HERSHEY_PLAIN, 
                             offset=10, border=2, colorB=(0, 0, 0))
            
            # Write frame to output video
            out.write(img)
            
            # Write summary
            summary_file.write(f"Frame {self.frame_count}: {len(resultsTracker)} vehicles detected, "
                             f"Total unique cars: {vehicle_count}\n")
            
            # Print progress
            if self.frame_count % 50 == 0:
                print(f"Processed {self.frame_count}/{total_frames} frames...")
        
        # Cleanup
        cap.release()
        out.release()
        summary_file.close()
        
        # Save vehicle count
        count_file_path = os.path.join(output_dir, "vehicle_count.txt")
        with open(count_file_path, "w") as f:
            f.write(f"Car Count is {self.frame_count}-{vehicle_count}")
        
        return {
            "vehicle_count": vehicle_count,
            "total_frames": self.frame_count,
            "fps": fps,
            "resolution": f"{width}x{height}",
            "output_video": output_video_path,
            "output_summary": output_summary_path,
            "output_count": count_file_path
        }
