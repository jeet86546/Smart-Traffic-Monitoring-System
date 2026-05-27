import numpy as np
from ultralytics import YOLO
import cv2
import cvzone
import math
from sort import Sort


#Video Input
import os
video_path = "../Videos/cars.mp4"
if not os.path.exists(video_path):
    video_path = "Videos/cars.mp4"  # Try alternate path
    
cap = cv2.VideoCapture(video_path)  # For Video

# Check if video was opened successfully
if not cap.isOpened():
    print("ERROR: Could not open video file!")
    print(f"Trying to open: {video_path}")
    print(f"Current directory: {os.getcwd()}")
    print("Files in Videos folder:")
    if os.path.exists("Videos"):
        print(os.listdir("Videos"))
    elif os.path.exists("../Videos"):
        print(os.listdir("../Videos"))
    exit()
else:
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video opened successfully from: {video_path}")
    print(f"FPS: {fps}, Total Frames: {total_frames}, Resolution: {width}x{height}")
#For Webcam
#cap = cv2.VideoCapture(0)
#cap.set(3,1280)
#cap.set(4,720)

#Loading YOLO model v8
model = YOLO("../Yolo-Weights/yolov8m.pt")

#Classes that are being detected
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"
              ]

#Masking for excluding unimportant areas
#mask = cv2.imread("mask.png")

# Tracking
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

# Create output directory
os.makedirs("../output", exist_ok=True)

# Setup video writer
output_video_path = "../output/traffic_output.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

output_summary_path = "../output/detection_summary.txt"

limits = [240, 297, 673, 297]
counted_ids = set()  # Track unique vehicle IDs already counted
car_ids = set()  # Track which IDs are cars
frame_count = 0
summary_file = open(output_summary_path, "w")

while True:
    success, img = cap.read()
    if not success:
        break
    
    frame_count += 1


    
    #Masking for better results
    #imgRegion = cv2.bitwise_and(img, mask)

    results = model(img, stream=True)

    #List of Detections
    detections = np.empty((0, 5))

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Bounding Box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            # cv2.rectangle(img,(x1,y1),(x2,y2),(255,0,255),3)
            w, h = x2 - x1, y2 - y1

            # Confidence
            conf = math.ceil((box.conf[0] * 100)) / 100
            
            #currentClass will give the class name
            cls = int(box.cls[0])
            currentClass = classNames[cls]

            #if confidence is low then dont detect
            if currentClass == "car" and conf > 0.3:

                #Printing Current object class and confidence
                # cvzone.putTextRect(img, f'{currentClass} {conf}', (max(0, x1), max(35, y1)),
                #                    scale=0.6, thickness=1, offset=3)
                # cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=5)

                #If the condition is satisfied, add it to detections array {vertical stack since its numpy array}
                currentArray = np.array([x1, y1, x2, y2, conf])
                #Stacking old detections and currentArray
                detections = np.vstack((detections, currentArray))
    #tracker.update returns the similar array with an Object ID at the end
    resultsTracker = tracker.update(detections)

    #cv2.line(Image, pt1, pt2,color of line,thickness)
    cv2.line(img, (limits[0], limits[3]), (limits[2], limits[3]), (0, 0, 255), 4)

    for result in resultsTracker:
        #assigning the id
        x1, y1, x2, y2, id = result
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        print(result)
        w, h = x2 - x1, y2 - y1

        #Corners of vehicle detecting box
        cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 255))

        #Vehicle id
        cvzone.putTextRect(img, f'vid: {int(id)}', (max(0, x1), max(35, y1)),scale=1.5, thickness=2, colorT=(0, 0, 0), colorR=(240, 255, 255), offset=5)

        #Point at the centre of a vehicle for easy counting
        cx, cy = x1 + w // 2, y1 + h // 2
        cv2.circle(img, (cx, cy), 3, (255, 255, 0), cv2.FILLED)

        # Count unique vehicle IDs only once
        if int(id) not in counted_ids:
            counted_ids.add(int(id))

    #Vehicles Counted
    vehicle_count = str(len(counted_ids))

    #Creating a box and displaying Traffic Count
    # cvzone.putTextRect(img, f' Count: {len(totalCount)}', (50, 50))
    cvzone.putTextRect(img,f'Car Count: {str(len(counted_ids))}',(25,50),scale=3,thickness=2,colorT=(75, 0, 130),
                colorR=(230, 230, 250),font=cv2.FONT_HERSHEY_PLAIN,offset=10,border=2,colorB=(0, 0, 0))

    #Using File Handling to store the vehicle count in a file.
    f=open("../vehicle_count.txt", "w")
    f.write("Car Count is ")
    f.write(vehicle_count)
    f.close()

    # Write frame to output video
    out.write(img)
    
    # Write summary
    summary_file.write(f"Frame {frame_count}: {len(resultsTracker)} vehicles detected, Total unique cars: {len(counted_ids)}\n")

    if frame_count % 50 == 0:
        print(f"Processed {frame_count} frames...")

cap.release()
out.release()
summary_file.close()
cv2.destroyAllWindows()

print("\n===== PROCESSING COMPLETE =====")
print(f"Total unique cars detected: {len(counted_ids)}")
print(f"Total frames processed: {frame_count}")
print("Car count saved to: ../vehicle_count.txt")
print(f"Detection summary saved to: {output_summary_path}")
print(f"Video output saved to: {output_video_path}")

# Verify files were created
if os.path.exists(output_summary_path):
    file_size = os.path.getsize(output_summary_path) / 1024
    print(f"Summary file size: {file_size:.2f} KB")
if os.path.exists(output_video_path):
    video_size = os.path.getsize(output_video_path) / (1024 * 1024)
    print(f"Video output size: {video_size:.2f} MB")


