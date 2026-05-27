# Traffic Counting Program - AI Agent Instructions

## Project Overview
A YOLOv8-based vehicle detection and counting system that processes video streams, tracks vehicles across frames using the SORT algorithm, and counts vehicles crossing a defined line.

## Quick Start

### Run the Program
```powershell
cd "Traffic Counter"
pip install -r ../requirements.txt
python TrafficCounter.py
```

### What It Does
1. Loads YOLOv8m model and input video
2. For each frame:
   - Detects vehicles (car, truck, bus, motorbike with conf > 0.3)
   - Tracks them with unique IDs across frames
   - Checks if vehicle center crosses counting line (y=297)
3. Outputs vehicle count to text file and samples frames every 10 frames

## Architecture

### Key Components
| Component | File | Purpose |
|-----------|------|---------|
| Detection | [TrafficCounter.py](Traffic%20Counter/TrafficCounter.py) | YOLOv8 inference, confidence filtering |
| Tracking | [sort.py](Traffic%20Counter/sort.py) | Kalman filter + Hungarian algorithm for ID assignment |
| Pipeline | [TrafficCounter.py](Traffic%20Counter/TrafficCounter.py) | Frame loop, line crossing detection, output writing |

### Data Flow
```
Input Video → YOLOv8 Detection → SORT Tracker → Line Crossing Logic → Output Files
```

## Critical Paths

**All paths are relative to `Traffic Counter/` directory:**
- Input video: `../Videos/trafficsmall.mp4`
- YOLOv8 model: `../Yolo-Weights/yolov8m.pt` (auto-downloads if missing, ~49MB)
- Output count: `../vehicle_count.txt`
- Detection log: `../output/detection_summary.txt`
- Frame samples: `../output/frames/frame_*.jpg` (every 10 frames)

## Project Conventions

### Execution
- **Working directory**: Must run from `Traffic Counter/` subdirectory
- **Python version**: 3.10+
- **Dependencies**: See requirements.txt (13 packages including torch, opencv, cvzone, filterpy, lap, scipy)

### Video Processing Configuration
- **Counting line**: y=297 horizontal line at x∈[240, 673]
- **Vehicle classes**: car, truck, bus, motorbike only
- **Confidence threshold**: 0.3 (30%)
- **Tracker settings**: max_age=20, min_hits=3, iou_threshold=0.3

### Output Format
- `vehicle_count.txt`: Single line with vehicle count
- `detection_summary.txt`: Per-frame detection log
- `output/frames/`: JPEG samples every 10 frames

## Common Issues & Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| "Could not open video file!" | Working directory not set to `Traffic Counter/` | Change directory: `cd "Traffic Counter"` |
| Model download fails | Network/disk space | Ensure internet connection and ~1GB free space |
| Slow processing (low frame rate) | Running on CPU instead of GPU | Install CUDA + PyTorch GPU version for ~10x speedup |
| Vehicle count is 0 | Counting line coordinates don't match video | Update `limits = [240, 297, 673, 297]` for video resolution |
| ImportError: sort | Sort class not imported | Ensure `from sort import Sort` in TrafficCounter.py |

## Customization

To adapt the program to different videos:

1. **Change video**: Update `video_path = "../Videos/your_video.mp4"`
2. **Adjust counting line**: Edit `limits = [x1, y1, x2, y2]` to match your video resolution
3. **Change vehicle classes**: Modify class filter in detection loop
4. **Tune confidence**: Adjust `if conf > 0.3` threshold
5. **Adjust tracker**: Edit SORT parameters (max_age, min_hits, iou_threshold)

## File Structure
```
Traffic-Counting-Program-using-YOLOv8-main/
├── README.md
├── requirements.txt
├── Traffic Counter/
│   ├── TrafficCounter.py          (main pipeline)
│   ├── sort.py                    (tracking algorithm)
│   └── __pycache__/
├── Videos/
│   └── trafficsmall.mp4           (input video)
├── Yolo-Weights/
│   ├── yolov8m.pt                 (main model used)
│   ├── yolov8n.pt
│   └── yolov8l.pt
└── output/
    ├── frames/                     (sample frames)
    ├── detection_summary.txt       (frame-by-frame log)
    └── (outputs created at runtime)
```

## AI Agent Tips

For future development or debugging:
- Always run from `Traffic Counter/` directory (paths use relative `../` references)
- YOLOv8 model auto-downloads on first run (patient with first execution)
- SORT state is complex; see sort.py for Kalman filter and Hungarian algorithm details
- Counting logic is simple: count unique IDs that cross the line (limits[1] is y-coordinate)
- GPU acceleration via CUDA makes processing ~10x faster
