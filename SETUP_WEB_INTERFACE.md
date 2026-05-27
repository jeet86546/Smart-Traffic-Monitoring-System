# Traffic Counter - Web Interface Setup Guide

## Quick Start

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run the Application

**Option A: Double-click the batch file (Windows)**
```
run.bat
```

**Option B: Run PowerShell script (Windows)**
```powershell
./run.ps1
```

**Option C: Run from command line**
```powershell
python app.py
```

### 3. Open in Browser
Once the server starts, open your browser and go to:
```
http://localhost:5000
```

---

## Features

✅ **Video Upload** - Drag and drop or click to upload video files
✅ **Real-time Processing** - Live progress tracking with frame counts
✅ **Vehicle Detection** - AI-powered YOLOv8 detection
✅ **Automatic Save** - Results saved locally to your device
✅ **Download Results** - Download processed video and statistics
✅ **Job History** - View recent processing jobs
✅ **Mobile Responsive** - Works on desktop and tablet

---

## Supported Video Formats

- MP4
- AVI
- MOV
- MKV
- FLV
- WMV

Maximum file size: **1GB**

---

## Output Files

After processing, you can download:

1. **traffic_output.mp4** - Processed video with bounding boxes and vehicle IDs
2. **detection_summary.txt** - Frame-by-frame detection log
3. **vehicle_count.txt** - Total vehicle count

All files are automatically saved in:
```
processing_results/<job_id>/
```

---

## Project Structure

```
Traffic-Counting-Program-using-YOLOv8-main/
├── app.py                          # Flask web server
├── run.bat                         # Windows batch launcher
├── run.ps1                         # PowerShell launcher
├── requirements.txt                # Python dependencies
├── templates/
│   └── index.html                 # Web interface
├── Traffic Counter/
│   ├── TrafficCounter.py          # Original processing script
│   ├── traffic_processor.py       # Refactored processor class
│   └── sort.py                    # Tracking algorithm
├── uploads/                       # Uploaded videos (temp)
├── processing_results/            # Final outputs
├── Videos/                        # Sample videos
└── Yolo-Weights/                  # Model weights
    └── yolov8m.pt               # YOLOv8 model
```

---

## How It Works

1. **Upload Video** - Select a video file from your computer
2. **Processing** - Flask backend processes the video using YOLOv8
3. **Vehicle Detection** - Detects cars crossing the counting line
4. **Results** - View vehicle count and download processed video
5. **Save Locally** - All results are saved to `processing_results/` folder

---

## Customization

To modify detection settings, edit **Traffic Counter/traffic_processor.py**:

```python
# Change counting line coordinates (x1, y1, x2, y2)
limits = [240, 297, 673, 297]

# Change confidence threshold (0.3 = 30%)
if currentClass == "car" and conf > 0.3:

# Change tracker parameters
self.tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)
```

---

## Troubleshooting

### Issue: "Address already in use"
**Solution:** Change port in app.py line:
```python
app.run(debug=True, host='0.0.0.0', port=5001)  # Change 5000 to 5001
```

### Issue: "CUDA not found / GPU not detected"
**Solution:** Model will run on CPU (slower). For GPU support:
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Issue: Video processing is slow
**Solution:** This is normal for CPU processing. First run downloads the YOLOv8 model (~49MB).

### Issue: "ModuleNotFoundError: No module named 'sort'"
**Solution:** Make sure you're running from the project root directory

---

## Performance

| Device | Time per Video* |
|--------|----------------|
| CPU (Intel i7) | ~2-5 minutes |
| GPU (NVIDIA RTX) | ~20-60 seconds |

*For 5-minute video at 30 FPS

---

## File Cleanup

Old uploads are automatically managed. To manually clean up:

```python
curl http://localhost:5000/api/cleanup
```

---

## API Endpoints (Advanced)

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Main web interface |
| `/api/upload` | POST | Upload video |
| `/api/process` | POST | Start processing |
| `/api/progress` | GET | Get processing progress |
| `/api/results` | GET | Get results |
| `/api/download/<job_id>/<file_type>` | GET | Download file |
| `/api/history` | GET | Get job history |

---

## Support

If you encounter issues:
1. Check the Flask console output for error messages
2. Verify all dependencies are installed: `pip list`
3. Ensure video file is not corrupted
4. Try with a smaller video file first

---

**Enjoy automatic traffic counting!** 🚗✨
