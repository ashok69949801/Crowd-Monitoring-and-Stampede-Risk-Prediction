# Crowd Monitoring and Stampede Risk Prediction

This project runs a real-time crowd analysis pipeline for person detection, density monitoring, movement analysis, short-term density prediction, and stampede-risk alerts.

The detector is now configured for high recall by default. It uses YOLOv8 on the full frame plus overlapping tiles, which is slower but detects far more people in dense scenes than a single full-frame pass.
Single images are also supported: use an image path as `--source` and a `.png` or `.jpg` path as `--output`.

For the full file-by-file algorithm report, see `DETECTION_REPORT.md`.
For the project pipeline, see `PROJECT_PIPELINE.md`.

## Project Structure

```text
Deep_4/
  main.py
  DETECTION_REPORT.md
  README.md
  requirements.txt
  yolov8n.pt
  data/
    crowd.mp4
  output/
  crowdguard/
    __init__.py
    detection.py
    density.py
    tracking.py
    prediction.py
```

## Setup

Run from `E:\DL_4\Deep_4` in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If the virtual environment is missing:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Best-Recall Run

This keeps the original video width, runs dense tiled YOLO, and saves an annotated output:

```powershell
.\.venv\Scripts\python.exe main.py --source "data\crowd.mp4" --model yolov8n.pt --no-display --output "output\annotated_high_recall.mp4"
```

## Fast Preview Run

This disables tiled detection and resizes wide frames. It is faster but will miss more small or overlapping people:

```powershell
.\.venv\Scripts\python.exe main.py --source "data\crowd.mp4" --model yolov8n.pt --fast-mode --max-width 1280
```

## Single-Person Image/Video Run

Use this when the input is known to contain only one person and the model is counting face/body patches as separate people:

```powershell
.\.venv\Scripts\python.exe main.py --source "data\your_image.jpg" --single-person-mode --no-display --output "output\person_fixed.png"
```

For a one-person video, use the same flag with an `.mp4` output.

## Short Test Run

Use this to quickly check that the full pipeline works without processing the whole video:

```powershell
.\.venv\Scripts\python.exe main.py --source "data\crowd.mp4" --no-display --max-frames 5 --output "output\test_high_recall.mp4" --log-interval 1
```

## Webcam Mode

```powershell
.\.venv\Scripts\python.exe main.py --source 0 --model yolov8n.pt
```

Stop display mode with `q`. Stop headless mode with `Ctrl + C`.

## Command-Line Arguments

| Argument | Default | Meaning |
|---|---:|---|
| `--source` | `0` | Camera index or video path |
| `--model` | `yolov8n.pt` | YOLO model weights |
| `--conf` | `0.16` | Full-frame YOLO confidence threshold |
| `--imgsz` | `1280` | YOLO inference image size |
| `--dense-mode` | `True` | Enable full-frame plus tiled high-recall detection |
| `--fast-mode` | `False` | Disable tiled detection for speed |
| `--tile-size` | `640` | Tile size for dense inference |
| `--tile-overlap` | `0.35` | Tile overlap ratio |
| `--tile-conf` | auto | Tile confidence threshold, auto-lower than `--conf` |
| `--merge-iou` | `0.65` | IoU threshold for duplicate tile merging |
| `--model-iou` | `0.65` | YOLO internal NMS IoU threshold |
| `--max-det` | `2000` | Maximum detections per full frame or tile |
| `--min-box-width` | `12` | Reject person boxes narrower than this many pixels |
| `--min-box-height` | `18` | Reject person boxes shorter than this many pixels |
| `--min-box-area-ratio` | `0.00004` | Reject tiny boxes below this frame-area ratio |
| `--min-person-aspect` | `0.35` | Minimum person box height/width ratio |
| `--max-person-aspect` | `6.0` | Maximum person box height/width ratio |
| `--single-person-correction` | `True` | Collapse close-up face/body fragments into one person |
| `--no-single-person-correction` | `False` | Disable close-up single-person correction |
| `--max-people` | `0` | Limit visible person detections; `0` means no limit |
| `--single-person-mode` | `False` | Shortcut for `--max-people 1` |
| `--rows` | `3` | Zone grid rows |
| `--cols` | `3` | Zone grid columns |
| `--meters-per-pixel` | `0.04` | Scene calibration for density |
| `--safe-density` | `2.0` | Safe threshold in persons per square meter |
| `--warning-density` | `4.0` | Danger threshold in persons per square meter |
| `--max-width` | `0` | Resize width cap; `0` keeps original width |
| `--trail` | `20` | Tracking history length |
| `--min-track-hits` | `1` | Minimum hits before showing a track ID |
| `--min-movement-tracks` | `3` | Minimum active tracks before abnormal movement can trigger |
| `--min-risk-people` | `3` | Minimum people before stampede risk can scale to full strength |
| `--speed-threshold` | `18.0` | Abnormal speed threshold in pixels per frame |
| `--predict-horizon` | `45` | Future prediction horizon in frames |
| `--sensor-csv` | empty | Optional sensor count CSV |
| `--output` | empty | Optional output video/image path |
| `--log-interval` | `25` | Console report interval |
| `--max-frames` | `0` | Process first N frames; `0` means full source |
| `--no-display` | `False` | Disable OpenCV display window |

## Pipeline

1. Read frame from webcam, video, or still image.
2. Preprocess frame with optional resize and CLAHE lighting normalization.
3. Detect people with YOLOv8 full-frame inference.
4. Run overlapping tiled YOLO inference in dense mode.
5. Filter tiny or implausible boxes that usually come from body/face patches.
6. Apply close-up single-person correction when one large face creates several small false person boxes.
7. Merge duplicate tile detections without aggressively suppressing overlapping people.
8. Build a density heatmap from detected head points.
9. Track people with SORT-style IoU and Hungarian matching.
10. Count people per zone and calculate zone density.
11. Analyze movement speed, direction changes, and opposite flow only when enough tracks exist.
12. Predict near-future density with an online LSTM.
13. Optionally fuse sensor count with video count using a scalar Kalman filter.
14. Scale stampede risk down when too few people are present for a crowd-risk event.
15. Calculate stampede risk and alert status.
16. Draw overlay and write/display the output frame. If `--output` ends in `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, or `.webp`, one annotated image is written.

## Sensor CSV Format

Accepted format with a named column:

```csv
timestamp,device_count
0,120
1,128
2,131
```

Accepted single-column format:

```csv
120
128
131
```

## Troubleshooting

If video path is not found:

```powershell
Get-ChildItem .\data
.\.venv\Scripts\python.exe main.py --source "data\crowd.mp4"
```

If OpenCV cannot open the file, close media players and verify the codec/extension is supported.

If the program is too slow, use:

```powershell
.\.venv\Scripts\python.exe main.py --source "data\crowd.mp4" --fast-mode --max-width 1280
```

If `pip show` prints a Windows Unicode error, set:

```powershell
$env:PYTHONUTF8="1"
```

## Accuracy Notes

No model can individually box people who are completely hidden behind others. For severe occlusion, use a larger YOLO model or a dedicated crowd/head detector trained for the same camera angle. The current code maximizes recall with the included `yolov8n.pt` model and estimates hidden-crowd pressure through density analysis.
