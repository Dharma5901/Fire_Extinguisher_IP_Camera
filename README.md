# Fire Extinguisher Detection System

YOLOv8-powered detection that monitors a defined region for a fire extinguisher,
triggers on motion, and publishes MQTT alerts for present/missing status.

---

## State Machine Flow

```
MONITORING ──(motion detected)──► CHECKING (10 s)
                                       │
                              YOLOv8 runs every frame
                              majority-vote verdict
                                       │
                              MQTT alert published
                              (PRESENT or MISSING)
                                       │
                                  IDLE (30 s)
                              no frame processing
                                       │
                              ◄────────┘ back to MONITORING
```

---

## Project Files

| File | Purpose |
|------|---------|
| `detector.py` | Main detection script |
| `region_selector.py` | Interactive GUI to click ROI corners |
| `config.json` | All configurable parameters |
| `requirements.txt` | Python dependencies |

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Download / place your YOLOv8 model
- Use a custom-trained `.pt` file for fire extinguisher detection, **or**
- Use a COCO pre-trained model: `yolov8n.pt` / `yolov8s.pt` (auto-downloaded on first run)
- Set the path in `config.json` → `model.weights_path`

### 3. Define your Region of Interest
```bash
python region_selector.py
```
Click 4 corners on the live frame, press **s** or **Enter** to save.
Coordinates are written back into `config.json` automatically.

### 4. Start the detector
```bash
python detector.py
# or with a custom config:
python detector.py --config my_config.json
```
Press **q** in the video window to quit.

---

## config.json Reference

### camera
| Key | Description | Default |
|-----|-------------|---------|
| `source` | Camera index or video file path | `0` |
| `width` / `height` | Capture resolution | `1280 × 720` |
| `fps` | Requested frame rate | `30` |

### model
| Key | Description | Default |
|-----|-------------|---------|
| `weights_path` | Path to `.pt` file | `models/fire_extinguisher_yolov8.pt` |
| `confidence_threshold` | Detection confidence | `0.5` |
| `iou_threshold` | NMS IoU threshold | `0.45` |
| `device` | `"cpu"` or `"cuda"` | `"cpu"` |
| `target_class_id` | Class index to detect | `0` |

### region
| Key | Description |
|-----|-------------|
| `points` | List of `[x, y]` polygon vertices |
| `color` | BGR draw colour |
| `draw_region` | Show/hide overlay |

### timing
| Key | Description | Default |
|-----|-------------|---------|
| `check_duration_seconds` | Detection window length | `10` |
| `idle_duration_seconds` | Rest period after check | `30` |
| `motion_cooldown_seconds` | Debounce between motion events | `2` |

### motion
| Key | Description | Default |
|-----|-------------|---------|
| `background_subtractor` | `"MOG2"` or `"KNN"` | `"MOG2"` |
| `min_area` | Minimum contour area (px²) | `1500` |
| `blur_kernel_size` | Gaussian blur kernel | `21` |
| `dilate_iterations` | Dilation passes | `2` |

### mqtt
| Key | Description | Default |
|-----|-------------|---------|
| `broker_host` | Broker hostname/IP | `"localhost"` |
| `broker_port` | Broker port | `1883` |
| `topic_alert` | Alert topic | `fire_extinguisher/alert` |
| `topic_status` | Status topic | `fire_extinguisher/status` |
| `topic_heartbeat` | Heartbeat topic | `fire_extinguisher/heartbeat` |
| `qos` | MQTT QoS level (0/1/2) | `1` |
| `retain` | Retain last message | `false` |

### alerts
| Key | Description |
|-----|-------------|
| `message_present` | MQTT message when FE found |
| `message_missing` | MQTT message when FE absent |
| `camera_id` | Camera identifier in payloads |
| `location` | Physical location description |

### output / logging / display
All visual, snapshot, and log options are fully configurable.
See `config.json` for inline comments.

---

## MQTT Payload Examples

**Alert (MISSING)**
```json
{
  "timestamp": "2024-11-15T10:32:45.123",
  "camera_id": "CAM_001",
  "location":  "Building A - Floor 1 - Corridor",
  "status":    "MISSING",
  "message":   "ALERT: Fire extinguisher is MISSING from the designated area",
  "check_frames_present": 2,
  "check_frames_total":   287
}
```

**Alert (PRESENT)**
```json
{
  "timestamp": "2024-11-15T10:45:10.456",
  "camera_id": "CAM_001",
  "status":    "PRESENT",
  "message":   "Fire extinguisher is PRESENT in the designated area",
  "check_frames_present": 280,
  "check_frames_total":   290
}
```

---

## Training a Custom YOLOv8 Model

If the pre-trained COCO model doesn't recognise your extinguisher style:

1. Collect 200–500 images of your fire extinguisher in-situ.
2. Annotate with [Roboflow](https://roboflow.com) or [LabelImg](https://github.com/HumanSignal/labelImg).
3. Train:
   ```bash
   yolo task=detect mode=train \
        model=yolov8n.pt \
        data=fire_extinguisher.yaml \
        epochs=50 imgsz=640
   ```
4. Point `config.json → model.weights_path` at `runs/detect/train/weights/best.pt`.
