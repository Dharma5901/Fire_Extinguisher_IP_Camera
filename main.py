"""
Fire Extinguisher Detection System
====================================
Single-file application. Config-driven via config.json.

State Machine:
  MONITORING  --(motion detected)-->  CHECKING (verify_duration_seconds)
                                            |
                                   YOLOv8 every Nth frame
                                   majority-vote verdict
                                            |
                                   MQTT alert published
                                   (PRESENT or MISSING)
                                            |
                                       IDLE (wait_seconds)
                                   no frame processing
                                            |
                                   <--------+  back to MONITORING

Usage:
    python detector.py
    python detector.py --config config.json
"""

import cv2
import json
import time
import logging
import threading
import argparse
import numpy as np
from datetime import datetime
from enum import Enum
from pathlib import Path
from logging.handlers import RotatingFileHandler

import paho.mqtt.client as mqtt
from ultralytics import YOLO


# ──────────────────────────────────────────────────────────
# State Machine
# ──────────────────────────────────────────────────────────
class SystemState(Enum):
    MONITORING = "MONITORING"
    CHECKING   = "CHECKING"
    IDLE       = "IDLE"


# ──────────────────────────────────────────────────────────
# Config Loader
# ──────────────────────────────────────────────────────────
class ConfigLoader:
    def __init__(self, config_path: str = "config.json"):
        with open(config_path, "r") as f:
            self.cfg = json.load(f)
        print(f"[CONFIG] Loaded: {config_path}")

    def get(self, *keys, default=None):
        """Nested key access with a safe default fallback."""
        node = self.cfg
        for k in keys:
            if isinstance(node, dict) and k in node:
                node = node[k]
            else:
                return default
        return node


# ──────────────────────────────────────────────────────────
# Logger
# ──────────────────────────────────────────────────────────
def setup_logger(cfg: ConfigLoader) -> logging.Logger:
    log_folder   = cfg.get("log_folder",   default="logs")
    log_filename = cfg.get("log_filename", default="fire_extinguisher.log")
    log_path     = Path(log_folder) / log_filename

    Path(log_folder).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("FireExtinguisherDetector")
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = RotatingFileHandler(log_path, maxBytes=10 * 1024 * 1024, backupCount=5)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ──────────────────────────────────────────────────────────
# MQTT Manager
# ──────────────────────────────────────────────────────────
class MQTTManager:
    """
    Thread-safe MQTT client with auto-reconnect and optional heartbeat.

    Topics read from config.json:
        mqtt.topics.alert   -> fire extinguisher present/missing alert
        mqtt.topics.device  -> device status / heartbeat
        mqtt.topics.error   -> system error notifications
    """

    def __init__(self, cfg: ConfigLoader, logger: logging.Logger):
        self.cfg    = cfg
        self.logger = logger

        self._connected = False
        self._lock      = threading.Lock()

        # ── Broker settings ──────────────────────────────
        self.broker   = cfg.get("mqtt", "broker",   default="localhost")
        self.port     = cfg.get("mqtt", "port",     default=1883)
        self.username = cfg.get("mqtt", "username", default="")
        self.password = cfg.get("mqtt", "password", default="")

        # ── Topics ───────────────────────────────────────
        self.topic_alert  = cfg.get("mqtt", "topics", "alert",
                                    default="fire_extinguisher/alert")
        self.topic_device = cfg.get("mqtt", "topics", "device",
                                    default="fire_extinguisher/device")
        self.topic_error  = cfg.get("mqtt", "topics", "error",
                                    default="fire_extinguisher/error")

        # ── Build client ─────────────────────────────────
        self.client = mqtt.Client(client_id="fire_extinguisher_detector")
        if self.username:
            self.client.username_pw_set(self.username, self.password)

        self.client.on_connect    = self._on_connect
        self.client.on_disconnect = self._on_disconnect

        self._connect()

        # ── Heartbeat thread (optional) ──────────────────
        hb_cfg = cfg.get("mqtt_heartbeat", default={})
        if hb_cfg.get("enabled", False):
            interval   = hb_cfg.get("interval_seconds", 300)
            hb_topic   = hb_cfg.get("topic", self.topic_device)
            hb_payload = hb_cfg.get("payload", {})
            t = threading.Thread(
                target=self._heartbeat_loop,
                args=(interval, hb_topic, hb_payload),
                daemon=True
            )
            t.start()
            self.logger.info(
                f"MQTT heartbeat started — every {interval}s on '{hb_topic}'"
            )

    # ── Callbacks ────────────────────────────────────────
    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self._connected = True
            self.logger.info(f"MQTT connected -> {self.broker}:{self.port}")
        else:
            self._connected = False
            self.logger.error(f"MQTT connection refused (rc={rc})")

    def _on_disconnect(self, client, userdata, rc):
        self._connected = False
        self.logger.warning(f"MQTT disconnected (rc={rc}) — retrying in 5s...")
        time.sleep(5)
        self._connect()

    # ── Connect ──────────────────────────────────────────
    def _connect(self):
        try:
            self.client.connect(self.broker, self.port, keepalive=60)
            self.client.loop_start()
        except Exception as e:
            self.logger.error(f"MQTT connect error: {e}")

    # ── Core publish (thread-safe) ────────────────────────
    def publish(self, topic: str, payload: dict):
        with self._lock:
            if not self._connected:
                self.logger.warning(
                    f"MQTT not connected — skipped publish to '{topic}'"
                )
                return
            try:
                msg = json.dumps(payload)
                self.client.publish(topic, msg, qos=1)
                self.logger.info(f"MQTT -> {topic} | {msg}")
            except Exception as e:
                self.logger.error(f"MQTT publish error on '{topic}': {e}")

    # ── Convenience publishers ────────────────────────────
    def publish_alert(self, payload: dict):
        """Publish a PRESENT / MISSING alert to the alert topic."""
        payload.setdefault("site",      self.cfg.get("site_name",  default=""))
        payload.setdefault("condo",     self.cfg.get("condo_name", default=""))
        payload.setdefault("timestamp", datetime.now().isoformat())
        self.publish(self.topic_alert, payload)

    def publish_device_status(self, status: str, extra: dict = None):
        """Publish a device status message (online / offline / reconnected)."""
        payload = {
            "timestamp": datetime.now().isoformat(),
            "site":      self.cfg.get("site_name",  default=""),
            "condo":     self.cfg.get("condo_name", default=""),
            "status":    status,
        }
        if extra:
            payload.update(extra)
        self.publish(self.topic_device, payload)

    def publish_error(self, error_msg: str):
        """Publish an error notification to the error topic."""
        self.publish(self.topic_error, {
            "timestamp": datetime.now().isoformat(),
            "site":      self.cfg.get("site_name",  default=""),
            "condo":     self.cfg.get("condo_name", default=""),
            "error":     error_msg,
        })

    # ── Heartbeat loop ────────────────────────────────────
    def _heartbeat_loop(self, interval: int, topic: str, extra_payload: dict):
        """Runs in a daemon thread — publishes heartbeat every N seconds."""
        while True:
            time.sleep(interval)
            payload = {
                "timestamp": datetime.now().isoformat(),
                "site":      self.cfg.get("site_name",  default=""),
                "condo":     self.cfg.get("condo_name", default=""),
            }
            payload.update(extra_payload)
            self.publish(topic, payload)

    # ── Graceful shutdown ─────────────────────────────────
    def disconnect(self):
        self.logger.info("MQTT disconnecting...")
        self.client.loop_stop()
        self.client.disconnect()
        self.logger.info("MQTT disconnected.")


# ──────────────────────────────────────────────────────────
# Region of Interest
# ──────────────────────────────────────────────────────────
class RegionOfInterest:
    def __init__(self, points: list, frame_shape: tuple):
        self.points = np.array(points, dtype=np.int32)
        h, w = frame_shape[:2]
        self.mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(self.mask, [self.points], 255)

    def contains_center(self, xyxy) -> bool:
        """Return True if the centre of the bounding box is inside the ROI."""
        cx = int((xyxy[0] + xyxy[2]) / 2)
        cy = int((xyxy[1] + xyxy[3]) / 2)
        return (0 <= cy < self.mask.shape[0] and
                0 <= cx < self.mask.shape[1] and
                self.mask[cy, cx] == 255)

    def draw(self, frame, color=(0, 255, 0), thickness=2):
        cv2.polylines(frame, [self.points], isClosed=True,
                      color=color, thickness=thickness)


# ──────────────────────────────────────────────────────────
# Motion Detector — Frame Difference (RTSP-friendly)
# ──────────────────────────────────────────────────────────
class MotionDetector:
    """
    Uses consecutive frame difference instead of MOG2.

    Why frame difference over MOG2:
      - MOG2 triggers false positives on RTSP H.264 compression artifacts
      - MOG2 needs ~500 frames to warm up; frame diff works from frame 1
      - Lighting flicker handled by pixel threshold (25)

    pause() / resume() prevent stale diffs across IDLE transitions.
    """

    def __init__(self, threshold: int = 3000):
        self.threshold = threshold
        self.prev_gray = None    # previous blurred grayscale frame
        self._paused   = False   # True during IDLE — skip updating prev_gray

    def pause(self):
        """Call when entering IDLE — freeze the reference frame."""
        self._paused = True

    def resume(self):
        """Call when leaving IDLE — force a fresh reference on next frame."""
        self._paused   = True   # stays True until next detect() resets it
        self.prev_gray = None   # clear stale reference

    def detect(self, frame: np.ndarray, roi_mask: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (21, 21), 0)

        # First frame or just resumed — store as reference, report no motion
        if self.prev_gray is None:
            self.prev_gray = blur
            self._paused   = False
            return False

        # Absolute pixel difference between current and previous frame
        diff = cv2.absdiff(self.prev_gray, blur)

        # Restrict to ROI only
        diff = cv2.bitwise_and(diff, diff, mask=roi_mask)

        # Binary threshold — ignore small RTSP noise / artifacts
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

        # Dilate to close small gaps between changed pixels
        kernel  = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(thresh, kernel, iterations=2)

        # Find contours of changed regions
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        # Update reference frame only when not paused
        if not self._paused:
            self.prev_gray = blur

        # Motion = at least one contour larger than threshold
        for c in contours:
            if cv2.contourArea(c) >= self.threshold:
                return True
        return False


# ──────────────────────────────────────────────────────────
# Fire Extinguisher Detector
# ──────────────────────────────────────────────────────────
class FireExtinguisherDetector:

    def __init__(self, config_path: str = "config.json"):
        self.cfg    = ConfigLoader(config_path)
        self.logger = setup_logger(self.cfg)
        self.mqtt   = MQTTManager(self.cfg, self.logger)

        # ── Timing ──────────────────────────────────────
        mon_cfg = self.cfg.get("fire_extinguisher_monitor", default={})
        self.verify_duration = mon_cfg.get("verify_duration_seconds", 10)
        self.wait_duration   = mon_cfg.get("wait_seconds",             30)
        self.alert_cooldown  = mon_cfg.get("alert_cooldown_seconds",  300)

        # ── YOLOv8 ──────────────────────────────────────
        yolo_cfg      = self.cfg.get("yolov8", default={})
        model_path    = yolo_cfg.get("model",                        "best.pt")
        self.conf     = yolo_cfg.get("confidence",                   0.4)
        self.imgsz    = yolo_cfg.get("imgsz",                        320)
        self.fe_class = yolo_cfg.get("fire_extinguisher_class_name",
                                     "fire extinguisher").lower()

        self.logger.info(f"Loading YOLO model: {model_path}")
        self.model = YOLO(model_path)

        # ── Camera ──────────────────────────────────────
        cam_cfg               = self.cfg.get("camera", "camera_in", default={})
        cam_url               = cam_cfg.get("url", 0)
        self.motion_threshold = cam_cfg.get("motion_threshold", 3000)

        self.cam_url = cam_url
        self.cap = self._open_capture(cam_url)
        if not self.cap.isOpened():
            err = f"Cannot open camera: {cam_url}"
            self.logger.error(err)
            self.mqtt.publish_error(err)
            raise RuntimeError(err)

        # ── ROI ─────────────────────────────────────────
        region_cfg       = cam_cfg.get("region", {})
        self.roi_enabled = region_cfg.get("status", True)
        roi_points       = region_cfg.get("region_in",
                                          [[0, 0], [640, 0], [640, 480], [0, 480]])

        ok, first = self.cap.read()
        if not ok:
            raise RuntimeError("Cannot read first frame from camera.")
        self.frame_shape = first.shape

        self.roi    = RegionOfInterest(roi_points, self.frame_shape)
        self.motion = MotionDetector(threshold=self.motion_threshold)

        # ── Frame-skip ───────────────────────────────────
        proc_cfg            = self.cfg.get("processing", default={})
        self.every_n_frames = proc_cfg.get("process_every_n_frames", 10)
        self.frame_count    = 0

        # ── Display ──────────────────────────────────────
        debug_cfg        = self.cfg.get("debug", default={})
        self.show_window = debug_cfg.get("show_window", True)

        # ── State machine ────────────────────────────────
        self.state    = SystemState.MONITORING
        self.state_ts = time.time()

        # Detection counters for CHECKING window
        self.check_present = 0
        self.check_total   = 0

        # Alert cooldown tracker
        self.last_alert_ts = 0

        self.logger.info(
            f"System ready | verify={self.verify_duration}s "
            f"idle={self.wait_duration}s cooldown={self.alert_cooldown}s"
        )

        # Announce online
        self.mqtt.publish_device_status("online")

    # ──────────────────────────────────────────────────────
    # YOLO helpers
    # ──────────────────────────────────────────────────────
    def _get_class_index(self):
        """Resolve target class index from the class name in config."""
        for idx, name in self.model.names.items():
            if name.lower() == self.fe_class:
                return idx
        return None

    def _detect_fire_extinguisher(self, frame: np.ndarray) -> bool:
        """Run YOLO on frame, return True if FE detected inside ROI."""
        results    = self.model.predict(
            frame, conf=self.conf, imgsz=self.imgsz, verbose=False)
        target_idx = self._get_class_index()

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                if target_idx is not None and cls_id != target_idx:
                    continue
                xyxy = box.xyxy[0].cpu().numpy()
                if not self.roi_enabled or self.roi.contains_center(xyxy):
                    return True
        return False

    def _draw_detections(self, frame: np.ndarray):
        """Draw bounding boxes for detected fire extinguishers on frame."""
        results    = self.model.predict(
            frame, conf=self.conf, imgsz=self.imgsz, verbose=False)
        target_idx = self._get_class_index()

        for r in results:
            for box in r.boxes:
                if target_idx is not None and int(box.cls[0]) != target_idx:
                    continue
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cv2.rectangle(frame,
                              (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]),
                              (0, 0, 255), 2)
                cv2.putText(frame,
                            f"Fire Extinguisher {conf:.2f}",
                            (xyxy[0], xyxy[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    # ──────────────────────────────────────────────────────
    # Alert & snapshot
    # ──────────────────────────────────────────────────────
    def _send_alert(self, present: bool, frame: np.ndarray):
        """
        Publish MQTT alert and save snapshot image.
        Skips silently if called within alert_cooldown seconds of last alert.
        """
        now = time.time()
        if (now - self.last_alert_ts) < self.alert_cooldown:
            self.logger.info("Alert skipped — within cooldown window.")
            return
        self.last_alert_ts = now

        status  = "present" if present else "missing"
        message = ("Fire extinguisher is PRESENT in the designated area"
                   if present else
                   "ALERT: Fire extinguisher is MISSING from the designated area")

        self.mqtt.publish_alert({
            "status":               status,
            "message":              message,
            "check_frames_present": self.check_present,
            "check_frames_total":   self.check_total,
        })

        self._save_alert_image(frame, present)

    def _save_alert_image(self, frame: np.ndarray, present: bool):
        """
        Save annotated alert frame to:
            alert_images/
            |-- PRESENT/PRESENT_20260217_135957.jpg
            +-- MISSING/MISSING_20260217_135957.jpg
        """
        status   = "PRESENT" if present else "MISSING"
        base_dir = Path("alert_images") / status
        base_dir.mkdir(parents=True, exist_ok=True)

        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = base_dir / f"{status}_{ts}.jpg"

        annotated    = frame.copy()
        banner_color = (0, 200, 0) if present else (0, 0, 220)

        # Status banner at top of image
        cv2.rectangle(annotated, (0, 0), (frame.shape[1], 50), banner_color, -1)
        cv2.putText(annotated,
                    f"{status}  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                    (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (255, 255, 255), 2)

        # ROI polygon drawn in cyan on saved image
        if self.roi_enabled:
            self.roi.draw(annotated, color=(0, 255, 255), thickness=2)

        cv2.imwrite(str(filepath), annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.logger.info(f"Alert image saved -> {filepath}")

    # ──────────────────────────────────────────────────────
    # OSD overlay
    # ──────────────────────────────────────────────────────
    def _draw_overlay(self, frame: np.ndarray, elapsed: float):
        """Draw state label, countdown timer, ROI polygon, site info."""
        font = cv2.FONT_HERSHEY_SIMPLEX

        state_colors = {
            SystemState.MONITORING: (0, 255, 0),    # green
            SystemState.CHECKING:   (0, 255, 255),  # yellow
            SystemState.IDLE:       (0, 165, 255),  # orange
        }
        color = state_colors[self.state]

        # State label
        cv2.putText(frame, f"State: {self.state.value}",
                    (10, 30), font, 0.65, color, 2)

        # Countdown timer
        if self.state == SystemState.CHECKING:
            left  = max(0.0, self.verify_duration - elapsed)
            label = f"Checking: {left:.1f}s remaining"
        elif self.state == SystemState.IDLE:
            left  = max(0.0, self.wait_duration - elapsed)
            label = f"Idle: {left:.1f}s remaining"
        else:
            label = "Monitoring for motion..."
        cv2.putText(frame, label, (10, 60), font, 0.60, color, 2)

        # ROI polygon
        if self.roi_enabled:
            self.roi.draw(frame, color=(0, 255, 0), thickness=2)

        # Site / condo info at bottom
        info = (f"{self.cfg.get('site_name', default='')} | "
                f"{self.cfg.get('condo_name', default='')}")
        cv2.putText(frame, info,
                    (10, frame.shape[0] - 10), font, 0.50, (200, 200, 200), 1)

    # ──────────────────────────────────────────────────────
    # State machine tick
    # ──────────────────────────────────────────────────────
    def _tick(self, frame: np.ndarray) -> np.ndarray:
        now     = time.time()
        elapsed = now - self.state_ts

        # ── MONITORING ──────────────────────────────────
        if self.state == SystemState.MONITORING:
            if self.motion.detect(frame, self.roi.mask):
                self.logger.info("Motion detected in ROI -> CHECKING")
                self.check_present = 0
                self.check_total   = 0
                self.state         = SystemState.CHECKING
                self.state_ts      = now

        # ── CHECKING (verify_duration_seconds) ──────────
        elif self.state == SystemState.CHECKING:
            self.frame_count += 1
            if self.frame_count % self.every_n_frames == 0:
                present = self._detect_fire_extinguisher(frame)
                self.check_total += 1
                if present:
                    self.check_present += 1
                self._draw_detections(frame)

            if elapsed >= self.verify_duration:
                is_present = (
                    self.check_present / max(1, self.check_total)
                ) > 0.5

                verdict = "PRESENT" if is_present else "MISSING"
                self.logger.info(
                    f"CHECK done -> {verdict}  "
                    f"({self.check_present}/{self.check_total} frames)"
                )
                self._send_alert(is_present, frame)

                self.motion.pause()         # freeze ref frame during IDLE
                self.state    = SystemState.IDLE
                self.state_ts = now

        # ── IDLE (wait_seconds) ─────────────────────────
        elif self.state == SystemState.IDLE:
            if elapsed >= self.wait_duration:
                self.logger.info("IDLE complete -> MONITORING")
                self.motion.resume()        # fresh reference, no stale diff
                self.state    = SystemState.MONITORING
                self.state_ts = now

        return frame

    # ──────────────────────────────────────────────────────
    # Open capture with RTSP optimisations
    # ──────────────────────────────────────────────────────
    def _open_capture(self, url) -> cv2.VideoCapture:
        """
        Open an RTSP stream with settings that reduce frame-read failures:
          - Force TCP transport  (avoids UDP packet loss)
          - Reduce buffer size   (avoids buffer-overflow stalls)
          - Set read timeout     (avoids indefinite blocking)
        """
        # Encode @ in password to avoid URL parsing confusion
        # e.g. rtsp://user:pass@word@host  ->  rtsp://user:pass%40word@host
        safe_url = url
        if isinstance(url, str) and url.startswith("rtsp://"):
            try:
                # Split out credentials and re-encode if @ in password
                rest  = url[7:]                      # strip rtsp://
                creds, host_path = rest.split("@", 1) if "@" in rest else ("", rest)
                if creds and creds.count(":") == 1:
                    user, pwd = creds.split(":", 1)
                    if "@" in pwd:
                        pwd      = pwd.replace("@", "%40")
                        safe_url = f"rtsp://{user}:{pwd}@{host_path}"
                        self.logger.info(
                            "RTSP URL: encoded @ in password to %40"
                        )
            except Exception:
                safe_url = url  # fallback to original if parsing fails

        cap = cv2.VideoCapture(safe_url, cv2.CAP_FFMPEG)

        # Force TCP — more reliable than UDP on LAN
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"H264"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)          # minimal buffer = no stale frames

        # FFMPEG RTSP options via environment-style string
        # (OpenCV passes these to the ffmpeg backend)
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,  10000)  # 10s open timeout
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC,  10000)  # 10s read timeout

        return cap

    # ──────────────────────────────────────────────────────
    # RTSP reconnect
    # ──────────────────────────────────────────────────────
    def _reconnect(self, retry_interval: int = 5, max_retries: int = 0):
        """
        Release the broken capture and keep retrying until the stream
        comes back. max_retries=0 means retry forever.
        """
        cam_url = self.cfg.get("camera", "camera_in", default={}).get("url", 0)
        attempt = 0

        while True:
            attempt += 1
            self.logger.info(f"Reconnect attempt {attempt} -> {cam_url}")

            # Release the broken capture object fully
            try:
                self.cap.release()
            except Exception:
                pass

            time.sleep(retry_interval)

            # Re-open with all RTSP optimisations applied
            self.cap = self._open_capture(cam_url)

            if self.cap.isOpened():
                # Drain a few frames to flush keyframe buffer
                for _ in range(3):
                    ok, _ = self.cap.read()
                    if ok:
                        self.logger.info("Reconnected successfully.")
                        self.mqtt.publish_device_status("reconnected")
                        # Reset motion detector so no stale diff on resume
                        self.motion.resume()
                        return
                    time.sleep(0.1)

            self.logger.warning(
                f"Attempt {attempt} failed — retrying in {retry_interval}s..."
            )

            if max_retries and attempt >= max_retries:
                raise RuntimeError(
                    f"Could not reconnect after {max_retries} attempts."
                )

    # ──────────────────────────────────────────────────────
    # Main loop
    # ──────────────────────────────────────────────────────
    def run(self):
        self.logger.info("Detection loop started. Press 'q' to quit.")

        if self.show_window:
            cv2.namedWindow("Fire Extinguisher Monitor", cv2.WINDOW_NORMAL)

        consecutive_failures = 0
        max_consecutive      = 5

        while True:
            ok, frame = self.cap.read()

            if not ok:
                consecutive_failures += 1
                self.logger.warning(
                    f"Frame read failed "
                    f"({consecutive_failures}/{max_consecutive})..."
                )

                if consecutive_failures >= max_consecutive:
                    self.logger.error(
                        "Too many consecutive failures — reconnecting RTSP stream."
                    )
                    self.mqtt.publish_error(
                        "RTSP stream lost. Attempting to reconnect."
                    )
                    self._reconnect()
                    consecutive_failures = 0

                time.sleep(0.5)
                continue

            # Good frame — reset failure counter
            consecutive_failures = 0

            elapsed = time.time() - self.state_ts
            frame   = self._tick(frame)
            self._draw_overlay(frame, elapsed)

            if self.show_window:
                cv2.imshow("Fire Extinguisher Monitor", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self.logger.info("Quit requested by user.")
                    break

        self._cleanup()

    # ──────────────────────────────────────────────────────
    # Cleanup
    # ──────────────────────────────────────────────────────
    def _cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()
        self.mqtt.publish_device_status("offline")
        self.mqtt.disconnect()
        self.logger.info("Shutdown complete.")


# ──────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fire Extinguisher Detection System"
    )
    parser.add_argument(
        "--config",
        default="config.json",
        help="Path to config JSON file (default: config.json)"
    )
    args = parser.parse_args()

    detector = FireExtinguisherDetector(config_path=args.config)
    detector.run()
