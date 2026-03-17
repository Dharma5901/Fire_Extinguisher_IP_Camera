"""
mqtt_manager.py
================
Handles all MQTT connectivity for the Fire Extinguisher Detection System.

Responsibilities:
  - Connect / reconnect to broker
  - Publish alert, device status, and error messages
  - Run optional heartbeat thread
  - Thread-safe publish via Lock

Usage:
    from mqtt_manager import MQTTManager
    mqtt = MQTTManager(cfg, logger)
    mqtt.publish_alert(payload)
    mqtt.publish_error("something went wrong")
    mqtt.disconnect()
"""

import json
import time
import logging
import threading
import paho.mqtt.client as mqtt
from datetime import datetime


class MQTTManager:
    """
    Thread-safe MQTT client with auto-reconnect and optional heartbeat.

    Topics are read from config.json:
        mqtt.topics.alert   → fire extinguisher present/missing alert
        mqtt.topics.device  → device status / heartbeat
        mqtt.topics.error   → system error notifications
    """

    def __init__(self, cfg, logger: logging.Logger):
        self.cfg = cfg
        self.logger = logger

        self._connected = False
        self._lock = threading.Lock()

        # ── Read broker settings from config ─────────────
        self.broker = cfg.get("mqtt", "broker", default="localhost")
        self.port = cfg.get("mqtt", "port", default=1883)
        self.username = cfg.get("mqtt", "username", default="")
        self.password = cfg.get("mqtt", "password", default="")

        # ── Read topics from config ───────────────────────
        self.topic_alert = cfg.get(
            "mqtt", "topics", "alert", default="fire_extinguisher/alert"
        )
        self.topic_device = cfg.get(
            "mqtt", "topics", "device", default="fire_extinguisher/device"
        )
        self.topic_error = cfg.get(
            "mqtt", "topics", "error", default="fire_extinguisher/error"
        )

        # ── Build MQTT client ────────────────────────────
        self.client = mqtt.Client(client_id="fire_extinguisher_detector")

        if self.username:
            self.client.username_pw_set(self.username, self.password)

        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect

        # ── Initial connection ───────────────────────────
        self._connect()

        # ── Heartbeat thread (optional) ──────────────────
        hb_cfg = cfg.get("mqtt_heartbeat", default={})
        if hb_cfg.get("enabled", False):
            interval = hb_cfg.get("interval_seconds", 300)
            hb_topic = hb_cfg.get("topic", self.topic_device)
            hb_payload = hb_cfg.get("payload", {})
            t = threading.Thread(
                target=self._heartbeat_loop,
                args=(interval, hb_topic, hb_payload),
                daemon=True,
            )
            t.start()
            self.logger.info(
                f"MQTT heartbeat started — every {interval}s on '{hb_topic}'"
            )

    # ──────────────────────────────────────────────────────
    # Connection callbacks
    # ──────────────────────────────────────────────────────
    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self._connected = True
            self.logger.info(f"MQTT connected → {self.broker}:{self.port}")
        else:
            self._connected = False
            self.logger.error(f"MQTT connection refused (rc={rc})")

    def _on_disconnect(self, client, userdata, rc):
        self._connected = False
        self.logger.warning(f"MQTT disconnected (rc={rc}) — retrying in 5s…")
        time.sleep(5)
        self._connect()

    # ──────────────────────────────────────────────────────
    # Connect
    # ──────────────────────────────────────────────────────
    def _connect(self):
        try:
            self.client.connect(self.broker, self.port, keepalive=60)
            self.client.loop_start()
        except Exception as e:
            self.logger.error(f"MQTT _connect error: {e}")

    # ──────────────────────────────────────────────────────
    # Core publish (thread-safe)
    # ──────────────────────────────────────────────────────
    def publish(self, topic: str, payload: dict):
        """
        Serialize payload to JSON and publish to the given topic.
        Silently skips if not connected (logs a warning).
        """
        with self._lock:
            if not self._connected:
                self.logger.warning(
                    f"MQTT not connected — skipped publish to '{topic}'"
                )
                return
            try:
                msg = json.dumps(payload)
                self.client.publish(topic, msg, qos=1)
                self.logger.info(f"MQTT ► {topic} | {msg}")
            except Exception as e:
                self.logger.error(f"MQTT publish error on '{topic}': {e}")

    # ──────────────────────────────────────────────────────
    # Convenience publishers
    # ──────────────────────────────────────────────────────
    def publish_alert(self, payload: dict):
        """
        Publish a fire extinguisher PRESENT / MISSING alert.
        Automatically adds site and condo from config if not present.
        """
        payload.setdefault("site", self.cfg.get("site_name", default=""))
        payload.setdefault("condo", self.cfg.get("condo_name", default=""))
        payload.setdefault("timestamp", datetime.now().isoformat())
        self.publish(self.topic_alert, payload)

    def publish_device_status(self, status: str, extra: dict = None):
        """
        Publish a device / status message to the device topic.
        e.g. publish_device_status("online")
        """
        payload = {
            "timestamp": datetime.now().isoformat(),
            "site": self.cfg.get("site_name", default=""),
            "condo": self.cfg.get("condo_name", default=""),
            "status": status,
        }
        if extra:
            payload.update(extra)
        self.publish(self.topic_device, payload)

    def publish_error(self, error_msg: str):
        """
        Publish an error notification to the error topic.
        e.g. publish_error("RTSP stream lost")
        """
        self.publish(
            self.topic_error,
            {
                "timestamp": datetime.now().isoformat(),
                "site": self.cfg.get("site_name", default=""),
                "condo": self.cfg.get("condo_name", default=""),
                "error": error_msg,
            },
        )

    # ──────────────────────────────────────────────────────
    # Heartbeat loop (runs in background thread)
    # ──────────────────────────────────────────────────────
    def _heartbeat_loop(self, interval: int, topic: str, extra_payload: dict):
        """
        Publishes a heartbeat message every `interval` seconds.
        Keeps running until the process exits (daemon thread).
        """
        while True:
            time.sleep(interval)
            payload = {
                "timestamp": datetime.now().isoformat(),
                "site": self.cfg.get("site_name", default=""),
                "condo": self.cfg.get("condo_name", default=""),
            }
            payload.update(extra_payload)
            self.publish(topic, payload)

    # ──────────────────────────────────────────────────────
    # Graceful shutdown
    # ──────────────────────────────────────────────────────
    def disconnect(self):
        """Stop the MQTT loop and disconnect cleanly."""
        self.logger.info("MQTT disconnecting…")
        self.client.loop_stop()
        self.client.disconnect()
        self.logger.info("MQTT disconnected.")
