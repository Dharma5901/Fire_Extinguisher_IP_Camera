"""
Region Selector Utility
=======================
Run this script ONCE to click the corners of your ROI on a live
camera frame or a static image. The resulting coordinates are saved
into config.json under:

    camera → camera_in → region → region_in

Usage:
    python region_selector.py                     # uses config.json
    python region_selector.py --config cfg.json   # custom config
    python region_selector.py --image sample.jpg  # use a static image

Controls:
    Left-click  → add a point
    r           → reset all points
    s / Enter   → save to config and exit
    q / Esc     → quit without saving
"""

import cv2
import json
import argparse
import numpy as np
from pathlib import Path


# ──────────────────────────────────────────────────────────
# Global state
# ──────────────────────────────────────────────────────────
points     = []
frame_orig = None          # clean copy used for redrawing


# ──────────────────────────────────────────────────────────
# Mouse callback
# ──────────────────────────────────────────────────────────
def mouse_cb(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        print(f"  Point {len(points)}: ({x}, {y})")


# ──────────────────────────────────────────────────────────
# Draw overlay
# ──────────────────────────────────────────────────────────
def draw_overlay(frame: np.ndarray) -> np.ndarray:
    vis = frame.copy()

    for i, pt in enumerate(points):
        cv2.circle(vis, tuple(pt), 6, (0, 255, 255), -1)
        cv2.putText(vis, str(i + 1), (pt[0] + 8, pt[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    if len(points) >= 2:
        pts_np = np.array(points, dtype=np.int32)
        cv2.polylines(vis, [pts_np], isClosed=(len(points) >= 3),
                      color=(0, 255, 0), thickness=2)

    status = ("LClick=add point  |  r=reset  |  s/Enter=save  |  q/Esc=quit  "
              f"|  Points: {len(points)}")
    cv2.putText(vis, status, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1,
                cv2.LINE_AA)

    return vis


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────
def main():
    global points, frame_orig

    parser = argparse.ArgumentParser(description="Interactive ROI Region Selector")
    parser.add_argument("--config", default="config.json",
                        help="Path to config JSON (default: config.json)")
    parser.add_argument("--image",  default=None,
                        help="Path to a static image instead of live camera")
    args = parser.parse_args()

    config_path = args.config

    # ── Load config ───────────────────────────────────────
    with open(config_path, "r") as f:
        config = json.load(f)

    # ── Grab a frame ─────────────────────────────────────
    if args.image:
        frame_orig = cv2.imread(args.image)
        if frame_orig is None:
            raise FileNotFoundError(f"Cannot open image: {args.image}")
        print(f"[INFO] Using static image: {args.image}")
    else:
        cam_url = config["camera"]["camera_in"]["url"]
        print(f"[INFO] Opening camera: {cam_url}")
        cap = cv2.VideoCapture(cam_url)
        ret, frame_orig = cap.read()
        cap.release()
        if not ret:
            raise RuntimeError(f"Cannot open camera / video source: {cam_url}")
        print("[INFO] Captured frame from camera.")

    h, w = frame_orig.shape[:2]
    print(f"[INFO] Frame resolution: {w} x {h}")

    # Pre-load existing points so user can see current ROI
    existing = config["camera"]["camera_in"]["region"].get("region_in", [])
    if existing:
        points = [list(p) for p in existing]
        print(f"[INFO] Loaded {len(points)} existing point(s) from config.")

    # ── Setup window ─────────────────────────────────────
    win = "Region Selector"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, mouse_cb)

    print("\n[Controls]")
    print("  Left-click → add a point")
    print("  r          → reset points")
    print("  s / Enter  → save & exit")
    print("  q / Esc    → quit without saving\n")

    # ── Event loop ────────────────────────────────────────
    while True:
        display = draw_overlay(frame_orig)
        cv2.imshow(win, display)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r"):
            points = []
            print("  Points reset.")

        elif key in (ord("s"), 13):          # 13 = Enter
            if len(points) < 3:
                print("  [WARNING] Need at least 3 points. Keep clicking.")
                continue

            # ── Save into correct config path ────────────
            # camera → camera_in → region → region_in
            config["camera"]["camera_in"]["region"]["region_in"] = points
            config["camera"]["camera_in"]["region"]["status"]    = True

            with open(config_path, "w") as f:
                json.dump(config, f, indent=2)

            print(f"\n  Saved {len(points)} points → "
                  f"config[camera][camera_in][region][region_in]")
            for i, p in enumerate(points):
                print(f"    Point {i + 1}: {p}")
            print(f"  Config written to: {config_path}")
            break

        elif key in (ord("q"), 27):          # 27 = Esc
            print("  Quit without saving.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
