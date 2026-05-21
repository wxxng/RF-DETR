"""Record RealSense D435/D435i color stream to MP4.

Usage:
    python scripts/record_realsense.py
    python scripts/record_realsense.py --width 848 --height 480 --fps 60
    python scripts/record_realsense.py --name cup_session_01
    python scripts/record_realsense.py --duration 30        # auto-stop after 30s

Keys:
    SPACE     save current frame as jpg
    q / ESC   stop and quit
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

OUT_DIR = Path("data/recordings")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width",  type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps",    type=int, default=30)
    ap.add_argument("--name",   type=str, default=None,
                    help="Output filename stem (default: timestamp)")
    ap.add_argument("--duration", type=float, default=None,
                    help="Auto-stop after N seconds (default: until 'q')")
    ap.add_argument("--codec", type=str, default="mp4v",
                    help="FOURCC codec (mp4v / avc1 / X264)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = args.name or time.strftime("rec_%Y%m%d_%H%M%S")
    video_path = OUT_DIR / f"{stem}.mp4"

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    pipeline.start(config)
    print(f"streaming color {args.width}x{args.height}@{args.fps}")

    fourcc = cv2.VideoWriter_fourcc(*args.codec)
    writer = cv2.VideoWriter(str(video_path), fourcc, args.fps,
                             (args.width, args.height))
    if not writer.isOpened():
        pipeline.stop()
        raise SystemExit(f"could not open VideoWriter (codec={args.codec})")

    print(f"recording -> {video_path}")
    print("[SPACE] snapshot   [Q/ESC] stop")

    win = "RealSense Recording"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, args.width, args.height)

    t_start = time.time()
    t_prev, fps_disp = t_start, 0.0
    frame_count = 0
    snap_count = 0

    try:
        while True:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=1000)
            except RuntimeError:
                continue
            color = frames.get_color_frame()
            if not color:
                continue

            frame = np.asanyarray(color.get_data())
            writer.write(frame)
            frame_count += 1

            now = time.time()
            fps_disp = 0.9 * fps_disp + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now
            elapsed = now - t_start

            preview = frame.copy()
            cv2.circle(preview, (args.width - 30, 25), 8, (0, 0, 255), -1)
            cv2.putText(preview, "REC", (args.width - 65, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(preview,
                        f"{fps_disp:5.1f} FPS  |  {elapsed:5.1f}s  |  {frame_count} frames",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow(win, preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                snap_path = OUT_DIR / f"{stem}_snap{snap_count:03d}.jpg"
                cv2.imwrite(str(snap_path), frame)
                print(f"  snap -> {snap_path}")
                snap_count += 1

            if args.duration is not None and elapsed >= args.duration:
                print(f"reached --duration {args.duration}s, stopping")
                break

    finally:
        writer.release()
        pipeline.stop()
        cv2.destroyAllWindows()
        size_mb = video_path.stat().st_size / 1024 / 1024 if video_path.exists() else 0
        print(f"saved -> {video_path}  ({frame_count} frames, {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
