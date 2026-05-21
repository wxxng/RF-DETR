"""Open a camera, preview, save a frame on SPACE, quit on ESC/Q.

Usage:
    python scripts/capture_snapshot.py                 # default /dev/video4 (RealSense RGB)
    python scripts/capture_snapshot.py --device 0      # try other indices if the default is blank
    python scripts/capture_snapshot.py --name cube_01  # custom output filename stem
"""
import argparse
import time
from pathlib import Path

import cv2

OUT_DIR = Path("data/inputs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=4,
                    help="V4L2 index. D435i RGB is usually 4; try 0/2 if the preview is dark.")
    ap.add_argument("--width",  type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--name",   type=str, default="snap",
                    help="filename stem; a timestamp is appended on save")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"could not open /dev/video{args.device}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    print("[SPACE] save frame   [Q / ESC] quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("frame read failed — try a different --device index")
            break

        preview = frame.copy()
        cv2.putText(preview, "SPACE: save   Q/ESC: quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("capture", preview)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            ts = time.strftime("%Y%m%d_%H%M%S")
            out = OUT_DIR / f"{args.name}_{ts}.jpg"
            cv2.imwrite(str(out), frame)
            print(f"saved -> {out}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
