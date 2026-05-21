"""Standalone latency benchmark for RF-DETR predict().

Compares 4 scenarios so we can isolate where live-app slowdown comes from:
  1. Tight loop (best-case GPU)
  2. Loop with sleep gap (simulates idle-time power drop)
  3. Loop with RealSense streaming concurrently (no actual frame use)
  4. Loop pulling actual RealSense frames

Usage:
    python scripts/bench_predict.py
    python scripts/bench_predict.py --model seg-nano --dtype float16
    python scripts/bench_predict.py --image data/inputs/snap_20260502_201623.jpg
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

MODEL_REGISTRY = {
    "seg-nano":   "RFDETRSegNano",
    "seg-small":  "RFDETRSegSmall",
    "seg-medium": "RFDETRSegMedium",
    "seg-large":  "RFDETRSegLarge",
}


def bench(label, fn, n=30):
    torch.cuda.synchronize()
    times = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times = sorted(times)
    print(f"  {label:35s}  median={times[n//2]:5.1f}ms  "
          f"min={times[0]:5.1f}  max={times[-1]:5.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODEL_REGISTRY.keys(), default="seg-nano")
    ap.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--image", type=str,
                    default="data/inputs/snap_20260502_201623.jpg")
    args = ap.parse_args()

    import rfdetr
    print(f"loading {args.model} (dtype={args.dtype}) ...")
    cls = getattr(rfdetr, MODEL_REGISTRY[args.model])
    m = cls()
    m.optimize_for_inference(dtype=args.dtype)
    print(f"  optimized dtype: {m._optimized_dtype}")
    print(f"  is_optimized:    {m._is_optimized_for_inference}")
    print()

    img_path = Path(args.image)
    if not img_path.exists():
        raise SystemExit(f"image not found: {img_path}")
    img_bgr = cv2.imread(str(img_path))
    img_bgr = cv2.resize(img_bgr, (640, 480))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # warmup
    for _ in range(20):
        d = m.predict(img_rgb, threshold=args.threshold)
    torch.cuda.synchronize()
    print(f"warmup done — detections in test image: {len(d)}\n")

    # GPU clock state before
    import subprocess
    def gpu_state():
        out = subprocess.check_output(
            "nvidia-smi --query-gpu=clocks.gr,clocks.mem,power.draw,pstate "
            "--format=csv,noheader,nounits", shell=True).decode().strip()
        return out

    print(f"GPU state pre-test:  {gpu_state()}")
    print()

    print("[A] CONTROL: predict-only loops")
    bench("tight loop (no gap)", lambda: m.predict(img_rgb, threshold=args.threshold))
    bench("gap=15ms (~match live cadence)",
          lambda: (time.sleep(0.015), m.predict(img_rgb, threshold=args.threshold))[1])
    bench("gap=100ms",
          lambda: (time.sleep(0.100), m.predict(img_rgb, threshold=args.threshold))[1])
    print(f"GPU state after [A]: {gpu_state()}")
    print()

    print("[B] WITH RealSense streaming in background (frames discarded)")
    try:
        import pyrealsense2 as rs
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        pipeline.start(config)
        for _ in range(10):
            pipeline.wait_for_frames()  # drain warmup

        bench("RS streaming, predict static img",
              lambda: m.predict(img_rgb, threshold=args.threshold))

        def predict_live_frame():
            f = pipeline.wait_for_frames().get_color_frame()
            arr = np.asanyarray(f.get_data())
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            return m.predict(arr, threshold=args.threshold)

        bench("RS streaming, predict live frame", predict_live_frame)
        pipeline.stop()
        print(f"GPU state after [B]: {gpu_state()}")
    except Exception as e:
        print(f"  (RealSense skipped: {e})")


if __name__ == "__main__":
    main()
