"""Real-time RF-DETR segmentation on a RealSense D435/D435i with depth visualization.

Capture + inference runs in a background worker thread; the main thread
handles drawing and display, so predict() can run back-to-back without
GPU clocks dropping during CPU-bound visualization work.

Display: left = color + segmentation contours, right = depth colormap with mask overlay.

Usage:
    python scripts/realtime_seg_depth.py
    python scripts/realtime_seg_depth.py --target bottle
    python scripts/realtime_seg_depth.py --target red_apple --model seg-nano --checkpoint path/to/ckpt.pth
    python scripts/realtime_seg_depth.py --record                    # save side-by-side video
    python scripts/realtime_seg_depth.py --record --record-out my_session

Keys:
    q / ESC   quit
    r         toggle recording on/off
"""
import argparse
import os
import socket
import struct
import threading
import time
from collections import deque
from pathlib import Path
from queue import Queue, Empty, Full

import cv2
import numpy as np
import pyrealsense2 as rs
import supervision as sv
from rfdetr.assets.coco_classes import COCO_CLASSES

OUT_DIR = Path("data/recordings")

MODEL_REGISTRY = {
    "seg-nano":   "RFDETRSegNano",
    "seg-small":  "RFDETRSegSmall",
    "seg-medium": "RFDETRSegMedium",
    "seg-large":  "RFDETRSegLarge",
}

PALETTE = sv.ColorPalette.from_hex([
    "#ffff00", "#ff9b00", "#ff8080", "#ff66b2", "#ff66ff", "#b266ff",
    "#9999ff", "#3399ff", "#66ffff", "#33ff99", "#66ff66", "#99ff00",
])


def detect_num_classes(checkpoint_path: str) -> int | None:
    import torch
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    args = ckpt.get("args", None) if isinstance(ckpt, dict) else None
    if args is None:
        return None
    cn = args.get("class_names") if isinstance(args, dict) else getattr(args, "class_names", None)
    if cn:
        return len(cn)
    nc = args.get("num_classes") if isinstance(args, dict) else getattr(args, "num_classes", None)
    return nc if isinstance(nc, int) else None


def load_model(name: str, dtype: str = "float16",
               checkpoint: str | None = None, num_classes: int | None = None):
    import rfdetr
    cls = getattr(rfdetr, MODEL_REGISTRY[name])
    kwargs = {}
    if checkpoint:
        kwargs["pretrain_weights"] = checkpoint
    if num_classes is not None:
        kwargs["num_classes"] = num_classes
    model = cls(**kwargs)

    # Workaround for rfdetr bug: when overriding num_classes, num_select reverts
    # to RFDETRBaseConfig default (300) instead of the size-specific default,
    # which can exceed num_queries * (num_classes+1) and crash postprocess topk.
    nq = model.model.args.num_queries
    nc = model.model.args.num_classes or 0
    max_select = nq * (nc + 1)
    if model.model.postprocess.num_select > max_select:
        new_ns = min(nq, max_select)
        print(f"  patching num_select: {model.model.postprocess.num_select} -> {new_ns}")
        model.model.postprocess.num_select = new_ns
        model.model.args.num_select = new_ns

    model.optimize_for_inference(dtype=dtype)
    return model


def target_id_for(model, name: str, use_model_classes: bool) -> int:
    if use_model_classes:
        names = list(model.class_names)
        if name in names:
            return names.index(name)
        raise SystemExit(
            f"unknown class '{name}' in checkpoint. available: {names}"
        )
    matches = [cid for cid, n in COCO_CLASSES.items() if n == name]
    if not matches:
        raise SystemExit(
            f"unknown class '{name}'. examples: person, bottle, cup, apple, dog, chair"
        )
    return matches[0]


def make_name_lookup(model, use_model_classes: bool):
    if use_model_classes:
        names = list(model.class_names)
        n = len(names)
        return lambda cid: names[int(cid)] if 0 <= int(cid) < n else f"class_{int(cid)}"
    return lambda cid: COCO_CLASSES.get(int(cid), f"class_{int(cid)}")


def draw_contours(frame: np.ndarray, detections: sv.Detections,
                  palette: sv.ColorPalette, thickness: int = 2) -> np.ndarray:
    if detections.mask is None:
        return frame
    for i, mask in enumerate(detections.mask):
        color = palette.by_idx(int(detections.class_id[i]))
        bgr = (color.b, color.g, color.r)
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(frame, contours, -1, bgr, thickness)
    return frame


# Output tensor spec — must match the trained policy / UDP receiver.
DEPTH_OUT_H = 108
DEPTH_OUT_W = 144
DEPTH_MAX_M = 5.0   # clip(depth_m, 0, 5) / 5  →  [0, 1]

# UDP DEPTH_OBS protocol (matches receiver in interface_wrapper.py).
UDP_MAGIC = 0xD3D7D006
UDP_DEFAULT_HOST = "127.0.0.1"
UDP_DEFAULT_PORT = int(os.environ.get("HOLOSOMA_DEPTH_OBS_PORT", "10006"))


def clean_real_depth_edges(depth: np.ndarray,
                           delta_thresh: float = 0.2,
                           kernel: int = 3) -> np.ndarray:
    """Remove D435 false-FAR outliers near depth discontinuities.

    For each pixel, compares depth to the minimum of its ``kernel×kernel``
    neighborhood (over valid >0 pixels). A pixel whose depth exceeds the
    neighborhood minimum by more than ``delta_thresh`` meters is flagged as
    a stereo-matching edge outlier and zeroed. Works on (H, W) or (T, H, W).
    """
    import torch
    if depth.ndim == 2:
        d = depth[None]
    elif depth.ndim == 3:
        d = depth
    else:
        raise ValueError(f"depth shape: {depth.shape}")
    t = torch.from_numpy(d.astype(np.float32)).unsqueeze(1)            # (T, 1, H, W)
    valid = (t > 1e-4)
    big = torch.where(valid, t, torch.full_like(t, 1e6))
    nbr_min = -torch.nn.functional.max_pool2d(
        -big, kernel_size=kernel, stride=1, padding=kernel // 2
    )
    is_outlier = valid & (t > nbr_min + delta_thresh)
    out = torch.where(is_outlier, torch.zeros_like(t), t).squeeze(1).numpy()
    return out[0] if depth.ndim == 2 else out


def make_depth_tensor(depth_arr: np.ndarray,
                      detections: sv.Detections,
                      depth_scale: float,
                      out_h: int = DEPTH_OUT_H,
                      out_w: int = DEPTH_OUT_W,
                      max_depth_m: float = DEPTH_MAX_M,
                      clean_edges: bool = True) -> np.ndarray:
    """Build the exact tensor that will be sent over UDP.

    Returns: (out_h, out_w) float32 in [0, 1].
        - 0.0   → outside any detection mask (or no detections)
        - >0    → distance / max_depth_m (clipped)

    Mask is applied at full resolution first, then NEAREST-resized so mask
    boundaries stay crisp (no zero-bleeding into valid pixels).
    """
    if detections.mask is None or len(detections) == 0:
        return np.zeros((out_h, out_w), dtype=np.float32)

    depth_m = depth_arr.astype(np.float32) * depth_scale     # full-res meters
    if clean_edges:
        depth_m = clean_real_depth_edges(depth_m)
    union_mask = np.any(detections.mask, axis=0)             # full-res bool
    depth_m = np.where(union_mask, depth_m, 0.0)             # zero outside

    depth_lowres = cv2.resize(depth_m, (out_w, out_h),
                              interpolation=cv2.INTER_NEAREST)
    depth_clipped = np.clip(depth_lowres, 0.0, max_depth_m)
    return (depth_clipped / max_depth_m).astype(np.float32)


def vis_depth_tensor(tensor: np.ndarray,
                     target_size: tuple[int, int]) -> np.ndarray:
    """Render the (out_h, out_w) [0,1] tensor to a BGR display panel of target_size=(W, H).

    Matches `_depth_to_rgb` in test_ott_mw.py:1743 — close → warm (red),
    far → cool (blue), background (0) → black. Inversion is required because
    the policy's training-time mp4 used (1 - depth_norm) before the colormap.

    Upscales with NEAREST so individual cells are visible — confirms what
    will actually be transmitted, blocky pixels and all.
    """
    bg_mask = tensor < 1e-4
    inverted = np.where(bg_mask, 0.0, 1.0 - tensor)
    gray = (inverted * 255.0).clip(0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    colored[bg_mask] = (0, 0, 0)
    return cv2.resize(colored, target_size, interpolation=cv2.INTER_NEAREST)


class FrameSource:
    """Abstract source of synchronized (color BGR uint8, depth uint16, depth_scale meters/count) frames.

    Implementations must be thread-safe for `get_frame` from a single consumer
    (the InferenceWorker thread).
    """

    def get_frame(self, timeout_s: float) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Block up to `timeout_s` for the next frame. Returns None on timeout."""
        raise NotImplementedError

    def stop(self) -> None:
        """Release any underlying resources (camera handle, ROS node, threads)."""
        raise NotImplementedError


class RealSenseSource(FrameSource):
    """Direct librealsense pipeline. Owns the camera USB device exclusively."""

    def __init__(self, width: int, height: int, fps: int):
        self.width, self.height, self.fps = width, height, fps
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        profile = self.pipeline.start(config)
        self.depth_scale = (profile.get_device()
                            .first_depth_sensor()
                            .get_depth_scale())
        self.align = rs.align(rs.stream.color)

    def get_frame(self, timeout_s: float) -> tuple[np.ndarray, np.ndarray, float] | None:
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=int(timeout_s * 1000))
        except RuntimeError:
            return None
        aligned = self.align.process(frames)
        color = aligned.get_color_frame()
        depth = aligned.get_depth_frame()
        if not color or not depth:
            return None
        frame_bgr = np.asanyarray(color.get_data())
        depth_arr = np.asanyarray(depth.get_data())   # uint16, raw counts
        return frame_bgr, depth_arr, self.depth_scale

    def stop(self) -> None:
        self.pipeline.stop()


class RosSource(FrameSource):
    """ROS 2 subscriber. Use when realsense2_camera_node already owns the device.

    Subscribes to two image topics, pairs them with ApproximateTimeSynchronizer,
    converts via cv_bridge, and exposes the latest pair via a maxsize=1 queue.

    rclpy / cv_bridge / message_filters are imported lazily so users running
    `--source realsense` need not have ROS installed.
    """

    def __init__(self,
                 color_topic: str = "/camera/camera/color/image_raw",
                 depth_topic: str = "/camera/camera/aligned_depth_to_color/image_raw",
                 sync_slop: float = 0.05):
        # Lazy imports — only required for ROS mode.
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Image
        import message_filters
        from cv_bridge import CvBridge

        self._rclpy = rclpy
        self._bridge = CvBridge()
        self.color_topic = color_topic
        self.depth_topic = depth_topic
        self.sync_slop = sync_slop

        # latest-pair buffer with drop-on-full semantics
        self._frame_q: Queue = Queue(maxsize=1)

        if not rclpy.ok():
            rclpy.init()

        self.node = Node("rfdetr_realtime_seg_depth")
        sub_color = message_filters.Subscriber(self.node, Image, color_topic)
        sub_depth = message_filters.Subscriber(self.node, Image, depth_topic)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [sub_color, sub_depth], queue_size=10, slop=sync_slop,
        )
        self.sync.registerCallback(self._cb)

        self._spin_running = True
        self._spin_thread = threading.Thread(target=self._spin, daemon=True)
        self._spin_thread.start()

    def _spin(self) -> None:
        while self._spin_running and self._rclpy.ok():
            self._rclpy.spin_once(self.node, timeout_sec=0.1)

    def _cb(self, color_msg, depth_msg) -> None:
        bgr = self._bridge.imgmsg_to_cv2(color_msg, desired_encoding="bgr8")
        # 16UC1 = millimeter depth (RealSense ROS driver default).
        if depth_msg.encoding in ("16UC1", "mono16"):
            depth = self._bridge.imgmsg_to_cv2(depth_msg, desired_encoding="16UC1")
            scale = 0.001
        else:
            depth = self._bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
            scale = 0.001   # safe fallback; most ROS depth pipelines publish mm
        payload = (bgr, depth, scale)
        try:
            self._frame_q.put_nowait(payload)
        except Full:
            try: self._frame_q.get_nowait()
            except Empty: pass
            try: self._frame_q.put_nowait(payload)
            except Full: pass

    def get_frame(self, timeout_s: float) -> tuple[np.ndarray, np.ndarray, float] | None:
        try:
            return self._frame_q.get(timeout=timeout_s)
        except Empty:
            return None

    def stop(self) -> None:
        self._spin_running = False
        if self._spin_thread.is_alive():
            self._spin_thread.join(timeout=2)
        try:
            self.node.destroy_node()
        except Exception:
            pass
        try:
            self._rclpy.shutdown()
        except Exception:
            pass


# Wire protocol shared with ros_frames_tcp_bridge.py (network byte order).
# Header (32 B): magic, seq, H, W, timestamp, depth_scale, color_size, depth_size.
# Body: <color_size> bytes JPEG-encoded BGR + <depth_size> bytes raw uint16 depth.
_TCP_FRAMES_MAGIC = 0xD3D7F00D
_TCP_FRAMES_HEADER_FMT = "!IIHHdfII"
_TCP_FRAMES_HEADER_SIZE = struct.calcsize(_TCP_FRAMES_HEADER_FMT)


class TcpFramesSource(FrameSource):
    """Receive synced color+depth frames from ros_frames_tcp_bridge.py over TCP.

    The bridge process runs in /opt/ros/jazzy's Python 3.12 and owns the rclpy
    subscription. This consumer stays in any Python (e.g., the rfdetr conda env
    on 3.11), avoiding the rclpy ABI mismatch entirely.

    A background thread connects (with retry/backoff) and continuously reads
    frames into a maxsize=1 latest-pair buffer; the main inference thread pulls
    frames via get_frame(), which always sees the freshest pair.
    """

    def __init__(self,
                 host: str = "127.0.0.1",
                 port: int = 11000,
                 connect_timeout_s: float = 30.0):
        self.host = host
        self.port = port
        self.connect_timeout_s = connect_timeout_s

        self._frame_q: Queue = Queue(maxsize=1)
        self._sock: socket.socket | None = None
        self._running = True
        self._connected_event = threading.Event()
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()
        # Block briefly so callers see a connection failure early instead of
        # silently waiting forever on the first get_frame().
        if not self._connected_event.wait(timeout=connect_timeout_s):
            raise RuntimeError(
                f"TcpFramesSource: no bridge accepted within {connect_timeout_s:.1f}s "
                f"on {host}:{port}. Is ros_frames_tcp_bridge.py running?"
            )

    def _open_socket(self) -> socket.socket | None:
        backoff = 0.5
        deadline = time.monotonic() + self.connect_timeout_s
        while self._running and time.monotonic() < deadline:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.connect((self.host, self.port))
                return s
            except OSError as exc:
                last_exc = exc
                time.sleep(backoff)
                backoff = min(backoff * 1.5, 2.0)
        return None

    @staticmethod
    def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
        """Read exactly n bytes; return None on disconnect."""
        chunks: list[bytes] = []
        remaining = n
        while remaining > 0:
            try:
                chunk = sock.recv(remaining)
            except OSError:
                return None
            if not chunk:
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _reader_loop(self) -> None:
        while self._running:
            sock = self._open_socket()
            if sock is None:
                # Connection failed within deadline; surface as not-connected so
                # the constructor raises if user is still waiting.
                return
            self._sock = sock
            self._connected_event.set()
            try:
                while self._running:
                    hdr = self._recv_exact(sock, _TCP_FRAMES_HEADER_SIZE)
                    if hdr is None:
                        break
                    magic, seq, H, W, ts, depth_scale, color_size, depth_size = struct.unpack(
                        _TCP_FRAMES_HEADER_FMT, hdr
                    )
                    if magic != _TCP_FRAMES_MAGIC:
                        # Out-of-sync stream: bail and reconnect to resync.
                        break
                    if depth_size != H * W * 2:
                        # Protocol mismatch (depth must be raw uint16).
                        break
                    color_buf = self._recv_exact(sock, color_size)
                    if color_buf is None:
                        break
                    depth_buf = self._recv_exact(sock, depth_size)
                    if depth_buf is None:
                        break
                    color_arr = np.frombuffer(color_buf, dtype=np.uint8)
                    bgr = cv2.imdecode(color_arr, cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    depth = np.frombuffer(depth_buf, dtype=np.uint16).reshape(int(H), int(W))
                    payload = (bgr, depth, float(depth_scale))
                    try:
                        self._frame_q.put_nowait(payload)
                    except Full:
                        try: self._frame_q.get_nowait()
                        except Empty: pass
                        try: self._frame_q.put_nowait(payload)
                        except Full: pass
            finally:
                try:
                    sock.close()
                except OSError:
                    pass
                self._sock = None
                # If we exited the inner loop due to a transient error, try to
                # reconnect on the same deadline.
                if self._running:
                    self._connected_event.clear()

    def get_frame(self, timeout_s: float) -> tuple[np.ndarray, np.ndarray, float] | None:
        try:
            return self._frame_q.get(timeout=timeout_s)
        except Empty:
            return None

    def stop(self) -> None:
        self._running = False
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
        if self._reader_thread.is_alive():
            self._reader_thread.join(timeout=2)


class DepthObsSender:
    """UDP sender for the holosoma DEPTH_OBS protocol.

    Header (24 B, little-endian, format `<IIHHBBHd`):
        uint32  magic = 0xD3D7D006
        uint32  seq           # rolls every 2^32
        uint16  height = 108
        uint16  width  = 144
        uint8   dtype_code    # 0=float32 [0,1], 1=uint16 [0,65535]
        uint8   reserved = 0
        uint16  reserved = 0
        float64 timestamp_send_monotonic
    Payload: row-major depth (62208 B float32, or 31104 B uint16).
    Total fits in a single UDP datagram (< 65507 B).
    """
    HEADER_FMT = "<IIHHBBHd"

    def __init__(self, host: str = UDP_DEFAULT_HOST,
                 port: int = UDP_DEFAULT_PORT,
                 dtype: str = "float32",
                 mirror_destinations: "list[tuple[str, int]] | None" = None):
        """
        host/port:
            Primary destination — typically the policy receiver on
            interface_wrapper.py (default 127.0.0.1:10006).

        mirror_destinations:
            Optional list of additional ``(host, port)`` tuples to which
            every packet is also sent. Use these for **out-of-band logger
            channels** — e.g. ``[('127.0.0.1', 10007)]`` so a standalone
            logger can listen on 10007 without competing with the policy
            for packets on 10006. Each mirror is best-effort UDP (drops
            silently on send-buffer full).
        """
        assert dtype in ("float32", "uint16")
        self.addr = (host, port)
        self.mirror_addrs: list[tuple[str, int]] = list(mirror_destinations or [])
        self.dtype = dtype
        self.dtype_code = 0 if dtype == "float32" else 1
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
        self.sock.setblocking(False)   # drop on full send buf, never block render loop
        self.seq = 0
        self.sent = 0
        self.dropped = 0
        self.mirror_sent = 0
        self.mirror_dropped = 0
        self._stamps: deque[float] = deque(maxlen=120)   # ~4s @30Hz windowed Hz
        self._lock = threading.Lock()

    def hz(self) -> float:
        with self._lock:
            if len(self._stamps) < 2:
                return 0.0
            span = self._stamps[-1] - self._stamps[0]
            return (len(self._stamps) - 1) / span if span > 0 else 0.0

    def send(self, tensor: np.ndarray) -> None:
        """tensor: (DEPTH_OUT_H, DEPTH_OUT_W) float32 in [0, 1] (row-major)."""
        assert tensor.shape == (DEPTH_OUT_H, DEPTH_OUT_W), (
            f"expected ({DEPTH_OUT_H}, {DEPTH_OUT_W}), got {tensor.shape}"
        )
        if self.dtype == "float32":
            payload = tensor.astype(np.float32, copy=False).tobytes()
        else:
            payload = (np.clip(tensor, 0.0, 1.0) * 65535.0
                       ).astype(np.uint16).tobytes()
        header = struct.pack(
            self.HEADER_FMT,
            UDP_MAGIC,
            self.seq & 0xFFFFFFFF,
            DEPTH_OUT_H, DEPTH_OUT_W,
            self.dtype_code, 0, 0,
            time.monotonic(),
        )
        packet = header + payload
        try:
            self.sock.sendto(packet, self.addr)
            self.sent += 1
            with self._lock:
                self._stamps.append(time.monotonic())
        except (BlockingIOError, OSError):
            self.dropped += 1   # send buffer full — UDP is best-effort
        # Mirror destinations: send the SAME packet to each. Drops on any
        # mirror don't affect the primary stream.
        for addr in self.mirror_addrs:
            try:
                self.sock.sendto(packet, addr)
                self.mirror_sent += 1
            except (BlockingIOError, OSError):
                self.mirror_dropped += 1
        self.seq += 1

    def close(self) -> None:
        self.sock.close()


class InferenceWorker(threading.Thread):
    """Background thread: pulls frames from a FrameSource, runs predict(), builds
    the depth tensor, sends it over UDP (if enabled), then pushes the full payload
    (frame_bgr, depth_arr, detections, depth_tensor) to result_queue.

    UDP send happens HERE (not in the main loop) so its rate tracks the
    camera/inference rate instead of the display rate."""

    def __init__(self, source: FrameSource, model, threshold, target_id,
                 result_queue, max_depth_m: float,
                 sender: "DepthObsSender | None" = None,
                 profile: bool = False,
                 track_inference_time: bool = False,
                 clean_edges: bool = True):
        super().__init__(daemon=True)
        self.source = source
        self.model = model
        self.threshold = threshold
        self.target_id = target_id
        self.result_queue = result_queue
        self.max_depth_m = max_depth_m
        self.sender = sender
        self.profile = profile
        self.track_inference_time = track_inference_time
        self.clean_edges = clean_edges
        self.running = True
        self._predict_times: list[float] = []
        self._lock = threading.Lock()

    def stop(self):
        self.running = False

    def pop_predict_times(self):
        with self._lock:
            v, self._predict_times = self._predict_times, []
        return v

    def run(self):
        import torch
        cuda_sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

        while self.running:
            frame = self.source.get_frame(timeout_s=1.0)
            if frame is None:
                continue
            frame_bgr, depth_arr, depth_scale = frame

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            cuda_sync()
            t0 = time.perf_counter()
            detections = self.model.predict(frame_rgb, threshold=self.threshold)
            cuda_sync()
            t1 = time.perf_counter()

            if self.target_id is not None:
                detections = detections[detections.class_id == self.target_id]
                if len(detections) > 0:
                    best_i = int(np.argmax(detections.confidence))
                    detections = detections[best_i:best_i + 1]

            depth_tensor = make_depth_tensor(
                depth_arr, detections, depth_scale,
                max_depth_m=self.max_depth_m,
                clean_edges=self.clean_edges,
            )
            if self.sender is not None:
                self.sender.send(depth_tensor)

            payload = (frame_bgr, depth_arr, detections, depth_tensor)
            try:
                self.result_queue.put_nowait(payload)
            except Full:
                try: self.result_queue.get_nowait()
                except Empty: pass
                try: self.result_queue.put_nowait(payload)
                except Full: pass

            if self.profile or self.track_inference_time:
                with self._lock:
                    self._predict_times.append((t1 - t0) * 1000)


def make_writer(path: Path, fps: int, width: int, height: int) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not w.isOpened():
        raise RuntimeError(f"VideoWriter failed: {path}")
    return w


def transcode_h264(src: Path) -> Path:
    """Re-encode src to H.264 MP4 using ffmpeg; returns output path."""
    import subprocess
    dst = src.with_stem(src.stem + "_h264")
    cmd = ["ffmpeg", "-y", "-i", str(src),
           "-c:v", "libx264", "-preset", "fast", "-crf", "18",
           str(dst)]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        print(f"  ffmpeg transcode failed:\n{result.stderr.decode()[-500:]}")
        return src
    src.unlink()   # remove the raw mp4v file
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODEL_REGISTRY.keys(), default="seg-medium")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--target", type=str, default=None,
                    help="Class name to focus on (e.g. bottle, red_apple).")
    ap.add_argument("--width",  type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps",    type=int, default=30)
    ap.add_argument("--profile", action="store_true",
                    help="Print per-stage latency every 30 frames")
    ap.add_argument("--inference_time", action="store_true",
                    help="Print inference (predict) time every 5 seconds")
    ap.add_argument("--no-show", action="store_true",
                    help="Disable visualization window")
    ap.add_argument("--no-clean-depth", action="store_true",
                    help="Disable D435 stereo-edge outlier filter (clean_real_depth_edges).")
    ap.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    ap.add_argument("--minimal", action="store_true",
                    help="Diagnostic: skip filter/draw/labels, predict only")
    ap.add_argument("--checkpoint", type=str, default=None,
                    help="Path to a fine-tuned checkpoint (.pth).")
    ap.add_argument("--num-classes", type=int, default=None,
                    help="Number of classes. Auto-detected from checkpoint if omitted.")
    ap.add_argument("--record", action="store_true",
                    help="Start recording immediately (side-by-side color+depth).")
    ap.add_argument("--record-out", type=str, default=None,
                    help="Output filename stem (default: timestamp).")
    ap.add_argument("--depth-max", type=float, default=DEPTH_MAX_M,
                    help=f"Max depth in meters; clip→divide for [0,1] norm "
                         f"(default {DEPTH_MAX_M}, must match training spec).")
    ap.add_argument("--udp-send", action="store_true",
                    help="Stream depth tensor over UDP to the policy/receiver node.")
    ap.add_argument("--udp-host", type=str, default=UDP_DEFAULT_HOST,
                    help=f"UDP destination host (default {UDP_DEFAULT_HOST}).")
    ap.add_argument("--udp-port", type=int, default=UDP_DEFAULT_PORT,
                    help=f"UDP destination port (default {UDP_DEFAULT_PORT}; "
                         f"env HOLOSOMA_DEPTH_OBS_PORT overrides).")
    ap.add_argument("--udp-dtype", choices=["float32", "uint16"], default="float32",
                    help="Wire dtype: float32 (62 KB/pkt) or uint16 quantized (31 KB/pkt).")
    ap.add_argument(
        "--udp-mirror",
        action="append",
        default=[],
        metavar="HOST:PORT",
        help="Additional 'host:port' destination(s) that receive a copy of "
             "every UDP packet. Repeatable. Use this to feed an out-of-band "
             "logger/inspector without competing with the policy for "
             "packets on --udp-port. Example: --udp-mirror 127.0.0.1:10007 "
             "(then run `python log_udp_depth_obs.py --port 10007`).",
    )
    ap.add_argument("--source", choices=["realsense", "ros", "tcp_frames"],
                    default="realsense",
                    help="Frame source: 'realsense' (USB, default), 'ros' "
                         "(subscribe to image topics directly via rclpy), or "
                         "'tcp_frames' (connect to ros_frames_tcp_bridge.py — "
                         "use this when rclpy is not available in the current "
                         "Python env).")
    ap.add_argument("--ros-color-topic", type=str,
                    default="/camera/camera/color/image_raw",
                    help="ROS 2 color image topic (--source ros only).")
    ap.add_argument("--ros-depth-topic", type=str,
                    default="/camera/camera/aligned_depth_to_color/image_raw",
                    help="ROS 2 aligned-to-color depth image topic (--source ros only).")
    ap.add_argument("--ros-sync-slop", type=float, default=0.05,
                    help="ApproximateTimeSynchronizer slop in seconds (default 0.05).")
    ap.add_argument("--tcp-host", type=str, default="127.0.0.1",
                    help="TCP host for ros_frames_tcp_bridge.py (--source tcp_frames only).")
    ap.add_argument("--tcp-port", type=int, default=11000,
                    help="TCP port for ros_frames_tcp_bridge.py (--source tcp_frames only).")
    ap.add_argument("--tcp-connect-timeout", type=float, default=30.0,
                    help="Seconds to wait for the bridge to accept the connection.")
    args = ap.parse_args()

    use_model_classes = args.checkpoint is not None

    num_classes = args.num_classes
    if args.checkpoint and num_classes is None:
        num_classes = detect_num_classes(args.checkpoint)
        if num_classes is not None:
            print(f"  auto-detected num_classes={num_classes} from checkpoint")

    print(f"loading {args.model} (dtype={args.dtype})"
          f"{' from ' + args.checkpoint if args.checkpoint else ''} ...")
    model = load_model(args.model, dtype=args.dtype,
                       checkpoint=args.checkpoint, num_classes=num_classes)
    if use_model_classes:
        print(f"  checkpoint classes: {list(model.class_names)}")

    target_id = target_id_for(model, args.target, use_model_classes) if args.target else None
    name_for = make_name_lookup(model, use_model_classes)

    if args.source == "realsense":
        source: FrameSource = RealSenseSource(args.width, args.height, args.fps)
        print(f"streaming color+depth {args.width}x{args.height}@{args.fps}  "
              f"depth_scale={source.depth_scale:.6f}")
    elif args.source == "ros":
        source = RosSource(
            color_topic=args.ros_color_topic,
            depth_topic=args.ros_depth_topic,
            sync_slop=args.ros_sync_slop,
        )
        print(f"subscribing to ROS 2 topics:\n"
              f"  color: {args.ros_color_topic}\n"
              f"  depth: {args.ros_depth_topic}\n"
              f"  sync slop: {args.ros_sync_slop:.3f}s  (assuming 16UC1=mm depth_scale=0.001)")
    elif args.source == "tcp_frames":
        print(f"connecting to ros_frames_tcp_bridge at "
              f"{args.tcp_host}:{args.tcp_port} ...")
        source = TcpFramesSource(
            host=args.tcp_host,
            port=args.tcp_port,
            connect_timeout_s=args.tcp_connect_timeout,
        )
        print(f"  connected. (depth_scale published per-frame by bridge)")
    else:
        raise ValueError(f"unknown --source {args.source!r}")

    label_ann = sv.LabelAnnotator(
        color=PALETTE, text_color=sv.Color.BLACK,
        text_position=sv.Position.CENTER_OF_MASS,
    )

    win = "RF-DETR-Seg | color (left)  depth (right)"
    if not args.no_show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, args.width * 2, args.height)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = args.record_out or time.strftime("seg_depth_%Y%m%d_%H%M%S")
    video_path = OUT_DIR / f"{stem}.mp4"

    writer: cv2.VideoWriter | None = None
    recording = False
    frame_count = 0

    if args.record:
        writer = make_writer(video_path, args.fps, args.width * 2, args.height)
        recording = True
        print(f"recording -> {video_path}  (press 'r' to toggle)")

    sender: DepthObsSender | None = None
    if args.udp_send:
        # Parse --udp-mirror entries into (host, port) tuples.
        mirror_addrs: list[tuple[str, int]] = []
        for spec in args.udp_mirror or []:
            if ":" not in spec:
                raise ValueError(f"--udp-mirror expects HOST:PORT, got {spec!r}")
            mhost, mport_str = spec.rsplit(":", 1)
            try:
                mport = int(mport_str)
            except ValueError:
                raise ValueError(f"--udp-mirror port must be int, got {mport_str!r}")
            mirror_addrs.append((mhost, mport))

        sender = DepthObsSender(host=args.udp_host, port=args.udp_port,
                                dtype=args.udp_dtype,
                                mirror_destinations=mirror_addrs or None)
        primary_str = f"{args.udp_host}:{args.udp_port}"
        if mirror_addrs:
            mirror_str = ", ".join(f"{h}:{p}" for h, p in mirror_addrs)
            print(f"UDP sender → {primary_str}  +mirrors[{mirror_str}]  "
                  f"({args.udp_dtype}, {DEPTH_OUT_H}x{DEPTH_OUT_W}, "
                  f"magic=0x{UDP_MAGIC:08X})")
        else:
            print(f"UDP sender → {primary_str}  "
                  f"({args.udp_dtype}, {DEPTH_OUT_H}x{DEPTH_OUT_W}, "
                  f"magic=0x{UDP_MAGIC:08X})")

    result_q: Queue = Queue(maxsize=1)
    worker = InferenceWorker(
        source=source, model=model, threshold=args.threshold, target_id=target_id,
        result_queue=result_q, max_depth_m=args.depth_max,
        sender=sender, profile=args.profile,
        track_inference_time=args.inference_time,
        clean_edges=not args.no_clean_depth,
    )
    worker.start()
    print("inference worker started; press 'r' to toggle recording, q/ESC to quit")

    t_prev, fps_disp = time.time(), 0.0
    draw_times: list[float] = []
    show_times: list[float] = []
    frame_idx = 0
    last_result = None
    inf_time_last_print = time.time()

    try:
        while True:
            try:
                last_result = result_q.get(timeout=0.5)
            except Empty:
                if last_result is None:
                    continue
            frame_bgr, depth_arr, detections, depth_tensor = last_result

            t_d0 = time.perf_counter()
            if args.minimal:
                color_out = frame_bgr.copy()
                depth_out = cv2.applyColorMap(
                    cv2.normalize(depth_arr, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U),
                    cv2.COLORMAP_TURBO)
            else:
                color_out = frame_bgr.copy()
                if len(detections) > 0:
                    color_out = draw_contours(color_out, detections, PALETTE)
                    labels = [f"{name_for(cid)} {conf:.2f}"
                              for cid, conf in zip(detections.class_id, detections.confidence)]
                    color_out = label_ann.annotate(color_out, detections, labels)
                depth_out = vis_depth_tensor(depth_tensor, (args.width, args.height))
            t_d1 = time.perf_counter()

            now = time.time()
            fps_disp = 0.9 * fps_disp + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now

            cv2.putText(color_out, f"{fps_disp:5.1f} FPS",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if args.target:
                cv2.putText(color_out, f"target: {args.target}",
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(depth_out,
                        f"DEPTH  {DEPTH_OUT_H}x{DEPTH_OUT_W} f32 [0,1] /{args.depth_max:.0f}m",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if depth_tensor is not None:
                nz = int(np.count_nonzero(depth_tensor))
                if nz > 0:
                    valid = depth_tensor[depth_tensor > 0] * args.depth_max
                    stats = f"valid={nz}/{depth_tensor.size}  {valid.min():.2f}-{valid.max():.2f}m"
                else:
                    stats = "valid=0/15552  (no detections)"
                cv2.putText(depth_out, stats,
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            if recording:
                cv2.putText(color_out, "REC",
                            (args.width - 55, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)
                cv2.circle(color_out, (args.width - 65, 20), 7, (0, 0, 255), -1)
            if sender is not None:
                cv2.putText(color_out,
                            f"UDP {sender.hz():4.1f}Hz  n={sender.sent}",
                            (args.width - 220, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 255, 255), 2)

            combined = np.hstack([color_out, depth_out])

            t_s0 = time.perf_counter()
            if not args.no_show:
                cv2.imshow(win, combined)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 0
            t_s1 = time.perf_counter()

            if recording and writer is not None:
                writer.write(combined)
                frame_count += 1

            if args.profile:
                draw_times.append((t_d1 - t_d0) * 1000)
                show_times.append((t_s1 - t_s0) * 1000)
                frame_idx += 1
                if frame_idx % 30 == 0:
                    pt = worker.pop_predict_times()
                    if pt and draw_times and show_times:
                        wfps = 1000 / np.median(pt)
                        print(
                            f"[profile] worker_predict={np.median(pt):5.1f}ms | "
                            f"draw={np.median(draw_times):5.1f}ms | "
                            f"show={np.median(show_times):5.1f}ms | "
                            f"display_fps={fps_disp:5.1f} | worker_fps≈{wfps:5.1f}"
                        )
                    draw_times.clear(); show_times.clear()

            if args.inference_time and not args.profile:
                if time.time() - inf_time_last_print >= 5.0:
                    pt = worker.pop_predict_times()
                    if pt:
                        arr = np.asarray(pt)
                        print(
                            f"[inference_time] n={len(arr)}  "
                            f"mean={arr.mean():5.1f}ms  "
                            f"median={np.median(arr):5.1f}ms  "
                            f"min={arr.min():5.1f}ms  "
                            f"max={arr.max():5.1f}ms  "
                            f"fps≈{1000 / np.median(arr):5.1f}"
                        )
                    else:
                        print("[inference_time] no frames in last 5s")
                    inf_time_last_print = time.time()

            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                recording = not recording
                if recording:
                    if writer is None:
                        writer = make_writer(video_path, args.fps, args.width * 2, args.height)
                    print(f"  recording ON  -> {video_path}")
                else:
                    print(f"  recording OFF  ({frame_count} frames written)")

    finally:
        worker.stop()
        worker.join(timeout=2)
        source.stop()
        if sender is not None:
            print(f"UDP sent={sender.sent}  dropped={sender.dropped}  "
                  f"hz={sender.hz():.1f}  to {args.udp_host}:{args.udp_port}")
            sender.close()
        if writer is not None:
            writer.release()
            if frame_count > 0:
                print(f"transcoding to H.264 ...")
                final_path = transcode_h264(video_path)
                size_mb = final_path.stat().st_size / 1024 / 1024 if final_path.exists() else 0
                print(f"saved -> {final_path}  ({frame_count} frames, {size_mb:.1f} MB)")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
