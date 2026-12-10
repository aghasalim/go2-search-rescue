#!/usr/bin/env python3
"""YOLO person (pose) detector for the Go2 front camera, viewable live in Foxglove.

Subscribes to the camera (sensor_msgs/Image or sensor_msgs/CompressedImage), runs an Ultralytics
YOLO pose model on the newest frame only (old frames are dropped, so latency never builds up), and publishes:

  /perception/annotated/compressed  sensor_msgs/CompressedImage  JPEG with boxes, skeletons, labels, fps
                                                                    -> Foxglove "Image" panel (light over Wi-Fi)
  /perception/annotated             sensor_msgs/Image            same, raw (off by default, heavy over Wi-Fi)
  /perception/detections            vision_msgs/Detection2DArray boxes + class + score (if vision_msgs is installed)
  /perception/annotations           foxglove_msgs/ImageAnnotations overlay for the ORIGINAL camera image
                                                                    (if foxglove_msgs is installed)
  /perception/persons_json          std_msgs/String              everything as JSON (boxes, class, score, 17 keypoints,
                                                                    fps, latency); always published

Models: any Ultralytics model file. Pawel's fine-tuned 3-class pose model (person_lying / person_sitting /
person_standing) or the stock COCO yolo11n-pose.pt (one class "person"; then a simple posture guess from the
box shape and keypoints is added, marked with "?").

Run (inside a sourced ROS 2 environment, no colcon build needed):
  python3 yolo_person_node.py --ros-args -p model:=/data/models/best.pt -p image_topic:=/camera/image_raw

Parameters (all optional):
  image_topic        /camera/image_raw     use a topic ending in "compressed" for sensor_msgs/CompressedImage,
                                           or in "h264" for foxglove_msgs/CompressedVideo (needs PyAV)
  image_type         auto                  auto | raw | compressed | h264
  model              best.pt               path to .pt / .onnx / .engine
  device             auto                  auto | cpu | cuda:0 (auto = cuda:0 when torch sees a GPU)
  imgsz              640                   inference size; 640 is a good speed/accuracy trade, 1280 = training size
  conf               0.35                  minimum confidence
  max_fps            5.0                   cap on inferences per second (0 = as fast as possible)
  half               auto                  FP16 on GPU
  out_prefix         /perception
  publish_raw        false                 also publish the uncompressed annotated image
  out_width          960                   width of the annotated output (0 = camera size)
  jpeg_quality       75
  posture_guess      true                  for 1-class person models: lying/sitting/standing (with "?")
  posture_model      ""                    crop classifier for that posture (Salim's posture_sitft.pt); "" = from the
                                           keypoints (posture_clf.npz)
  threads            2                     CPU threads for inference (0 = all cores; keep cores free for the driver)
"""
import json
import os
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import Header, String

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yolo_posture import MIN_PROB, classify_posture  # noqa: E402

try:
    from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
    HAVE_VISION = True
except ImportError:
    HAVE_VISION = False
try:
    from foxglove_msgs.msg import ImageAnnotations, PointsAnnotation, TextAnnotation, Point2, Color
    HAVE_FOXGLOVE = True
except ImportError:
    HAVE_FOXGLOVE = False
try:
    import av  # PyAV: only for H.264 input (image_type h264)
except ImportError:
    av = None

# COCO 17-keypoint skeleton (index pairs)
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
            (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
# BGR colours per posture
COLOURS = {"lying": (40, 40, 230), "sitting": (0, 165, 255), "standing": (60, 200, 60), "person": (230, 160, 30)}


def posture_of(name: str) -> str:
    n = name.lower()
    for p in ("lying", "sitting", "standing"):
        if p in n:
            return p
    return "person"


def decode_raw(msg: Image) -> np.ndarray:
    """sensor_msgs/Image -> BGR uint8 (no cv_bridge, so no numpy/cv_bridge version clashes)."""
    enc = msg.encoding.lower()
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    h, w, step = msg.height, msg.width, msg.step
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(h, step)[:, : w * 3].reshape(h, w, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == "rgb8" else img
    if enc in ("rgba8", "bgra8"):
        img = buf.reshape(h, step)[:, : w * 4].reshape(h, w, 4)
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if enc == "rgba8" else cv2.COLOR_BGRA2BGR)
    if enc in ("mono8", "8uc1"):
        return cv2.cvtColor(buf.reshape(h, step)[:, :w], cv2.COLOR_GRAY2BGR)
    if enc in ("yuv422", "uyvy"):
        return cv2.cvtColor(buf.reshape(h, step)[:, : w * 2].reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
    if enc in ("yuv422_yuy2", "yuyv"):
        return cv2.cvtColor(buf.reshape(h, step)[:, : w * 2].reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
    raise ValueError(f"unsupported image encoding '{msg.encoding}'")


class YoloPersonNode(Node):
    def __init__(self):
        super().__init__("yolo_person_detector")
        any_type = ParameterDescriptor(dynamic_typing=True)  # so "-p max_fps:=5" (int) and "5.0" both work
        def p(name, default):
            return self.declare_parameter(name, default, any_type)
        self.image_topic = p("image_topic", "/camera/image_raw").value
        image_type = p("image_type", "auto").value
        model_path = str(p("model", "best.pt").value)
        device = str(p("device", "auto").value)
        self.imgsz = int(p("imgsz", 640).value)
        self.conf = float(p("conf", 0.35).value)
        self.max_fps = float(p("max_fps", 5.0).value)
        half = str(p("half", "auto").value)
        prefix = p("out_prefix", "/perception").value.rstrip("/")
        self.publish_raw = str(p("publish_raw", False).value).lower() in ("true", "1")
        self.out_width = int(p("out_width", 960).value)
        self.jpeg_quality = int(p("jpeg_quality", 75).value)
        self.posture_guess = str(p("posture_guess", True).value).lower() in ("true", "1")
        posture_path = str(p("posture_model", "").value)
        threads = int(p("threads", 2).value)

        # ---- model
        import torch
        from ultralytics import YOLO
        if threads > 0:  # leave CPU cores for the Go2 driver (it decodes the video on the CPU)
            torch.set_num_threads(threads)
            cv2.setNumThreads(1)
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.half = (str(half).lower() in ("true", "1", "auto")) and device != "cpu"
        if str(half).lower() == "auto" and model_path.endswith((".onnx", ".engine")):
            self.half = False  # precision is baked into exported models
        if not os.path.exists(model_path) and os.sep in model_path:
            raise FileNotFoundError(f"model file not found: {model_path}")
        self.get_logger().info(f"loading {model_path} on {device} (half={self.half}, imgsz={self.imgsz})")
        self.model = YOLO(model_path, task="pose") if not model_path.endswith(".pt") else YOLO(model_path)
        self.names = self.model.names if isinstance(self.model.names, dict) else dict(enumerate(self.model.names))
        self.single_class = len(self.names) == 1
        self.get_logger().info(f"classes: {self.names}")
        # ultralytics 8.4 prints a deprecation warning on every call that passes half, so pass it only for FP16
        self._half_kw = {"half": True} if self.half else {}
        t = time.time()  # warm-up so the first real frame is not slow
        self.model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=self.imgsz, device=self.device,
                           verbose=False, **self._half_kw)
        self.get_logger().info(f"warm-up {1000 * (time.time() - t):.0f} ms")
        # posture from the person's image crop (sees sitting behind a desk) instead of from the keypoints
        self.posture_model = YOLO(posture_path) if posture_path and self.single_class and self.posture_guess else None
        if self.posture_model is not None:
            self.crop_postures(np.zeros((480, 640, 3), np.uint8), np.array([[100.0, 100.0, 300.0, 400.0]]))
            self.get_logger().info(f"posture: crop classifier {posture_path}, classes {self.posture_model.names}")

        # ---- ROS I/O. Best-effort, depth 1: works with both reliable and best-effort publishers, never queues.
        sensor_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1,
                                durability=DurabilityPolicy.VOLATILE)
        topic = self.image_topic.rstrip("/")
        video = image_type == "h264" or (image_type == "auto" and topic.endswith("h264"))
        compressed = not video and (image_type == "compressed" or (image_type == "auto" and topic.endswith("compressed")))
        if video:  # e.g. the lab driver's camera/video/h264: ~170 KB/s instead of ~2.7 MB per raw frame over Wi-Fi
            if av is None:
                raise RuntimeError("H.264 input needs PyAV: apt install python3-av (or pip install av)")
            from foxglove_msgs.msg import CompressedVideo
            av.logging.set_level(av.logging.FATAL)  # hide FFmpeg's "no frame!" spam until the first keyframe arrives
            self._decoder = av.CodecContext.create("h264", "r")
            video_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10,
                                   durability=DurabilityPolicy.VOLATILE)  # deeper queue: every packet must reach the decoder
            self.create_subscription(CompressedVideo, self.image_topic, self.on_video, video_qos)
        else:
            self.create_subscription(CompressedImage if compressed else Image, self.image_topic, self.on_image, sensor_qos)
        self.compressed_in = compressed
        out_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=2)
        self.pub_jpeg = self.create_publisher(CompressedImage, f"{prefix}/annotated/compressed", out_qos)
        self.pub_raw = self.create_publisher(Image, f"{prefix}/annotated", out_qos) if self.publish_raw else None
        self.pub_json = self.create_publisher(String, f"{prefix}/persons_json", out_qos)
        self.pub_det = self.create_publisher(Detection2DArray, f"{prefix}/detections", out_qos) if HAVE_VISION else None
        self.pub_ann = self.create_publisher(ImageAnnotations, f"{prefix}/annotations", out_qos) if HAVE_FOXGLOVE else None
        if not HAVE_VISION:
            self.get_logger().warn("vision_msgs not installed: no /detections topic (apt install ros-humble-vision-msgs)")
        if not HAVE_FOXGLOVE:
            self.get_logger().warn("foxglove_msgs not installed: no /annotations overlay (apt install ros-humble-foxglove-msgs)")

        # ---- latest-frame slot + worker thread
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._latest = None
        self._frames_in = 0
        self._last_frame_wall = None
        self._fps_hist = []
        self._running = True
        self._stats = {"infer_ms": 0.0, "total_ms": 0.0, "fps": 0.0, "n": 0}
        self._worker = threading.Thread(target=self.loop, daemon=True)
        self._worker.start()
        self.create_timer(5.0, self.report)
        self.get_logger().info(f"listening on {self.image_topic} ({'h264' if video else 'compressed' if compressed else 'raw'}), "
                               f"publishing {prefix}/annotated/compressed, max_fps={self.max_fps}")

    def on_image(self, msg):
        with self._lock:
            self._latest = (msg, time.time())
            self._frames_in += 1
        self._event.set()

    def on_video(self, msg):
        # Decode every packet in order (P-frames build on earlier ones); only the newest picture goes to YOLO.
        try:
            frames = self._decoder.decode(av.Packet(bytes(msg.data)))
        except av.error.FFmpegError:  # joined mid-stream or lost a packet: recovers at the next keyframe
            return
        for f in frames:
            self.on_image(SimpleNamespace(header=Header(stamp=msg.timestamp, frame_id=msg.frame_id),
                                          frame=f.to_ndarray(format="bgr24")))

    def report(self):
        with self._lock:
            n_in, self._frames_in = self._frames_in, 0
        s = self._stats
        if n_in == 0 and s["n"] == 0:
            self.get_logger().warn(f"no images on {self.image_topic} yet: check `ros2 topic list` / `ros2 topic hz {self.image_topic}`")
        else:
            self.get_logger().info(f"camera {n_in / 5.0:.1f} fps in | detector {s['n'] / 5.0:.1f} fps | "
                                   f"infer {s['infer_ms']:.0f} ms | frame->publish {s['total_ms']:.0f} ms")
        s["n"] = 0

    def loop(self):
        period = 1.0 / self.max_fps if self.max_fps > 0 else 0.0
        last = 0.0
        while self._running and rclpy.ok():
            if not self._event.wait(0.5):
                continue
            wait = period - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            with self._lock:
                item, self._latest = self._latest, None
                self._event.clear()
            if item is None:
                continue
            last = time.time()
            try:
                self.process(*item)
            except Exception as e:  # keep running on a bad frame
                if rclpy.ok():  # a publish that fails because Ctrl+C already shut ROS down is not an error
                    self.get_logger().error(f"frame failed: {e}")

    def process(self, msg, t_rx):
        if isinstance(msg, SimpleNamespace):  # already decoded by on_video
            frame = msg.frame
        elif self.compressed_in:
            frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"could not decode compressed image (format '{msg.format}')")
        else:
            frame = decode_raw(msg)
        t0 = time.time()
        res = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                 verbose=False, **self._half_kw)[0]
        infer_ms = 1000 * (time.time() - t0)

        persons = []
        if res.boxes is not None and len(res.boxes):
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            kp = None
            if res.keypoints is not None and res.keypoints.data is not None and len(res.keypoints.data):
                kp = res.keypoints.data.cpu().numpy()  # (n, 17, 3) x, y, visibility
            crop = self.crop_postures(frame, boxes) if self.posture_model is not None else None
            for i in range(len(boxes)):
                name = str(self.names.get(int(clss[i]), clss[i]))
                k = kp[i] if kp is not None and kp.shape[-1] == 3 else None
                posture, guessed = posture_of(name), False
                if self.single_class and self.posture_guess and posture == "person":
                    posture = crop[i] if crop is not None else classify_posture(boxes[i], k, frame.shape)
                    guessed = True
                persons.append({
                    "class": name, "posture": posture, "posture_guessed": guessed,
                    "score": round(float(confs[i]), 3),
                    "box": [round(float(v), 1) for v in boxes[i]],
                    "keypoints": None if k is None else [[round(float(a), 1), round(float(b), 1), round(float(c), 2)] for a, b, c in k],
                })

        now = time.time()
        if self._last_frame_wall is not None:
            self._fps_hist = (self._fps_hist + [1.0 / max(now - self._last_frame_wall, 1e-3)])[-10:]
        self._last_frame_wall = now
        fps = float(np.mean(self._fps_hist)) if self._fps_hist else 0.0

        header = msg.header
        h, w = frame.shape[:2]
        vis = self.draw(frame, persons, fps, infer_ms)
        if self.out_width and w > self.out_width:
            s = self.out_width / w
            vis = cv2.resize(vis, (self.out_width, int(round(h * s))), interpolation=cv2.INTER_AREA)

        out = CompressedImage()
        out.header = header
        out.format = "jpeg"
        out.data = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])[1].tobytes()
        self.pub_jpeg.publish(out)
        if self.pub_raw is not None:
            im = Image()
            im.header, im.height, im.width, im.encoding = header, vis.shape[0], vis.shape[1], "bgr8"
            im.step, im.data = vis.shape[1] * 3, vis.tobytes()
            self.pub_raw.publish(im)
        if self.pub_det is not None:
            self.pub_det.publish(self.to_detections(header, persons))
        if self.pub_ann is not None:
            self.pub_ann.publish(self.to_annotations(header, persons))
        total_ms = 1000 * (time.time() - t_rx)
        self.pub_json.publish(String(data=json.dumps({
            "stamp": {"sec": header.stamp.sec, "nanosec": header.stamp.nanosec}, "frame_id": header.frame_id,
            "width": w, "height": h, "model_classes": list(self.names.values()),
            "fps": round(fps, 2), "infer_ms": round(infer_ms, 1), "latency_ms": round(total_ms, 1),
            "persons": persons})))
        s = self._stats
        s["infer_ms"], s["total_ms"], s["fps"], s["n"] = infer_ms, total_ms, fps, s["n"] + 1

    def crop_postures(self, frame, boxes):
        """Crop classifier on each box (+10% margin, as it was trained), one batched call. Below MIN_PROB the
        answer is "person" (posture unknown), the same rule the approach driving uses for "lying"."""
        h, w = frame.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes[:, :4]:
            mx, my = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
            l, t = int(max(0, x1 - mx)), int(max(0, y1 - my))
            crops.append(frame[t:max(t + 1, int(min(h, y2 + my))), l:max(l + 1, int(min(w, x2 + mx)))])
        out = []
        for r in self.posture_model.predict(crops, imgsz=224, device=self.device, verbose=False):
            out.append(r.names[r.probs.top1] if float(r.probs.top1conf) >= MIN_PROB else "person")
        return out

    def draw(self, frame, persons, fps, infer_ms):
        vis = frame.copy()
        h, w = vis.shape[:2]
        th = max(2, int(round(w / 640)))
        fs = max(0.5, w / 1600)
        for p in persons:
            col = COLOURS.get(p["posture"], COLOURS["person"])
            x1, y1, x2, y2 = map(int, p["box"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, th)
            k = p["keypoints"]
            if k:
                for a, b in SKELETON:
                    if k[a][2] > 0.4 and k[b][2] > 0.4:
                        cv2.line(vis, (int(k[a][0]), int(k[a][1])), (int(k[b][0]), int(k[b][1])), (255, 255, 255), th)
                for x, y, v in k:
                    if v > 0.4:
                        cv2.circle(vis, (int(x), int(y)), th + 1, col, -1)
            label = f"{p['posture']}{'?' if p['posture_guessed'] else ''} {p['score']:.2f}"
            (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
            ty = max(y1, tht + 6)
            cv2.rectangle(vis, (x1, ty - tht - 6), (x1 + tw + 6, ty), col, -1)
            cv2.putText(vis, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th, cv2.LINE_AA)
        hud = f"{len(persons)} person(s) | {fps:.1f} fps | infer {infer_ms:.0f} ms | {self.device}"
        cv2.putText(vis, hud, (10, int(30 * fs * 1.6)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 3, cv2.LINE_AA)
        cv2.putText(vis, hud, (10, int(30 * fs * 1.6)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
        return vis

    def to_detections(self, header, persons):
        arr = Detection2DArray()
        arr.header = header
        for i, p in enumerate(persons):
            d = Detection2D()
            d.header = header
            d.id = str(i)
            x1, y1, x2, y2 = p["box"]
            d.bbox.center.position.x, d.bbox.center.position.y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            d.bbox.size_x, d.bbox.size_y = float(x2 - x1), float(y2 - y1)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = p["class"] if not p["posture_guessed"] or p["posture"] == "person" else f"person_{p['posture']}?"
            hyp.hypothesis.score = float(p["score"])
            d.results.append(hyp)
            arr.detections.append(d)
        return arr

    def to_annotations(self, header, persons):
        ann = ImageAnnotations()
        def colour(p):
            b, g, r = COLOURS.get(p["posture"], COLOURS["person"])
            return Color(r=r / 255.0, g=g / 255.0, b=b / 255.0, a=1.0)
        for p in persons:
            x1, y1, x2, y2 = p["box"]
            box = PointsAnnotation()
            box.timestamp = header.stamp
            box.type = PointsAnnotation.LINE_LOOP
            box.points = [Point2(x=float(x), y=float(y)) for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
            box.outline_color = colour(p)
            box.thickness = 3.0
            ann.points.append(box)
            if p["keypoints"]:
                k = p["keypoints"]
                lines = PointsAnnotation()
                lines.timestamp = header.stamp
                lines.type = PointsAnnotation.LINE_LIST
                for a, b in SKELETON:
                    if k[a][2] > 0.4 and k[b][2] > 0.4:
                        lines.points += [Point2(x=k[a][0], y=k[a][1]), Point2(x=k[b][0], y=k[b][1])]
                lines.outline_color = Color(r=1.0, g=1.0, b=1.0, a=0.9)
                lines.thickness = 2.0
                if lines.points:
                    ann.points.append(lines)
            t = TextAnnotation()
            t.timestamp = header.stamp
            t.position = Point2(x=float(x1), y=float(max(y1 - 4, 12)))
            t.text = f"{p['posture']}{'?' if p['posture_guessed'] else ''} {p['score']:.2f}"
            t.font_size = 18.0
            t.text_color = Color(r=0.0, g=0.0, b=0.0, a=1.0)
            t.background_color = colour(p)
            ann.texts.append(t)
        return ann

    def destroy_node(self):
        self._running = False
        self._event.set()
        self._worker.join(timeout=2.0)  # let a running inference finish, else torch aborts at exit ("terminate called")
        super().destroy_node()


def main():
    rclpy.init()
    node = YoloPersonNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # Ctrl+C, or SIGTERM / docker stop
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
