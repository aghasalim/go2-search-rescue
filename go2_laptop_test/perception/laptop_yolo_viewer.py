#!/usr/bin/env python3
"""Fallback: run the detector on the LAPTOP instead of the robot. No ROS needed (works on Windows).

It connects to the robot's foxglove_bridge (the same ws://<robot-ip>:8765 you open in Foxglove), subscribes to
the camera topic, runs YOLO on the laptop (GPU if it has one) and shows the result in a window.
It only reads from the robot; nothing is sent back.

  pip install ultralytics "websockets>=12" rosbags opencv-python
  python laptop_yolo_viewer.py --url ws://<robot-computer-ip>:8765 --model best.pt
  python laptop_yolo_viewer.py --webcam 0 --model best.pt      # test the model on your own webcam, no robot

Keys in the window: q = quit, s = save a screenshot.
Prefer a compressed camera topic (default /camera/compressed); a raw 1280x720 image is ~2.7 MB per frame over Wi-Fi.
"""
import argparse, asyncio, json, os, struct, sys, threading, time

import cv2
import numpy as np

SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
            (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
COLOURS = {"lying": (40, 40, 230), "sitting": (0, 165, 255), "standing": (60, 200, 60), "person": (230, 160, 30)}

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="", help="foxglove_bridge address on the robot computer, e.g. ws://192.168.50.20:8765")
ap.add_argument("--topic", default="", help="camera topic; default: first of /camera/compressed, /camera/image_raw")
ap.add_argument("--webcam", default=None, help="use a local webcam index/video file instead of the robot")
ap.add_argument("--model", default="best.pt")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.35)
ap.add_argument("--device", default="", help="'' = auto, 'cpu', '0' for the first CUDA GPU")
ap.add_argument("--max-fps", type=float, default=15.0)
ap.add_argument("--record", default="", help="optional .mp4 path to save the annotated stream")
ap.add_argument("--no-window", action="store_true", help="no window (headless test); prints a line per frame")
ap.add_argument("--frames", type=int, default=0, help="stop after N processed frames (0 = run until q)")
args = ap.parse_args()

latest = {"frame": None, "t": 0.0, "n": 0}
lock = threading.Lock()
stop = threading.Event()


# ------------------------------------------------------------------ Foxglove WebSocket client (read-only)
def decode_message(schema, payload, typestore):
    msg = typestore.deserialize_cdr(payload, schema)
    if schema.endswith("CompressedImage"):
        return cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
    enc, h, w, step = msg.encoding.lower(), msg.height, msg.width, msg.step
    buf = np.frombuffer(bytes(msg.data), np.uint8)
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(h, step)[:, : w * 3].reshape(h, w, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == "rgb8" else img.copy()
    if enc in ("rgba8", "bgra8"):
        img = buf.reshape(h, step)[:, : w * 4].reshape(h, w, 4)
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if enc == "rgba8" else cv2.COLOR_BGRA2BGR)
    if enc == "mono8":
        return cv2.cvtColor(buf.reshape(h, step)[:, :w], cv2.COLOR_GRAY2BGR)
    raise ValueError(f"unsupported encoding {enc}")


async def foxglove_reader():
    import websockets
    from rosbags.typesys import Stores, get_typestore
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    wanted = [args.topic] if args.topic else ["/camera/compressed", "/camera/image_raw/compressed", "/camera/image_raw"]
    while not stop.is_set():
        try:
            print(f"connecting to {args.url} ...")
            async with websockets.connect(args.url, subprotocols=["foxglove.sdk.v1", "foxglove.websocket.v1"],
                                          max_size=None, open_timeout=10, ping_interval=None) as ws:
                channels, sub_schema, subscribed = {}, None, False
                async for raw in ws:
                    if stop.is_set():
                        return
                    if isinstance(raw, str):
                        m = json.loads(raw)
                        if m.get("op") == "advertise":
                            for c in m["channels"]:
                                channels[c["topic"]] = c
                            if not subscribed:
                                for t in wanted:
                                    if t in channels:
                                        c = channels[t]
                                        if "Image" not in c["schemaName"]:
                                            continue
                                        await ws.send(json.dumps({"op": "subscribe", "subscriptions": [{"id": 1, "channelId": c["id"]}]}))
                                        name = c["schemaName"]
                                        sub_schema = name if "/msg/" in name else name.replace("/", "/msg/")
                                        subscribed = True
                                        print(f"subscribed to {t} ({c['schemaName']}, encoding {c['encoding']})")
                                        break
                                if not subscribed:
                                    cams = [t for t, c in channels.items() if "Image" in c["schemaName"]]
                                    print(f"none of {wanted} advertised yet. Image topics seen: {cams}")
                        continue
                    if raw[0] == 1 and sub_schema:  # messageData: op, u32 subscription id, u64 timestamp, payload
                        payload = raw[13:]
                        try:
                            frame = decode_message(sub_schema, payload, typestore)
                        except Exception as e:
                            print("decode failed:", e)
                            continue
                        with lock:
                            latest["frame"], latest["t"] = frame, time.time()
                            latest["n"] += 1
        except Exception as e:
            print(f"connection problem: {e!r}; retrying in 2 s")
            await asyncio.sleep(2)


def webcam_reader():
    src = args.webcam
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
    while not stop.is_set():
        ok, f = cap.read()
        if not ok:
            if not str(src).isdigit():
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            time.sleep(0.05)
            continue
        with lock:
            latest["frame"], latest["t"] = f, time.time()
            latest["n"] += 1


# ------------------------------------------------------------------ detector + window
from yolo_posture import classify_posture  # noqa: E402  (same classifier as the ROS node)
def draw(vis, res, names, single, fps, ms):
    th = max(2, vis.shape[1] // 640)
    fs = max(0.5, vis.shape[1] / 1600)
    n = 0
    if res.boxes is not None and len(res.boxes):
        boxes = res.boxes.xyxy.cpu().numpy(); confs = res.boxes.conf.cpu().numpy(); cls = res.boxes.cls.cpu().numpy().astype(int)
        kps = res.keypoints.data.cpu().numpy() if res.keypoints is not None else None
        for i, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
            name = str(names[int(cls[i])])
            post = next((p for p in ("lying", "sitting", "standing") if p in name.lower()), "person")
            if single and post == "person":
                k = kps[i] if kps is not None and i < len(kps) and kps.shape[-1] == 3 else None
                g = classify_posture(boxes[i], k, vis.shape)
                post = g + "?" if g != "person" else "person"
            col = COLOURS.get(post.rstrip("?"), COLOURS["person"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, th)
            if kps is not None and i < len(kps) and kps.shape[-1] == 3:
                k = kps[i]
                for a, b in SKELETON:
                    if k[a, 2] > 0.4 and k[b, 2] > 0.4:
                        cv2.line(vis, tuple(map(int, k[a, :2])), tuple(map(int, k[b, :2])), (255, 255, 255), th)
            label = f"{post} {confs[i]:.2f}"
            cv2.putText(vis, label, (x1, max(y1 - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)
            n += 1
    hud = f"{n} person(s) | {fps:.1f} fps | infer {ms:.0f} ms"
    cv2.putText(vis, hud, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(vis, hud, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    return vis


def main():
    from ultralytics import YOLO
    model = YOLO(args.model)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    print("classes:", names)
    if args.webcam is None and not args.url:
        sys.exit("give --url ws://<robot-computer-ip>:8765 (the address you use in Foxglove) or --webcam 0")
    if args.webcam is not None:
        threading.Thread(target=webcam_reader, daemon=True).start()
    else:
        threading.Thread(target=lambda: asyncio.run(foxglove_reader()), daemon=True).start()
    writer, last_n, hist, last = None, -1, [], 0.0
    gui = not args.no_window
    if gui:
        cv2.namedWindow("Go2 YOLO", cv2.WINDOW_NORMAL)
    done = 0
    def key(ms):
        if gui:
            return cv2.waitKey(ms) & 0xFF
        time.sleep(ms / 1000.0)
        return -1
    while True:
        with lock:
            frame, n = latest["frame"], latest["n"]
        if frame is None or n == last_n or time.time() - last < 1.0 / args.max_fps:
            if key(5) == ord("q"):
                break
            continue
        last_n, t0 = n, time.time()
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device or None, verbose=False)[0]
        ms = 1000 * (time.time() - t0)
        if last:
            hist = (hist + [1.0 / max(time.time() - last, 1e-3)])[-10:]
        last = time.time()
        vis = draw(frame.copy(), res, names, len(names) == 1, float(np.mean(hist)) if hist else 0.0, ms)
        if args.record:
            if writer is None:
                writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 10, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        done += 1
        if gui:
            cv2.imshow("Go2 YOLO", vis)
        else:
            print(f"frame {done}: {frame.shape[1]}x{frame.shape[0]}, {len(res.boxes) if res.boxes is not None else 0} person(s), "
                  f"infer {ms:.0f} ms, age {1000 * (time.time() - latest['t']):.0f} ms", flush=True)
        k = key(1)
        if k == ord("q") or (args.frames and done >= args.frames):
            if not gui:
                cv2.imwrite("laptop_viewer_last.jpg", vis)
            break
        if k == ord("s"):
            fn = time.strftime("go2_yolo_%H%M%S.jpg"); cv2.imwrite(fn, vis); print("saved", fn)
    stop.set()
    if writer:
        writer.release()
    if gui:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
