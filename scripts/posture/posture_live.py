#!/usr/bin/env python3
"""Live posture view on the Go2 camera (read only: nothing is sent to the robot).

Person detector -> crop -> lying / sitting / standing classifier, shown in a window and printed.
The label of each person is a vote over the last --vote frames (people matched by box overlap).
  python scripts/posture/posture_live.py posture_best.pt
Press q in the window (or Ctrl+C) to stop.
"""
import argparse
import asyncio
import os
import sys
from collections import Counter, deque

import cv2
import websockets
from PIL import Image
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import vla_foxglove as vf  # noqa: E402

vf.W = vf.H = None
COLORS = {"lying": (0, 0, 255), "sitting": (0, 200, 255), "standing": (0, 200, 0)}


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / max(area(a) + area(b) - inter, 1e-6)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("classifier")
    ap.add_argument("--det", default="yolo11n.pt")
    ap.add_argument("--robot", default="10.32.1.59")
    ap.add_argument("--ns", default="/go2_01")
    ap.add_argument("--vote", type=int, default=5)
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()
    det, clf = YOLO(a.det), YOLO(a.classifier)
    tracks = []                                   # [box, deque of labels]
    async with websockets.connect(f"ws://{a.robot}:8765", subprotocols=["foxglove.sdk.v1"], max_size=None) as ws:
        bot = vf.Robot(ws, a.ns)
        await bot.setup(drive=False)
        rx = asyncio.create_task(bot.receive())
        last_t = 0.0
        while True:
            await asyncio.sleep(0.05)
            if bot.frame is None or bot.frame_t == last_t:
                continue
            last_t, frame = bot.frame_t, bot.frame
            boxes = det(frame[:, :, ::-1], classes=[0], conf=0.4, verbose=False)[0].boxes.xyxy.tolist()
            im, new, out = Image.fromarray(frame), [], []
            for b in boxes:
                w, h = b[2] - b[0], b[3] - b[1]
                crop = im.crop((max(0, b[0] - .1 * w), max(0, b[1] - .1 * h),
                                min(im.width, b[2] + .1 * w), min(im.height, b[3] + .1 * h)))
                p = clf(crop, verbose=False)[0].probs
                lab, conf = clf.names[p.top1], float(p.top1conf)
                old = max(tracks, key=lambda t: iou(t[0], b), default=None)
                hist = old[1] if old is not None and iou(old[0], b) > 0.3 else deque(maxlen=a.vote)
                hist.append(lab)
                new.append([b, hist])
                voted = Counter(hist).most_common(1)[0][0]
                out.append((b, voted, conf))
            tracks = new
            print(" | ".join(f"{v} ({c:.2f})" for _, v, c in out) or "no person", flush=True)
            if not a.no_window:
                img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                for b, v, c in out:
                    x1, y1, x2, y2 = map(int, b)
                    cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[v], 3)
                    cv2.putText(img, f"{v} {c:.2f}", (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLORS[v], 3)
                cv2.imshow("Go2 posture", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        rx.cancel()


if __name__ == "__main__":
    assert iou((0, 0, 2, 2), (1, 1, 3, 3)) - 1 / 7 < 1e-9 and iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0
    asyncio.run(main())
