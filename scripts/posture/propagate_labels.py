#!/usr/bin/env python3
"""Spread hand posture labels to the neighbouring video frames of the same person.

Hand labels come from bags_to_crops.py (crop name <bag>_<t>_<i>.jpg + labels.csv). For every labelled
crop we find its frame again, take detection i, and follow that person frame by frame (box IoU >= --iou)
for --window seconds before and after. Every followed crop gets the same label; a detection claimed by
two different labels is dropped.
  python propagate_labels.py go2_data/team/go2-bags go2_data/runs --keys datasets/go2_bag_crops \
      --out datasets/go2_prop --window 1.0
"""
import argparse
import csv
import glob
import io
import os
from collections import defaultdict

import av
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from PIL import Image
from ultralytics import YOLO


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / max(area(a) + area(b) - inter, 1e-6)


def crop_box(b, W, H):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return (max(0, x1 - .1 * w), max(0, y1 - .1 * h), min(W, x2 + .1 * w), min(H, y2 + .1 * h))


def crop_size(b, W, H):
    c = [int(round(v)) for v in crop_box(b, W, H)]   # PIL crop rounds the box the same way
    return c[2] - c[0], c[3] - c[1]


def frames_in(path, ns, windows):
    """All decoded frames (t relative to the first frame, image) that fall inside any window."""
    out, t0 = [], None
    with open(path, "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        codec = av.CodecContext.create("h264", "r")
        for _, ch, msg, m in r.iter_decoded_messages(topics=[f"{ns}/camera/video/h264"]):
            try:
                dec = [fr for p in codec.parse(bytes(m.data)) for fr in codec.decode(p)]
            except av.error.InvalidDataError:
                continue
            if not dec:
                continue
            t = msg.log_time / 1e9
            t0 = t if t0 is None else t0
            rt = t - t0
            if any(a <= rt <= b for a, b in windows):
                buf = io.BytesIO()                 # JPEG in memory: raw 720p frames would blow the 10 GB pod limit
                dec[-1].to_image().save(buf, "JPEG", quality=95)
                out.append((rt, buf.getvalue()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--keys", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ns", default="/go2_01")
    ap.add_argument("--window", type=float, default=1.0)
    ap.add_argument("--iou", type=float, default=0.4)
    ap.add_argument("--det", default="yolo11n.pt")
    a = ap.parse_args()
    keys = defaultdict(list)                       # bag -> [(t, crop size, label)]
    for r in csv.DictReader(open(os.path.join(a.keys, "labels.csv"))):
        bag, t, i = r["crop"][:-4].rsplit("_", 2)
        keys[bag].append((float(t), Image.open(os.path.join(a.keys, r["crop"])).size, r["label"]))
    det = YOLO(a.det)
    bags = {os.path.basename(p).rsplit("_", 1)[0]: p
            for d in a.dirs for p in glob.glob(os.path.join(d, "**", "*.mcap"), recursive=True)}
    total = defaultdict(int)
    for bag, ks in sorted(keys.items()):
        fr = frames_in(bags[bag], a.ns, [(t - a.window - 0.2, t + a.window + 0.2) for t, _, _ in ks])
        boxes = {}
        img = lambda k: Image.open(io.BytesIO(fr[k][1])).convert("RGB")
        W, H = img(0).size if fr else (0, 0)

        def det_at(k):
            if k not in boxes:
                boxes[k] = det(img(k), classes=[0], conf=0.3, imgsz=1280, verbose=False)[0].boxes.xyxy.tolist()
            return boxes[k]
        claim = defaultdict(set)                   # (frame, det) -> labels
        for t, (cw, ch), lab in ks:
            # the labelled crop's frame is within 0.1 s (name is rounded): pick the detection whose
            # crop size matches the labelled crop best, over the candidate frames
            cand = [(abs(crop_size(b, W, H)[0] - cw) + abs(crop_size(b, W, H)[1] - ch), k, i)
                    for k in range(len(fr)) if abs(fr[k][0] - t) <= 0.1 for i, b in enumerate(det_at(k))]
            if not cand or min(cand)[0] > 6:
                continue
            _, k0, i = min(cand)
            claim[(k0, i)].add(lab)
            for step in (1, -1):
                prev, k = det_at(k0)[i], k0 + step
                while 0 <= k < len(fr) and abs(fr[k][0] - t) <= a.window:
                    bs = det_at(k)
                    j = max(range(len(bs)), key=lambda j: iou(bs[j], prev), default=None)
                    if j is None or iou(bs[j], prev) < a.iou:
                        break
                    claim[(k, j)].add(lab)
                    prev, k = bs[j], k + step
        for (k, j), labs in claim.items():
            if len(labs) != 1:
                continue
            lab = labs.pop()
            x1, y1, x2, y2 = boxes[k][j]
            if (x2 - x1) * (y2 - y1) < 40 * 40:
                continue
            os.makedirs(os.path.join(a.out, lab), exist_ok=True)
            img(k).crop(crop_box(boxes[k][j], W, H)).save(os.path.join(a.out, lab, f"{bag}_{fr[k][0]:06.2f}_{j}.jpg"), quality=92)
            total[lab] += 1
        print(bag, dict(total), flush=True)
    print("TOTAL", dict(total), sum(total.values()))


if __name__ == "__main__":
    assert abs(iou((0, 0, 2, 2), (1, 1, 3, 3)) - 1 / 7) < 1e-9
    main()
