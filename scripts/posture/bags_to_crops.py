#!/usr/bin/env python3
"""Cut person crops out of our Go2 class recordings (MCAP bags) for posture labelling.

One frame every --every seconds, person detector on the full frame, crops saved as <bag>_<t>_<i>.jpg,
plus numbered contact sheets (sheet_XXXX.jpg) to label by eye and proposals.csv (box shape guess).
  python bags_to_crops.py go2_data/team/go2-bags go2_data/runs --out datasets/go2_bag_crops
"""
import argparse
import csv
import glob
import os

import av
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from PIL import Image, ImageDraw
from ultralytics import YOLO


def frames(path, ns, every):
    with open(path, "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        codec, next_t = av.CodecContext.create("h264", "r"), None
        for _, ch, msg, m in r.iter_decoded_messages(topics=[f"{ns}/camera/video/h264"]):
            try:
                dec = [fr for p in codec.parse(bytes(m.data)) for fr in codec.decode(p)]
            except av.error.InvalidDataError:      # packets before the first keyframe
                continue
            t = msg.log_time / 1e9
            if dec and (next_t is None or t >= next_t):
                next_t = t + every
                yield t, dec[-1].to_image()


def guess(w, h):
    return "lying" if w > 1.3 * h else "standing" if h > 2.2 * w else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ns", default="/go2_01")
    ap.add_argument("--every", type=float, default=2.0)
    ap.add_argument("--det", default="yolo11n.pt")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    det, rows = YOLO(a.det), []
    bags = sorted(p for d in a.dirs for p in glob.glob(os.path.join(d, "**", "*.mcap"), recursive=True))
    for bag in bags:
        name, n0 = os.path.basename(bag).rsplit("_", 1)[0], len(rows)
        t0 = None
        for t, im in frames(bag, a.ns, a.every):
            t0 = t if t0 is None else t0
            r = det(im, classes=[0], conf=0.3, imgsz=1280, verbose=False)[0]
            for i, (x1, y1, x2, y2) in enumerate(r.boxes.xyxy.tolist()):
                w, h = x2 - x1, y2 - y1
                if w * h < 40 * 40:
                    continue
                fn = f"{name}_{t - t0:05.1f}_{i}.jpg"
                im.crop((max(0, x1 - .1 * w), max(0, y1 - .1 * h), min(im.width, x2 + .1 * w),
                         min(im.height, y2 + .1 * h))).save(os.path.join(a.out, fn), quality=92)
                rows.append((fn, guess(w, h)))
        print(f"{name}: {len(rows) - n0} crops", flush=True)
    with open(os.path.join(a.out, "proposals.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("crop", "guess")] + rows)
    for s in range(0, len(rows), 40):
        sheet = Image.new("RGB", (8 * 160, 5 * 200), "white")
        d = ImageDraw.Draw(sheet)
        for i, (fn, g) in enumerate(rows[s:s + 40]):
            c = Image.open(os.path.join(a.out, fn))
            c.thumbnail((156, 180))
            sheet.paste(c, ((i % 8) * 160 + 2, (i // 8) * 200 + 18))
            d.text(((i % 8) * 160 + 4, (i // 8) * 200 + 2), f"{s + i} {g}", fill="red")
        sheet.save(os.path.join(a.out, f"sheet_{s:04d}.jpg"), quality=85)
    print(len(rows), "crops,", (len(rows) + 39) // 40, "sheets")


if __name__ == "__main__":
    assert guess(200, 100) == "lying" and guess(50, 200) == "standing" and guess(100, 120) == "?"
    main()
