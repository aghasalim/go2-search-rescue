#!/usr/bin/env python3
"""Score a posture classifier on Go2-camera person crops (labels.csv: crop,label,note).

  python eval_go2_posture.py best.pt posture_data/go2_crops [--lying-frames DIR]
--lying-frames: whole Go2 frames that each show one person lying; the largest person box is cropped.
"""
import argparse
import csv
import glob
import os
from collections import Counter

from PIL import Image
from ultralytics import YOLO


def crop_largest(det, path):
    im = Image.open(path).convert("RGB")
    r = det(im, classes=[0], conf=0.25, verbose=False)[0]
    if not len(r.boxes):
        return None
    x1, y1, x2, y2 = max(r.boxes.xyxy.tolist(), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    w, h = x2 - x1, y2 - y1
    return im.crop((max(0, x1 - .1 * w), max(0, y1 - .1 * h), min(im.width, x2 + .1 * w), min(im.height, y2 + .1 * h)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("crops")
    ap.add_argument("--lying-frames")
    ap.add_argument("--det", default="yolo11n.pt")
    a = ap.parse_args()
    clf = YOLO(a.model)
    names = clf.names
    items = [(os.path.join(a.crops, r["crop"]), r["label"], r["note"])
             for r in csv.DictReader(open(os.path.join(a.crops, "labels.csv")))]
    rows = [(Image.open(p).convert("RGB"), lab, note) for p, lab, note in items]
    if a.lying_frames:
        det, missed = YOLO(a.det), 0
        for f in sorted(glob.glob(os.path.join(a.lying_frames, "*.jpg"))):
            c = crop_largest(det, f)
            if c is None:
                missed += 1
            else:
                rows.append((c, "lying", ""))
        print(f"lying frames: {missed} with no person box (not scored)")
    conf = Counter()
    for im, lab, note in rows:
        pred = names[clf(im, verbose=False)[0].probs.top1]
        conf[(lab, note, pred)] += 1
    for subset, keep in (("all", lambda n: True), ("without legs-only", lambda n: n != "legs_only")):
        tot = sum(v for (l, n, p), v in conf.items() if keep(n))
        ok = sum(v for (l, n, p), v in conf.items() if keep(n) and l == p)
        print(f"\n{subset}: {ok}/{tot} = {ok / max(tot, 1):.1%}")
        for lab in ("lying", "sitting", "standing"):
            got = Counter()
            for (l, n, p), v in conf.items():
                if l == lab and keep(n):
                    got[p] += v
            if got:
                print(f"  {lab:9s} n={sum(got.values()):3d}  right {got[lab]:3d}  " +
                      "  ".join(f"->{p} {v}" for p, v in got.items() if p != lab))


if __name__ == "__main__":
    main()
