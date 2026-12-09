#!/usr/bin/env python3
"""Train a lying / sitting / standing classifier on person crops from POLAR (CC BY 4.0, Ma & Liang 2021).

POLAR has one labelled person per photo. We crop that person (10% margin) and train YOLO11-cls on
3 classes: lying, sitting, standing (= stand + walk + run). Squat, bend, jump and stretch are left out.
  python train_polar_cls.py --polar ~/aghasalim/datasets/polar --out ~/aghasalim/datasets/polar_cls
  python train_polar_cls.py ... --train --model yolo11l-cls.pt --epochs 30
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

KEEP = {8: "lying", 2: "sitting", 7: "standing", 4: "standing", 1: "standing"}   # POLAR ids -> ours


def crop_one(args):
    img_path, lbl_path, out_dir = args
    with open(lbl_path) as f:
        rows = [r.split() for r in f if r.strip()]
    if len(rows) != 1 or int(rows[0][0]) not in KEEP:
        return None
    c, x, y, w, h = int(rows[0][0]), *map(float, rows[0][1:5])
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    m = 0.1
    box = (max(0, (x - w / 2 - m * w) * W), max(0, (y - h / 2 - m * h) * H),
           min(W, (x + w / 2 + m * w) * W), min(H, (y + h / 2 + m * h) * H))
    if box[2] - box[0] < 16 or box[3] - box[1] < 16:
        return None
    name = KEEP[c]
    dst = os.path.join(out_dir, name, os.path.basename(img_path).rsplit(".", 1)[0] + ".jpg")
    im.crop(box).save(dst, quality=92)
    return name


def prepare(polar, out):
    counts = {}
    for split in ("train", "val", "test"):
        sd = os.path.join(out, split)
        for n in set(KEEP.values()):
            os.makedirs(os.path.join(sd, n), exist_ok=True)
        jobs = []
        for fn in os.listdir(os.path.join(polar, "images", split)):
            lbl = os.path.join(polar, "labels", split, fn.rsplit(".", 1)[0] + ".txt")
            if os.path.exists(lbl):
                jobs.append((os.path.join(polar, "images", split, fn), lbl, sd))
        with ThreadPoolExecutor(16) as ex:
            for name in ex.map(crop_one, jobs):
                if name:
                    counts[(split, name)] = counts.get((split, name), 0) + 1
    for k in sorted(counts):
        print(*k, counts[k], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--polar", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--model", default="yolo11l-cls.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=224)
    a = ap.parse_args()
    if not os.path.isdir(os.path.join(a.out, "train", "lying")) or not os.listdir(os.path.join(a.out, "train", "lying")):
        prepare(a.polar, a.out)
    if a.train:
        from ultralytics import YOLO
        m = YOLO(a.model)
        m.train(data=a.out, epochs=a.epochs, imgsz=a.imgsz, batch=64, device=0, workers=2,
                project=os.path.join(os.path.dirname(a.out), "..", "outputs", "posture"),
                name=os.path.basename(a.model).split(".")[0] + "_polar3", exist_ok=True)
        r = m.val(data=a.out, split="test")
        print("TEST top1", r.top1, flush=True)


if __name__ == "__main__":
    assert KEEP[8] == "lying" and KEEP[1] == "standing" and 0 not in KEEP   # squat left out
    main()
