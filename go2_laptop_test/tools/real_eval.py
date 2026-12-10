"""Judge a person/posture model on REAL images (synthetic val mAP says little about the robot).

Eval sets (datasets/real_eval):
  webcam    164 frames of Pawel's webcam test (standing / sitting / lying), boxes + posture per frame
  rf_lying  Roboflow "down human" valid+test (29 real photos, lying)
Each set can be degraded to mimic hard conditions: dark (low light + sensor noise), smoke (grey haze + blur),
blur (motion blur). Same random seed every run, so models are compared on identical pixels.

Metrics per set: found = person matched at IoU>=0.4 (any posture), posture = right posture among found,
lying_found = lying people found AND called lying, fp/img = boxes that match nobody (e.g. the gaming chair).

  python tools/real_eval.py --model runs/yolo_v0_89/weights/best.pt
  python tools/real_eval.py --model yolo11n-pose.pt --posture heuristic --conf 0.25 --imgsz 640
"""
import argparse, glob, json, os, sys
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "perception"))
EVAL = os.path.join(ROOT, "datasets", "real_eval")
RF = os.path.join(ROOT, "datasets", "roboflow_down_human")


def load_sets():
    web = json.load(open(os.path.join(EVAL, "webcam_gt.json")))["items"]
    sets = {"webcam": [(os.path.join(EVAL, it["image"]), [(it["box"], it["label"])]) for it in web]}
    rf = []
    for f in sorted(p.replace(os.sep, "/") for p in glob.glob(f"{RF}/valid/images/*") + glob.glob(f"{RF}/test/images/*")):  # Windows glob: images\x.jpg
        im = cv2.imread(f); h, w = im.shape[:2]; gts = []
        for l in open(f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt").read().split("\n"):
            if not l.strip(): continue
            c, x, y, bw, bh = map(float, l.split()[:5])
            if int(c) == 4:
                gts.append(([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h], "lying"))
        rf.append((f, gts))
    sets["rf_lying"] = rf
    return sets


def degrade(im, kind, rng):
    if kind == "none": return im
    f = im.astype(np.float32)
    if kind == "dark":      # dim room at night: ~4x less light, gamma, sensor noise
        f = 255 * (f / 255 * 0.25) ** 1.2 + rng.normal(0, 6, f.shape)
    elif kind == "smoke":   # haze: blend toward grey, lose contrast and detail
        f = cv2.GaussianBlur(f * 0.4 + 0.6 * np.array([175, 178, 180], np.float32), (9, 9), 0) + rng.normal(0, 3, f.shape)
    elif kind == "blur":    # robot moving / camera shake
        k = np.zeros((15, 15), np.float32); k[7, :] = 1 / 15
        f = cv2.filter2D(f, -1, k)
    return np.clip(f, 0, 255).astype(np.uint8)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def posture_of_name(n):
    n = str(n).lower()
    for p in ("lying", "sitting", "standing"):
        if p in n: return p
    return "person"


def evaluate(model, posture_mode, conf, imgsz, sets, kinds, device=None):  # None = GPU if there is one, else CPU (laptops)
    from yolo_posture import guess_posture, classify_posture
    names = model.names
    rows = {}
    for kind in kinds:
        for sname, items in sets.items():
            rng = np.random.default_rng(0)
            n_gt = n_found = n_post = n_lying = n_lying_ok = n_fp = 0; conf_mat = {}
            for path, gts in items:
                im = degrade(cv2.imread(path), kind, rng)
                r = model.predict(im, conf=conf, imgsz=imgsz, verbose=False, device=device)[0]
                boxes = r.boxes.xyxy.cpu().numpy(); cls = r.boxes.cls.cpu().numpy().astype(int)
                kp = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None
                preds = []
                for i, b in enumerate(boxes):
                    p = posture_of_name(names[cls[i]])
                    if p == "person" and posture_mode != "none":
                        k = kp[i] if kp is not None else None
                        p = guess_posture(b, k, im.shape[0]) if posture_mode == "heuristic" else classify_posture(b, k, im.shape)
                    preds.append((b, p))
                used = set()
                for gb, gl in gts:
                    n_gt += 1; n_lying += gl == "lying"
                    best, bi = 0.4, -1
                    for j, (pb, _) in enumerate(preds):
                        if j not in used and iou(gb, pb) >= best: best, bi = iou(gb, pb), j
                    if bi < 0:
                        conf_mat[(gl, "missed")] = conf_mat.get((gl, "missed"), 0) + 1; continue
                    used.add(bi); n_found += 1; pl = preds[bi][1]
                    conf_mat[(gl, pl)] = conf_mat.get((gl, pl), 0) + 1
                    n_post += pl == gl; n_lying_ok += gl == "lying" and pl == "lying"
                n_fp += len(preds) - len(used)
            rows[(kind, sname)] = dict(found=n_found / max(n_gt, 1), posture=n_post / max(n_found, 1),
                                       lying_found=n_lying_ok / max(n_lying, 1) if n_lying else None,
                                       fp_per_img=n_fp / len(items), n=n_gt,
                                       confusion={f"{a}->{b}": v for (a, b), v in sorted(conf_mat.items())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--posture", default="auto", choices=["auto", "heuristic", "clf", "none"],
                    help="for 1-class models: heuristic = old box/torso rule, clf = learned keypoint classifier")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--kinds", default="none,dark,smoke,blur")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(a.model)
    mode = a.posture if a.posture != "auto" else ("clf" if len(m.names) == 1 else "none")
    rows = evaluate(m, mode, a.conf, a.imgsz, load_sets(), a.kinds.split(","))
    print(f"\n{a.model}  posture={mode} conf={a.conf} imgsz={a.imgsz}")
    print(f"{'condition':8} {'set':9} {'found':>6} {'posture':>8} {'lying_ok':>9} {'fp/img':>7}")
    for (k, s), r in rows.items():
        lo = f"{r['lying_found']:.2f}" if r["lying_found"] is not None else "-"
        print(f"{k:8} {s:9} {r['found']:6.2f} {r['posture']:8.2f} {lo:>9} {r['fp_per_img']:7.2f}")
    if a.out:
        json.dump({"model": a.model, "posture": mode, "conf": a.conf, "imgsz": a.imgsz,
                   "rows": {f"{k}/{s}": r for (k, s), r in rows.items()}}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
