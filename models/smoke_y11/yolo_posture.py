"""Posture for single-class (COCO-style) pose models, shared by the ROS node, the laptop viewer and tools/real_eval.py.

classify_posture(): small learned classifier on the box + 17 keypoints (posture_clf.npz next to this file,
made by tools/train_posture_clf.py). Plain numpy, so it runs anywhere the node runs. Falls back to the
hand rule guess_posture() when the file is missing.
"""
import os
import numpy as np

POSTURES = ("lying", "sitting", "standing")
MIN_PROB = 0.6   # a sitting/standing call below this, or with no knee/ankle visible, -> "person" (posture unknown); lying is never downgraded
_CLF = None


def posture_features(box, kpts, shape):
    """Box shape + keypoints relative to the box (scale-free), keypoint confidences, torso direction, edge flags."""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    s = max(w, h); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    k = np.zeros((17, 3), np.float32) if kpts is None else np.asarray(kpts, np.float32).reshape(17, -1)
    c = k[:, 2] if k.shape[1] > 2 else np.ones(17, np.float32)
    vis = c > 0.3
    xy = np.where(vis[:, None], (k[:, :2] - [cx, cy]) / s, 0.0)
    torso = np.zeros(3, np.float32)
    if vis[[5, 6, 11, 12]].all():
        d = (k[11, :2] + k[12, :2] - k[5, :2] - k[6, :2]) / 2
        n = max(float(np.linalg.norm(d)), 1.0)
        torso = np.array([abs(d[0]) / n, d[1] / n, 1.0], np.float32)
    ih, iw = shape[:2]
    edges = [y2 >= ih - 3, y1 <= 2, x1 <= 2 or x2 >= iw - 3]
    return np.concatenate([[np.log(w / h)], xy.ravel(), c, torso, np.float32(edges)]).astype(np.float32)


def classify_posture(box, kpts, shape, return_probs=False):
    global _CLF
    if _CLF is None:
        # POSTURE_CLF lets eval / webcam test try another classifier without replacing the deployed one
        p = os.environ.get("POSTURE_CLF") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "posture_clf.npz")
        d = dict(np.load(p)) if os.path.exists(p) else None
        # one file can hold several classifiers stacked on axis 0 (an ensemble); their probabilities are averaged
        _CLF = False if d is None else [{k: v[i] for k, v in d.items()} for i in range(len(d["mu"]))] if d["mu"].ndim == 2 else [d]
    if _CLF is False:
        g = guess_posture(box, kpts, shape[0])
        return (g, None) if return_probs else g
    f, p = posture_features(box, kpts, shape), 0
    for c in _CLF:
        z = np.maximum((f - c["mu"]) / c["sd"] @ c["w1"] + c["b1"], 0) @ c["w2"] + c["b2"]
        e = np.exp(z - z.max()); p = p + e / e.sum() / len(_CLF)
    name = POSTURES[int(p.argmax())]
    k = None if kpts is None else np.asarray(kpts, np.float32).reshape(17, -1)
    legs = k is not None and (k.shape[1] < 3 or bool((k[13:17, 2] > 0.3).any()))   # any knee or ankle in view
    if name != "lying" and (p.max() < MIN_PROB or not legs):    # sitting vs standing is decided by the legs
        name = "person"
    return (name, p) if return_probs else name


def guess_posture(box, kpts, img_h):
    """Hand rule (old default). Uses the torso direction (shoulders -> hips) when visible, else the box shape.
    'person' = can't tell."""
    x1, y1, x2, y2 = box[:4]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    k = kpts
    def ok(*ids): return k is not None and all(k[i, 2] > 0.5 for i in ids)
    if ok(5, 6, 11, 12):
        sx, sy = (k[5, 0] + k[6, 0]) / 2, (k[5, 1] + k[6, 1]) / 2
        hx, hy = (k[11, 0] + k[12, 0]) / 2, (k[11, 1] + k[12, 1]) / 2
        dx, dy = abs(hx - sx), abs(hy - sy)
        if dx > 1.2 * dy:
            return "lying"
        if ok(13, 14):
            ky = (k[13, 1] + k[14, 1]) / 2
            if dy > 1 and abs(ky - hy) < 0.45 * dy:   # thighs roughly horizontal
                return "sitting"
            return "standing"
    if y2 >= img_h - 2:          # cut off by the bottom of the image: the box shape says nothing
        return "person"
    if w > 1.4 * h:
        return "lying"
    return "standing" if h > 1.8 * w else "sitting"
