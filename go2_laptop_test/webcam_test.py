"""Webcam test of the person detector + posture classifier (same code path as the robot node).

  D:\\roomgen\\webcam_venv\\Scripts\\python.exe webcam_test.py                       # stock yolo11n-pose + posture_clf
  D:\\roomgen\\webcam_venv\\Scripts\\python.exe webcam_test.py runs\\person_sweep\\freeze10\\weights\\best.pt
  ... webcam_test.py MODEL --record D:\\roomgen\\_incoming\\webcam_raw   # also saves the RAW frames (no drawings), 2 per second
Keys: q quit.
"""
import os, sys, time
import cv2
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "perception"))
from yolo_posture import classify_posture  # noqa: E402

args = [a for a in sys.argv[1:]]
rec = None
if "--record" in args:
    i = args.index("--record"); rec = args[i + 1]; del args[i:i + 2]; os.makedirs(rec, exist_ok=True)
path = args[0] if args else os.path.join(ROOT, "yolo11n-pose.pt")
model = YOLO(path)
single = len(model.names) == 1
print("Using", path, "| classes:", model.names)
COL = {"lying": (0, 0, 255), "sitting": (0, 200, 255), "standing": (0, 200, 0)}
cap = cv2.VideoCapture(0); last_rec = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if rec and time.time() - last_rec > 0.5:
        cv2.imwrite(os.path.join(rec, f"raw_{int(time.time() * 1000)}.jpg"), frame); last_rec = time.time()
    r = model(frame, imgsz=640, conf=0.25, verbose=False)[0]
    vis = r.plot(labels=False, boxes=False)       # skeletons only; boxes + posture drawn below
    kp = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None
    for i, b in enumerate(r.boxes.xyxy.cpu().numpy()):
        name = model.names[int(r.boxes.cls[i])]
        post = classify_posture(b, kp[i] if kp is not None else None, frame.shape) if single else name.replace("person_", "")
        x1, y1, x2, y2 = map(int, b); c = COL.get(post, (255, 255, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
        cv2.putText(vis, f"{post} {float(r.boxes.conf[i]):.2f}", (x1, max(15, y1 - 5)), 0, 0.6, c, 2)
    cv2.imshow("people (q to quit)", vis)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
