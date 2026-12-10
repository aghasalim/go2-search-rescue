# smoke_y11: person pose detector for the Go2 (2026-12-05)

Newest YOLO model. **Not deployed on the robot yet**: the robot still runs `go2_y11`
(`models/detector/go2_y11.pt` on the team repo `models` branch). Try it side by side before switching.

- `smoke_y11.pt`: yolo11n-pose, 1 class (person) + 17 COCO keypoints, 6 MB. = `go2_y11` fine-tuned 30 more
  epochs with 930 burning-room frames rendered in Isaac Sim (volumetric smoke, dark, fire).
- `posture_clf.npz` + `yolo_posture.py`: posture (lying / sitting / standing / "person" = can't tell) from the
  keypoints. Same classifier the robot uses now; keep the two files in the same folder.
- `eval/`: full scores (real webcam + Go2 test bags, Isaac fire rooms). `train/`: training args and curves.

## Use

```python
from ultralytics import YOLO
from yolo_posture import classify_posture

model = YOLO("smoke_y11.pt")
r = model("frame.jpg", conf=0.25)[0]
for box, kp in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()):
    print(box, classify_posture(box, kp, r.orig_shape))
```

On the robot (perception package): copy `smoke_y11.pt` to `perception/models/`, then
`MODEL=models/smoke_y11.pt bash run_detector.sh`.

## Scores vs the deployed go2_y11 (in brackets)

None / dark / smoke / blur. Go2 test bags = 11 real robot recordings, 709 people, 223 lying.

| set | found | lying right | fp per image |
|---|---|---|---|
| Go2 test bags | 0.89 / 0.77 / 0.81 / 0.81 (0.85 / 0.75 / 0.81 / 0.80) | 0.88 / 0.76 / 0.80 / 0.80 (0.83 / 0.75 / 0.81 / 0.75) | 0.08 / 0.08 / 0.06 / 0.06 (0.05 / 0.06 / 0.04 / 0.04) |
| Webcam | 0.99 / 0.92 / 0.92 / 0.85 (0.99 / 0.96 / 0.98 / 0.99) | 0.93 / 0.94 / 0.84 / 0.61 (0.94 / 0.91 / 0.91 / 0.93) | |

Isaac burning rooms (24 test rooms, other seeds than training), found by smoke between camera and person:
light 0.92 (0.91), medium 0.86 (0.80), **heavy 0.56 (0.40)**, dense 0.38 (0.38, only 8 people);
blanket-covered 0.79 (0.72), calm 0.89 (0.90); fp 0.05-0.11 (0.02-0.07).

Trade-offs: better in heavy smoke and on lying people in the robot recordings; a few more false boxes
(84 vs 51 in 1003 Go2 frames, ~14 of them one grey crumpled curtain, only 2 at conf >= 0.5); worse on blurred
webcam frames (boxes the lying person's head and torso but leaves out smeared legs).
Caveat: the Go2 test bags are the same day and rooms as the training bags; a new building is the real test.
