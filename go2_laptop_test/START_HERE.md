# Go2 rescue dog: laptop test kit (2026-12-04)

Everything you can test on a laptop **without the robot**: the person detector + posture model, the phone/iPad
controller UI, and the LiDAR map dashboard. Paths below are relative to this folder (where this file is).

| What | Where |
|---|---|
| Detector (deployed `go2_y11`, fine-tuned yolo11n-pose) | `perception/models/best.pt` (older `full_lr1e-3.pt` and stock `yolo11n-pose.pt` next to it) |
| Posture classifier (lying / sitting / standing / "person") | robot detector: `perception/models/posture_sitft.pt` (crop); webcam tools: `perception/posture_clf.npz` (keypoints) |
| AI pilot (search, approach lying people, dashboard orders) | `controller/pilot.py`, run by `controller/server.py`; optional SmolVLA: `ai/smolvla_driver.py` |
| Webcam test | `webcam_test.py` (simple), `perception/laptop_yolo_viewer.py` (same viewer you use with the robot) |
| Real test set + scorer | `datasets/real_eval` (164 webcam frames), `datasets/roboflow_down_human` (29 lying photos), `tools/real_eval.py` |
| Reference scores of the deployed model | `runs/real_eval/deployed_v1.json` |
| Controller UI (sticks, STOP, postures, camera, LiDAR) | `controller/` (robot side is a **stub**: it prints commands, nothing moves) |
| LiDAR map + path-to-people dashboard | `perception/lidar_map.py`, demo map `demo/demo_map.npz` |
| Robot-side detector (ROS 2), Docker files | `perception/README.md` |
| Full project notes | `CLAUDE.md` |

## 1. Install (once, about 5-10 min, needs internet, ~1 GB download for torch)

Needs Python 3.10 or newer (tested with 3.12). Windows without admin: python.org installer, untick "for all users".

Windows (PowerShell, in this folder):
```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements-laptop.txt
```
Mac / Linux:
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-laptop.txt
```
Below, `PY` means `.venv\Scripts\python` (Windows) or `.venv/bin/python` (Mac/Linux). Run everything from this folder.

## 2. Tests (no robot)

### a. Self-checks (seconds)
```
PY controller/server.py --selftest        -> "selftest ok"   (speed clamps, watchdog, STOP / motors-off latch, resume)
PY perception/lidar_map.py --selftest     -> "selftest ok: [2, 1] ..."   (path planner through a door)
```

### b. Model live on the webcam (q = quit)
```
PY webcam_test.py perception/models/best.pt
PY perception/laptop_yolo_viewer.py --webcam 0 --model perception/models/best.pt     (s = screenshot)
```
Try: standing, sitting on a chair, lying on the floor, only your torso in view, lights off, far away.
Colours: **red = lying**, orange = sitting, green = standing; "person" = seen but posture unknown
(sitting/standing without visible knees/ankles; lying is never downgraded).
Compare with the stock model: `PY webcam_test.py perception/models/yolo11n-pose.pt`.
Want more real training data? `PY webcam_test.py perception/models/best.pt --record webcam_raw` saves 2 raw frames/s.

### c. Model score on the real test set (about 1 minute on CPU)
```
PY tools/real_eval.py --model perception/models/best.pt --out my_eval.json
```
Should match `runs/real_eval/deployed_v1.json`: webcam found ~98%, lying found+called lying ~94%, and still ~96-99% found
on the dark / smoke / blur copies. Quick run: add `--kinds none`.

### d. Controller UI (phone / iPad / laptop browser)
```
PY controller/server.py --token test
```
Open `http://localhost:8080/?t=test` on the laptop. On a phone: the `http://<laptop-ip>:8080/?t=test` URL it prints,
same Wi-Fi (school Wi-Fi often blocks device-to-device: use your phone's hotspot; allow Python in the Windows firewall
prompt). The terminal prints every `move` / `action` the dog would get. Checklist:
- left stick: forward/back + strafe; right stick (sideways): turn; speed slider 0.1-1.0 m/s
- release the stick: velocity goes to 0 (watchdog stops it too if the page goes silent for 0.5 s)
- **STOP** button, Space or Esc: header shows STOPPED, sticks are refused until **Resume driving**
- hold "motors off" 1 s: latches like STOP
- Stand up / Lie down / Get up after fall / Sit / Hello: `action ...` lines in the terminal, posture in the header
- camera panel shows a still test picture, LiDAR panel a fake 8 x 4.5 m room (both are stub data)

### e. LiDAR map dashboard (use another port if the controller is still running)
```
PY perception/lidar_map.py --load demo/demo_map.npz --port 8081
```
Open `http://localhost:8081`: map of a test room, 3 people (2 sitting, 1 lying), rescue tour from the start: lying first, then sitting, shortest within each.
Click the map = add a person, click one = remove it, shift+click = move the start, Save writes `lidar_maps/map_*.npz/.ply`.

## 3. With the robot (later)
```
PY perception/laptop_yolo_viewer.py --url ws://ROBOT_IP:8765 --model perception/models/best.pt   (detector on the laptop)
PY perception/lidar_map.py --url ws://ROBOT_IP:8765 --port 8081                                  (live LiDAR map)
```
Howest lab Go2 from a Mac (Docker, nothing on the robot): `bash perception/run_on_laptop.sh` (detector, Foxglove on
`ws://localhost:8766`), `bash controller/run_on_laptop.sh` (phone controller), and the live map + path to the people,
all three in Docker (same image), each in its own terminal:
```
bash perception/run_map_on_laptop.sh                                                (with the detector running: 3D map + people)
bash perception/run_map_on_laptop.sh --url ws://10.32.1.59:8765 --ns /go2_01        (without it: flat LiDAR-scan map, place people by hand)
```
**All on one page:** with those three running, open the `.../all?t=TOKEN` URL the controller prints: controller (camera with
detector boxes, sticks, STOP, battery) on the left, LiDAR map with people and path on the right (`&map=PORT` if not 8081).
**Or all three from one terminal:** `bash run_all_on_laptop.sh` starts the same three containers, shows their logs with a
`[detector-node]` / `[controller-node]` / `[map-node]` prefix and prints the `/all` URL; Ctrl+C stops all three (controller
sends its final stop, map is saved). `DOMAIN=99 bash run_all_on_laptop.sh` = dry run on another ROS domain, nothing reaches the dog.
Window closed while it ran (the containers keep running): `bash run_all_on_laptop.sh stop` does the same clean stop.
Detector on the robot itself (ROS 2 container, Foxglove): `perception/README.md`.
The controller drives the lab Go2 through `RosRobot` in `controller/server.py` (worked on 2026-12-04): `controller/README.md`.

Not in this kit: Isaac Sim / SmolVLA, Houdini renders, training datasets (need the home PC and its GPU; tens of GB).
