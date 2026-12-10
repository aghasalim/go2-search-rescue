# Live person detection on the Go2, viewed in Foxglove

`yolo_person_node.py` is a ROS 2 node. It reads the Go2 front camera (`/camera/image_raw` from go2_ros2_sdk),
runs your YOLO pose model on the newest frame, and publishes a picture with boxes, skeletons and
`lying / sitting / standing + confidence` that you open in Foxglove like any other topic.

## What it publishes

| Topic | Type | What to do with it in Foxglove |
|---|---|---|
| `/perception/annotated/compressed` | sensor_msgs/CompressedImage (JPEG) | **Image panel, pick this topic. This is the one to watch.** |
| `/perception/annotations` | foxglove_msgs/ImageAnnotations | Image panel on `/camera/image_raw`, then switch this on under "Image annotations" (overlay) |
| `/perception/detections` | vision_msgs/Detection2DArray | boxes, class, score (for other nodes) |
| `/perception/persons_json` | std_msgs/String (JSON) | Raw Messages panel: boxes, class, score, 17 keypoints, fps, latency |
| `/perception/annotated` | sensor_msgs/Image | off by default (`-p publish_raw:=true`); heavy over Wi-Fi |

With `perception/run_on_laptop.sh` the prefix is `/go2_01/perception` (`PREFIX=`), so e.g. `/go2_01/perception/persons_json`.

**`persons_json` format** (one message per processed frame, also when nobody is seen; what `lidar_map.py` and
`controller/server.py` read):
```json
{"stamp": {"sec": 1765370000, "nanosec": 0}, "frame_id": "camera", "width": 1280, "height": 720,
 "model_classes": ["person"], "fps": 4.98, "infer_ms": 61.2, "latency_ms": 80.4,
 "persons": [{"class": "person", "posture": "lying", "posture_guessed": true, "score": 0.873,
              "box": [412.0, 380.5, 760.2, 590.1],
              "keypoints": [[530.1, 402.3, 0.91], "... 17 in all"]}]}
```
* `stamp`, `frame_id`: copied from the camera image the detection was made on. `width`, `height`: that image, in pixels.
* `box`: `[x1, y1, x2, y2]`, pixels of that image (top-left origin). `score`: detector confidence 0-1.
* `keypoints`: 17 `[x, y, visibility 0-1]` in COCO order (nose, eyes, ears, shoulders, elbows, wrists, hips, knees,
  ankles; left before right), or `null` for a model without keypoints.
* `class`: the model's class name. `posture`: `lying`, `sitting`, `standing` or `person` (posture unknown).
  `posture_guessed`: `true` when the posture came from the posture classifier on a 1-class model (shown with `?`).
* `fps`, `infer_ms`, `latency_ms`: detector rate, model time, and camera-message-received to published.

The top-left text on the image shows: number of people, detector fps, inference time, cpu/cuda.
The node also logs every 5 s: camera fps in, detector fps, inference ms and frame-to-publish latency.

Models: any Ultralytics file. Both models here detect one class, "person", with 17 keypoints. The posture
(`lying / sitting / standing`) comes from Salim's crop classifier `models/posture_sitft.pt` (YOLO11-L-cls on the person's
image crop, team repo `models/posture_crop/`; `run_detector.sh` uses it, `POSTURE=` switches back to the keypoint
classifier `posture_clf.npz`). It is shown with a `?` (for example `lying? 0.81`); `person?` means "a person, posture
unknown": the classifier is less than 60% sure. With `POSTURE=`, sitting vs standing is also only called when a knee or
ankle is visible, and lying is never turned into `person`. On the Mac CPU the crop classifier halves the uncapped detector
rate (13 -> 6.5 fps with 2 people), still above the 5 fps cap.

## Which model to use today

`models/best.pt` is `go2_y11` (team repo `models` branch): `full_lr1e-3` fine-tuned on Go2 robot-camera frames. On the Go2
test recordings it finds 85% of people (`full_lr1e-3` 80%), and it does not box the backpack that `full_lr1e-3` called a
lying person in the lab on 9 December. The old one is kept as `models/full_lr1e-3.pt`. `smoke_y11` (Isaac smoke frames) is
not used: it boxes that backpack again and loses lying people in blurred or smoky webcam frames.
`models/yolo11n-pose.pt` (stock) is the fallback. Do NOT copy `runs/yolo_v0_89/weights/best.pt` here: that is the
old synthetic-only model and it misses real people.
Save a few camera frames of real people (Foxglove can record): they are exactly what the next training round needs.

## Files

| File | What |
|---|---|
| `yolo_person_node.py` | the ROS 2 node (no colcon build needed, just `python3`) |
| `run_detector.sh` | starts it with sensible defaults (`MODEL=`, `TOPIC=`, `FPS=`, `IMGSZ=`, `DEVICE=` to change) |
| `install_in_container.sh` | installs ultralytics into your existing ROS container without breaking it (keeps numpy 1.x) |
| `fake_camera.py` | publishes a photo, video or webcam as `/camera/image_raw`, to test without the robot |
| `laptop_yolo_viewer.py` | fallback: runs YOLO on the laptop, reading the camera through Foxglove's port; no ROS needed |
| `Dockerfile.detector` | separate CPU container (arm64 or amd64), if you prefer not to touch your container |
| `Dockerfile.detector.jetson` | separate GPU container for a Jetson on JetPack 6 |
| `models/posture_sitft.pt` | Salim's lying/sitting/standing crop classifier, used by the node |
| `yolo_posture.py` + `posture_clf.npz` | posture from keypoints (node with `POSTURE=`, laptop viewer, webcam test) |
| `models/` | `best.pt` (fine-tuned, use this) and `yolo11n-pose.pt` (stock fallback) |
| `lidar_map.py` + `lidar_dashboard.html` | laptop: LiDAR room map (3D + 2D) and shortest path to the people found, in a browser dashboard (see the end) |

---

## Step by step (today, on the robot)

Replace `ROBOT` with the address you SSH into (the same one you type into Foxglove as `ws://ROBOT:8765`),
and `USER` with your SSH user.

### 1. On your laptop: copy the folder to the robot

The folder already has the right `models/best.pt` and `posture_clf.npz`. From the Mac (folder unzipped to `~/perception`):

```bash
scp -r ~/perception USER@ROBOT:~/perception
```

### 2. On the robot: put the folder in your running container and install

```bash
ssh USER@ROBOT
docker ps                                   # note your container's NAME (the one running the Go2 driver)
docker cp ~/perception NAME:/perception
docker exec -it NAME bash                   # a second shell in the same container; the driver keeps running
cd /perception && bash install_in_container.sh
```

The install needs internet on the robot (pip). It ends with a line starting `== OK`. It takes a few minutes the
first time; the go2_ros2_sdk image already has torch, so only ultralytics and a few small packages are added.

### 3. Check the camera topic exists

```bash
source /opt/ros/humble/setup.bash
ros2 topic list | grep -i camera            # expect /camera/image_raw (and maybe /camera/compressed)
ros2 topic hz /camera/image_raw             # Ctrl+C after a few lines; should be ~10-15 Hz
```

If the camera topic has another name, pass it as `TOPIC=...` below. If it is empty, the driver was started
with video off (`enable_video:=false`).

### 4. Start the detector

```bash
cd /perception
bash run_detector.sh                                    # fine-tuned model (models/best.pt): use this one, much better in dark/smoke
MODEL=models/yolo11n-pose.pt bash run_detector.sh       # stock COCO model, fallback
```

Wait for `warm-up ... ms` and then a line every 5 s like
`camera 14.8 fps in | detector 4.9 fps | infer 160 ms | frame->publish 190 ms`. Ctrl+C stops it.

### 5. In Foxglove on the laptop

1. Open connection, Foxglove WebSocket, `ws://ROBOT:8765` (as you do now).
2. Add panel, **Image**. In its settings choose topic `/perception/annotated/compressed`.
3. Stand in front of the dog: you should get a box, a skeleton and `standing 0.9`. Sit down, lie down.
4. Optional: a second Image panel on `/camera/image_raw` with `/perception/annotations` ticked under
   "Image annotations" shows the overlay on the full-speed camera; a Raw Messages panel on
   `/perception/persons_json` shows the numbers.

If the topic does not show up in Foxglove: your bridge may use a topic whitelist (our `deploy/foxglove_bridge.yaml`
does). Add `'^/perception/.*'` to `topic_whitelist` and restart the bridge.

### Speed knobs

| Symptom | Change |
|---|---|
| detector < 3 fps on the robot CPU | `IMGSZ=480` or `IMGSZ=320` (people far away get missed sooner) |
| want smoother video | `FPS=10` (uses more CPU; the driver also needs CPU to decode video) |
| far-away people missed | `IMGSZ=960` or `1280` (your model was trained at 1280), costs speed |
| too many false boxes | `CONF=0.5` |
| robot still too slow | use the laptop fallback below, or the GPU container |
| Go2 video in Foxglove gets choppy | `THREADS=1` (YOLO uses 2 CPU threads by default so the driver keeps the rest) |

Rough expectations (estimates, not measured on your board): yolo11n-pose at 640 on an Orin CPU is about
150-300 ms per frame (3-6 fps); on the Orin GPU in the Jetson container about 15-30 ms; on a laptop CPU
about 40-100 ms.

---

## Fallback A: run the detector on the laptop (robot only streams the camera)

No ROS on the laptop. It connects to the same Foxglove port, reads the camera, runs YOLO locally and opens a window.

```bash
# Mac (Terminal). Do the install at home or on uni Wi-Fi with internet.
cd ~/perception
python3 -m venv .venv && .venv/bin/pip install ultralytics "websockets>=12" rosbags opencv-python
.venv/bin/python laptop_yolo_viewer.py --url ws://ROBOT:8765 --model models/best.pt
.venv/bin/python laptop_yolo_viewer.py --url ws://ROBOT:8765 --model models/yolo11n-pose.pt
```

It uses `/camera/compressed` if the robot publishes it, otherwise `/camera/image_raw` (works, but a raw
1280x720 frame is 2.7 MB, so it may lag over Wi-Fi). Keys: `q` quit, `s` screenshot. `--record run.mp4` saves video.
Close Foxglove's camera panels while doing this so the Wi-Fi is not carrying the video twice.

Test the model before the lab with your own webcam (no robot at all):
```powershell
python laptop_yolo_viewer.py --webcam 0 --model models\best.pt
```

## Fallback B: separate container instead of installing into yours

On the robot (same host network, so it sees the driver's topics):
```bash
cd ~/perception
docker build -f Dockerfile.detector -t go2/yolo-detector:cpu .                 # CPU, any machine
docker run --rm -it --network host --ipc host -v ~/perception/models:/perception/models \
  go2/yolo-detector:cpu bash run_detector.sh
```
If your driver container sets `ROS_DOMAIN_ID` or `RMW_IMPLEMENTATION`, pass the same values with `-e`.

GPU on a Jetson (JetPack 6 only, check `cat /etc/nv_tegra_release` says R36):
```bash
docker build -f Dockerfile.detector.jetson -t go2/yolo-detector:jetson .
docker run --rm -it --runtime nvidia --network host --ipc host -v ~/perception/models:/perception/models \
  go2/yolo-detector:jetson bash run_detector.sh
# faster still: build a TensorRT engine once on the Jetson, then use it
docker run --rm -it --runtime nvidia -v ~/perception/models:/m go2/yolo-detector:jetson \
  yolo export model=/m/best.pt format=engine half=True imgsz=640
MODEL=models/best.engine ...
```

## Test without the robot

Any ROS 2 machine (or the CPU container), two shells:
```bash
python3 fake_camera.py --source some_photo_or_video.mp4      # or --source 0 for a webcam
bash run_detector.sh
```

## Tested

In a ROS 2 Humble container (amd64 CPU, 4 cores) on 2026-12-04:
* fake camera on `/camera/image_raw` (1280x720 bgr8, like the Go2 driver) and on `/camera/compressed`;
* both models: stock yolo11n-pose (2 of 2 and 4 of 4 people) and the fine-tuned checkpoint (see above);
* all outputs received: annotated JPEG, ImageAnnotations, Detection2DArray, JSON with 17 keypoints;
* detector kept up with the camera at the 5 fps cap: about 40-55 ms inference at 640, 60-200 ms from frame to published picture;
* a real foxglove_bridge (0.7.10) relayed `/perception/annotated/compressed`, and `laptop_yolo_viewer.py`
  read both the compressed and the raw camera through it (no ROS on the client side).

Not tested: on the robot itself, on a Jetson (CPU speed there is an estimate), the Jetson GPU Dockerfile,
`install_in_container.sh` inside the real go2_ros2_sdk image, and the laptop viewer's window on Windows
(tested headless on Linux).

---

## LiDAR room map + shortest path to the people (laptop dashboard)

`lidar_map.py` runs on the laptop (no ROS), reads the robot through the same Foxglove port, and serves a web page:
a 2D top-view map with the rescue tour from the start point to every person (lying first, then sitting, then standing;
shortest within each), and a 3D view of the LiDAR points.
It only listens; it does not move the dog.

What it reads (go2_ros2_sdk names, it picks them automatically and prints what it found):

| Topic | Used for |
|---|---|
| `/point_cloud2` or `/points` (PointCloud2, already in the `odom` frame) | the map: every cloud is merged into 5 cm voxels |
| `/scan` (LaserScan), only when there is no cloud | the map from a flat slice: hits become obstacles, the ray in front of each hit free floor. Misses anything below/above the slice (a person lying down) |
| `/odom` (Odometry) | robot pose; **where the dog is when the script connects = the start point** |
| `/perception/persons_json` (from `yolo_person_node.py`) | people on the map: direction from the camera box, distance from the LiDAR points in that direction |

```bash
# laptop, same venv as laptop_yolo_viewer.py (needs numpy, websockets, rosbags)
python lidar_map.py --url ws://ROBOT:8765
# open http://localhost:8080   (iPad on the same Wi-Fi: http://<laptop-ip>:8080)
```

**Howest lab Go2 (from the Mac, topics under `/go2_01`, `--ns /go2_01`):** the robot's own Foxglove bridge
(`ws://10.32.1.59:8765`) only offers `/go2_01/scan` + `/go2_01/odom`: no 3D cloud, no detections. The Foxglove bridge that
`run_on_laptop.sh` starts on the Mac (`ws://localhost:8766`) sees everything on the robot's DDS, incl. the 3D cloud
`/go2_01/points` (odom frame, 5 cm grid) and the detector's `/go2_01/perception/persons_json`. So, from `go2_laptop_test/`:
```bash
bash perception/run_on_laptop.sh                                                                     # terminal 1: detector
bash perception/run_map_on_laptop.sh                                                                 # terminal 2: 3D map + people
bash perception/run_map_on_laptop.sh --url ws://10.32.1.59:8765 --ns /go2_01                         # or: no detector, flat scan map
```
Port 8081 because the controller already uses 8080. The map runs in the same Docker image as the detector and controller;
maps are saved to `go2_laptop_test/lidar_maps/`. `bash perception/run_map_on_laptop.sh --load demo/demo_map.npz` = demo, no robot.
If the 8766 one never connects, the bridge in the detector container died: `docker exec ros2-jazzy-42-go2rescue-detector-node cat /tmp/foxglove_bridge.log`.

Order today: driver + Foxglove running on the robot, start the detector on the robot (step 4 above), put the dog at
the start point, start `lidar_map.py`, then walk the dog slowly around the room (turn it in place now and then so the
camera sees all sides). A person must be seen in 3 frames before the path goes to them.

In the dashboard:
* click the map = add a person by hand (click it again = remove). Use this if the detector is not running or a person
  lands in the wrong place;
* shift+click (or the "Tap adds" button on the iPad) = move the start; "Start = robot now" = start where the dog stands;
* "Save map" (Ctrl+C in the terminal does it too) writes `lidar_maps/map_*.npz` and `map_*.ply`. The `.ply` opens in
  CloudCompare, MeshLab or Blender. Look at a saved map again without the robot:
  `python lidar_map.py --load lidar_maps/map_....npz`.

Map rules (constants at the top of `lidar_map.py`): points 10-60 cm above the floor are obstacles (lower: floor; 10 cm,
not the 15 cm the dog can climb, so a lying person's arm, bags and chair bases count; higher: it walks under, e.g. tables); the path keeps 16 cm from obstacles (half the dog's width) and avoids
coming closer than 35 cm (`--robot-radius`); unmapped areas are allowed but avoided. The floor height is the middle of the
floor layer (printed on the dashboard; override with `--floor`): the Go2's voxel floor is about 3 voxels (15 cm) thick, and
until 2026-12-09 its bottom was used, which turned most of the floor into obstacles (maps of 2026-12-04: 40 % obstacle cells
and no path; the same maps now 22-34 %, paths found). The new dashboard (`go2_dashboard`) has Save map / New map from here /
Clear people in its More menu (`POST /cmd {"op": "save" | "reset" | "clear"}`; reset saves the old map first).
People (2026-12-09): a detection joins the closest person within 0.8 m (`MERGE`); people whose averages drift within 0.8 m
of each other become one (the most-seen keeps the lowest number); detections seen in fewer than 3 frames vanish after 10 s
(`STALE_S`, students walking past); camera-only "ground" ranges beyond 4 m are skipped (`GROUND_MAX`). Loading an old map
applies the same clean-up (the 2026-12-04 maps: 14 people -> 8, 10 -> 7).

If the status line says a topic is "not advertised": the bridge whitelist may hide it (add `'^/point_cloud2$'`, `'^/odom$'`
next to `'^/perception/.*'`), or pass `--cloud-topic` / `--odom-topic` with a name from the printed list.

Zero-code backup for the 3D picture: in Foxglove add a **3D** panel, tick `/point_cloud2` and set its "Decay time" to a
large value (e.g. 600 s): the points pile up into a room scan.

Checked on 2026-12-04 against a fake Go2 (a generated room streamed as `/point_cloud2` + `/odom` + detections through a
Foxglove-protocol server) and with `python lidar_map.py --selftest`.
Run on the Howest lab Go2 (2026-12-04, dog standing still, a few minutes): both commands above build the room map;
via 8766 the detector's messages arrive and a detected person got a planned path; hand-placed people get the shortest
tour around obstacles. Not checked yet: mapping while the dog walks and turns (scan/odom timing, drift), and whether
people land in the right spot (camera FOV 89° and camera height are unverified guesses).
