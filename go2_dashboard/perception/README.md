# Live person detection on the Go2, viewed in Foxglove

> This folder only has the LiDAR map stub. The detector files below (`yolo_person_node.py`, `run_detector.sh`, models)
> live in `../../go2_laptop_test/perception/`; its README there is the current one and documents the `persons_json` format.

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

The top-left text on the image shows: number of people, detector fps, inference time, cpu/cuda.
The node also logs every 5 s: camera fps in, detector fps, inference ms and frame-to-publish latency.

Models: any Ultralytics file. Both models here detect one class, "person", with 17 keypoints; the posture
(`lying / sitting / standing`) comes from `posture_clf.npz` (a tiny classifier on the keypoints) and is shown
with a `?` (for example `lying? 0.81`). Keep `posture_clf.npz` next to `yolo_posture.py`.
`person?` means "a person, posture unknown": sitting vs standing is only called when a knee or ankle is visible and the
classifier is at least 60% sure. A lying call is never turned into `person`.

## Which model to use today

`models/best.pt` is the fine-tuned `full_lr1e-3` (person_sweep winner, 2026-12-04): on real webcam video it found
the person in 96-99% of dark/smoke/blur frames (stock 67-91%) and called lying right 90-93%. Use it.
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
| `yolo_posture.py` + `posture_clf.npz` | posture from keypoints (used by both the node and the laptop viewer) |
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
a 2D top-view map with the shortest tour from the start point to every person, and a 3D view of the LiDAR points.
It only listens; it does not move the dog.

What it reads (go2_ros2_sdk names, it picks them automatically and prints what it found):

| Topic | Used for |
|---|---|
| `/point_cloud2` (PointCloud2, already in the `odom` frame) | the map: every cloud is merged into 5 cm voxels |
| `/odom` (Odometry) | robot pose; **where the dog is when the script connects = the start point** |
| `/perception/persons_json` (from `yolo_person_node.py`) | people on the map: direction from the camera box, distance from the LiDAR points in that direction |

```bash
# laptop, same venv as laptop_yolo_viewer.py (needs numpy, websockets, rosbags)
python lidar_map.py --url ws://ROBOT:8765
# open http://localhost:8080   (iPad on the same Wi-Fi: http://<laptop-ip>:8080)
```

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

The new rescuer dashboard (`dashboard/`, `docs/DASHBOARD.md`) reads this script's `/state` too (CORS is open for that).
When it runs on the same machine as `controller/server.py`, give it another port: `python lidar_map.py --url ws://ROBOT:8765 --port 8081`,
then open the dashboard with `?map=http://<laptop-ip>:8081` once (the phone remembers it).
`python lidar_map.py --demo --port 8081` serves two fake rooms with two people (a third one after 30 s), no robot needed.

Map rules (constants at the top of `lidar_map.py`): points 15-60 cm above the floor are obstacles (lower: the dog
steps over; higher: it walks under, e.g. tables); the path keeps 16 cm from obstacles (half the dog's width) and avoids
coming closer than 35 cm (`--robot-radius`); unmapped areas are allowed but avoided. The floor height is estimated from
the lowest points (printed on the dashboard; override with `--floor`).

If the status line says a topic is "not advertised": the bridge whitelist may hide it (add `'^/point_cloud2$'`, `'^/odom$'`
next to `'^/perception/.*'`), or pass `--cloud-topic` / `--odom-topic` with a name from the printed list.

Zero-code backup for the 3D picture: in Foxglove add a **3D** panel, tick `/point_cloud2` and set its "Decay time" to a
large value (e.g. 600 s): the points pile up into a room scan.

Checked on 2026-12-04 against a fake Go2 (a generated room streamed as `/point_cloud2` + `/odom` + detections through a
Foxglove-protocol server) and with `python lidar_map.py --selftest`. Not yet run on the real robot: the camera FOV (89°)
and camera height are unverified guesses, so detected people may be placed a bit off; odometry drifts over long walks.
