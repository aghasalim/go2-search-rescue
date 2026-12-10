# Go2 Search & Rescue Mapping

![A legged robot finds a person under debris; overlay with map, path and camera-language-action pipeline](docs/banner.jpg)

*Illustration, AI-generated (not a photo of our robot or test site).*

HOWEST Edge-AI & Robotics (Fall 2026). A Unitree Go2 Air searches an unknown classroom, finds a person lying on the floor, and shows a rescuer a live map with obstacles and a walkable path to each person.

**Deadline: 18 December 2026** (demo to the lecturers). Lecturers: Paula Acuna and Arne Bauwens. Team: Aghasalim Mustafazada, Rafael Aldaz, Pawel Zlotkowski.

<img src="docs/go2_in_the_lab.jpg" alt="The Unitree Go2 standing in the lab" height="260"> <img src="docs/go2_with_remote.jpg" alt="A Go2 on the floor with its remote control held in front" height="260"> <img src="docs/go2_remote_clip.gif" alt="Short clip: a Go2 moved with its remote control" height="260">

*Photos: the Go2 in the lab, and a Go2 with its remote control. Clip (4 s, 4 December 2026, [MP4](docs/go2_remote_clip.mp4)): a Go2 moved by hand with the remote; this is not the search mission yet.*

## Mission (MVP)

1. The rescuer places the Go2 at the classroom door and starts the mission from the dashboard.
2. A small VLA picks the next place to search (from a small set of discrete actions). Nav2 walks the robot there safely, and the LiDAR keeps building the map.
3. When the camera sees a person lying down, a marker is placed on the map.
4. A planner draws a path a person can walk from the door to each marker.
5. The dashboard shows the map, markers and paths live, plus latency, control rate, energy and task progress. The robot returns to the door when the room is covered or after 5 minutes.

Out of scope: real disaster conditions, outdoor use, medical triage, and any learned walking gait.

## Dashboard

![The dashboard: camera view of the Go2 on the left, LiDAR map with the people found and the path to them on the right, stop button below](docs/dashboard.png)

*The dashboard in the lab (10 December 2026): live camera, the LiDAR map with the searched floor in green, the people found and the path to the one lying down.*

Anyone in the team can open the newest dashboard after a `git pull`, on macOS, Linux or Windows (in WSL). It only needs Docker:

```bash
bash go2_dashboard/run_on_laptop.sh demo   # no robot: stub robot + demo map, then open http://localhost:8080/dash/?t=demo
bash go2_dashboard/run_on_laptop.sh        # on the robot's Wi-Fi: detector + controller + LiDAR map, open the DASHBOARD link it prints
```

It rebuilds the dashboard by itself after a pull that changed it. With the robot, Docker Desktop needs **Enable host networking**
(Settings › Resources › Network); Windows, step by step: [go2_dashboard/WINDOWS.md](go2_dashboard/WINDOWS.md); details: [go2_dashboard/README.md](go2_dashboard/README.md), sections 3 and 4.

## Model optimization: every step against the baseline

![Latency of one SmolVLA action chunk after each optimization step, on the server GPU and on the MacBook M4](results/smolvla/optimization_steps.png)

The baseline is our fine-tuned SmolVLA (`smolvla_go2_scan_v1`) in fp32 with 10 flow-matching steps. Each row keeps the
steps above it and is measured on the same 184 held-out frames (server GPU):

| Step | Latency per chunk | Chunks per second | Model size | Turn direction correct | Error wz (rad/s) |
|---|---|---|---|---|---|
| fp32 baseline | 161.9 ms | 6.2 | 1800 MB | 96% | 0.239 |
| + bf16 weights (quantization) | 126.2 ms | 7.9 | 900 MB | 96% | 0.240 |
| + 3 flow-matching steps instead of 10 | 57.7 ms | 17.3 | 1800 MB | 99% | 0.226 |
| + CUDA graphs (compiled) | 21.1 ms | 47.4 | 1800 MB | 99% | 0.225 |
| + TensorRT bf16 engine | 11.9 ms | 84.0 | 893 MB | 99% | 0.225 |
| + distillation to 2 of 16 layers | 5.9 ms | 169.5 | 442 MB | 95% | 0.245 |

The two 1800 MB rows after bf16 were measured with the fp32 weights cast to bf16 on the fly, so the stored file is
still 1800 MB; the TensorRT engines store bf16 weights.

- **27× faster and a quarter of the size** on the server GPU, with the turn direction still right in 95% of the frames.
- **On the MacBook M4 that drives the dog:** 272 ms → 101 ms per chunk (2.7× faster, 453 MB). TensorRT and CUDA graphs
  do not exist there and half precision alone gives no speed; fewer flow steps and fewer layers do.
- **Tried and dropped:** int8 and int4 weights, an int8 TensorRT engine, pruning (30%, 50%, 2:4) and 1 flow step: slower,
  less accurate, or both.

Full report with every measurement, the dropped steps and the test of the small model in the simulator:
[`results/smolvla/optimization_report.md`](results/smolvla/optimization_report.md).

## ROS 2 integration: TF tree

![TF tree of the real Go2 with a description per frame](results/ros_graph/real_go2_recording_4_dec/tf_explained.png)

Read from a recording of the real Go2 (4 December 2026). `odom → base_link` is the dog's position (18.8 times a second, from
its odometry); the LiDAR, IMU and camera are fixed to the body; the leg joints move. Complete tree with all 32 transforms,
the explanation, the node graph and the topic list: [`results/ros_graph/`](results/ros_graph/README.md).

## Team

| Person | Role |
| --- | --- |
| Aghasalim Mustafazada | Go2 driver, ROS 2, SLAM, Nav2, safety |
| Rafael Aldaz | Demonstrations and data, person detector and fusion, VLA fine-tuning |
| Pawel Zlotkowski | Orin setup, optimisation, TensorRT, planner, dashboard, benchmarks |

## Status (1 December 2026)

- The robot is a **Unitree Go2 Air** (not the EDU/student version). It has no onboard Jetson. We will use the **lecturers' SDK** over Wi-Fi for camera, LiDAR, odometry, battery and velocity commands.
- The school **Jetson Orin Nano is not available**. Inference plan: the school AI server via **Kubeflow**, capped to about **8 GB** to emulate the Orin, with Rafael's **RTX 4060** laptop as fallback. Benchmarks will be labelled as server/laptop emulation, not real Orin numbers.
- Pawel is working on a **simulation** so we can iterate when the physical dog is not booked.
- Robot session reserved for **Friday 4 December**. Goal that day: plumbing + demonstration recordings, not a working VLA.

## Status (4 December 2026)

- **Kubeflow is ready.** Shared workspace "Go2 robotics" (namespace `shared-go2`, notebook `go2-vla-gpu`) until 18 December 23:59: one H200 MIG slice (1g.18gb, 18 GB), 20 GB storage, PyTorch 2.12 with CUDA 13 and LeRobot 0.7. TensorRT is not installed yet. The notebook is reached through the browser only, not from the robot network.
- **SmolVLA zero-shot baseline** on that slice: 450M parameters, 135 ms median / 139 ms p90 for one 50-step action chunk (fp32, batch 1), 1.0 GB peak GPU memory. See [`results/smolvla/`](results/smolvla/pretrained_smolvla_speed.txt) and [`scripts/smolvla_probe.py`](scripts/smolvla_probe.py).
- **First 23 recordings (4 December, about 18 minutes)** have camera, scan, IMU, joints, battery and TF, but **no `cmd_vel` or joystick**: the robot was driven from the lecturers' dashboard, so there are no action labels. Odometry pose jumps and twist is always 0. New demonstrations must be recorded with [`scripts/record_run.sh`](scripts/record_run.sh), driving through teleop or the safety guard.
- **Dataset converter** [`scripts/mcap_to_lerobot.py`](scripts/mcap_to_lerobot.py) turns bags into a LeRobot dataset at 10 Hz for SmolVLA. Tested on all 23 bags (10,522 frames) with zero actions, and a short SmolVLA training run on the result works (about 0.15 s per step at batch 8, 2.4 GB GPU).

## Status (5 December 2026)

- **Optimization steps measured** for both SmolVLA models (bf16, fewer flow-matching steps, int8/int4 weights, pruning,
  torch.compile, CUDA graphs) against the fp32 baseline: [`results/smolvla/optimization_report.md`](results/smolvla/optimization_report.md).
  Fastest without accuracy loss: 3 flow steps + CUDA graphs, 162 → 21 ms per chunk (`scan_v1`), 218 → 28 ms (`v0_89`).
- **ROS 2 graph capture** for the report (nodes, topics with rates, node graph, TF tree):
  [`scripts/ros_graph.py`](scripts/ros_graph.py), fake-dog capture in [`results/ros_graph/`](results/ros_graph/README.md).
  The robot capture is still to do on the next session.

## Status (6 December 2026)

- **Distillation:** an 8-layer student of `scan_v1` (first 8 of 16 VLM and expert layers, 322M parameters) retrained for
  3000 steps reaches the teacher's accuracy at 14.5 ms per chunk (teacher 20.7 ms, both with 3 flow steps + CUDA graphs).
  Training on the teacher's actions was not better than training on the labels alone on our data:
  [`results/smolvla/optimization_report.md`](results/smolvla/optimization_report.md#3-distillation-of-smolvla_go2_scan_v1-6-december-2026),
  script [`scripts/distill_smolvla.py`](scripts/distill_smolvla.py).

## Status (7 December 2026)

- **Export (step 6), ONNX and TensorRT:** [`scripts/export_trt.py`](scripts/export_trt.py), results in
  [`results/smolvla/optimization_report.md`](results/smolvla/optimization_report.md#4-onnx-and-tensorrt-7-december-2026).
  SmolVLA `scan_v1` as a TensorRT bf16 engine: 96 → 12 ms per chunk (fp32 engine 22 ms), same accuracy. The person
  detector as a TensorRT fp16 engine: 3.5 → 1.3 ms, same detections. The 2-layer student as a bf16 engine: 5.9 ms per chunk, about 8 ms
  with preprocessing. int8 was slower than bf16 and less accurate.
- **Smaller students:** 4- and 2-layer students of `scan_v1` keep most of the accuracy (MAE wz 0.245 vs 0.225 for the
  teacher) at 11.4 and 9.9 ms per chunk (teacher 20.7 ms).

## Models

- **SmolVLA** (~450M), **fine-tuned** on our own teleoperated search runs — not zero-shot. Off-the-shelf SmolVLA was trained on robot-arm data and does not know the Go2 or our search actions.
- **Zero-shot SmolVLM baseline**: prompt the camera image and a numbered map, and ask it to answer with a frontier/action. Honest baseline before fine-tuning.
- **Optional comparison**: [VLA-Adapter](https://vla-adapter.github.io/) (~0.5B). Also arm-trained, so it would still need fine-tuning for our actions if we have time.

## Evaluation framework (7 steps)

The lecturers asked us to follow this framework and to be honest about the two-week limit.

1. **Budget** — control rate and p99 latency for this task.
2. **Policy class** — why SmolVLA (and the baselines above) fit this hardware and task.
3. **Chunking** — chunk length, sync vs async, how many actions per chunk, and what that means for a discrete goal-picker rather than a continuously streaming arm policy.
4. **Vision** — camera resolution, number of cameras, tokens, and our assumptions.
5. **Backbone** — techniques such as pruning, INT8 or layer skipping may be *discussed*, but we use the model as-is and do not apply them in this pass.
6. **Export** — convert the final model to ONNX, then TensorRT.
7. **Measure** — over **at least 20 trials per condition** (the original proposal said 10; this is updated): task success, Hz, p99 latency, smoothness, energy per episode, plus hardware, power mode, precision and software versions. Report honest numbers against our targets, how far we are, and what we would change with more time.

Model latency, frequency and memory can be measured on the server or in simulation; robot-in-the-loop numbers will be labelled separately.

## License

Our own code and documentation: [MIT](LICENSE).

Not covered by the MIT license:

- The YOLO11 person-detector weights in this repository (the stock `yolo11n-pose.pt` and the ones fine-tuned from it,
  `*.pt`) come from [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) and are under Ultralytics'
  AGPL-3.0 license.
- [SmolVLA and LeRobot](https://github.com/huggingface/lerobot) (Hugging Face) are Apache-2.0.
