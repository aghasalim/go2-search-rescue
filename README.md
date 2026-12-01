# Go2 Search & Rescue Mapping

HOWEST Edge-AI & Robotics (Fall 2026). A Unitree Go2 Air searches an unknown classroom, finds a person lying on the floor, and shows a rescuer a live map with obstacles and a walkable path to each person.

**Deadline: 18 December 2026** (demo to the lecturers). Lecturers: Paula Acuna and Arne Bauwens. Team: Aghasalim Mustafazada, Rafael Aldaz, Pawel Zlotkowski.

## Mission (MVP)

1. The rescuer places the Go2 at the classroom door and starts the mission from the dashboard.
2. A small VLA picks the next place to search (from a small set of discrete actions). Nav2 walks the robot there safely, and the LiDAR keeps building the map.
3. When the camera sees a person lying down, a marker is placed on the map.
4. A planner draws a path a person can walk from the door to each marker.
5. The dashboard shows the map, markers and paths live, plus latency, control rate, energy and task progress. The robot returns to the door when the room is covered or after 5 minutes.

Out of scope: real disaster conditions, outdoor use, medical triage, and any learned walking gait.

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
