# Go2 sensor budget baseline — standing, school network

**Date:** 4 December 2026, 12:09 Europe/Brussels (CET, UTC+1)  
**Condition:** robot standing still (no walking, no VLA)  
**Raw log:** [`budget_20261204_1109_standing_school-net.txt`](./budget_20261204_1109_standing_school-net.txt)  
**Script:** [`scripts/measure_budget.sh`](../../scripts/measure_budget.sh)

## Setup

| Item | Value |
|------|--------|
| Robot | Unitree Go2 Air |
| Driver | Lecturers' ROS 2 driver (`go2_driver_node`, namespace `/go2_01`) |
| Middleware | CycloneDDS, `ROS_DOMAIN_ID=42` |
| Laptop | MSI (RTX 4060), WSL2 mirrored networking, native Docker on the host network |
| Network | School Wi-Fi (`10.32.0.0/16`) |
| Laptop IP | `10.32.3.21` |
| Robot IP | `10.32.1.59` |
| Battery | 64% (`0.64`), 29.0 V (`29.0216 V`) |
| Motion | Standing still |

Timestamp in the raw log is `Fri Dec  4 11:09:48 UTC 2026`, which is 12:09 in Europe/Brussels.

## Method

The script `scripts/measure_budget.sh` was run inside the ROS 2 Jazzy container (`ros2-jazzy-42-go2demo-shell-node`). For each topic it recorded, in sequence:

- `ros2 topic hz <topic> --window 100` (12 s timeout)
- `ros2 topic delay <topic>` (8 s timeout)
- `ros2 topic bw <topic>` (8 s timeout)

Battery was read once with `ros2 topic echo --once /go2_01/battery`. The default `ros2` CLI QoS (reliable) was used; no QoS flags were passed.

Foxglove figures come from the WebSocket bridge on the robot (`ws://10.32.1.59:8765`), observed in the Foxglove UI at roughly the same time as this sitting, not from the script.

## Results (DDS / `ros2` CLI)

| Topic | Average rate | Inter-message gap | Average delay | Bandwidth | Notes |
|-------|-------------|-------------------|---------------|-----------|-------|
| `/go2_01/scan` | 7.276 Hz | 0.032–0.225 s (sd 0.02682 s, window 81) | 0.955 s | 11.01 KB/s (50 msgs) | |
| `/go2_01/points` | 7.142 Hz | 0.085–0.253 s (sd 0.02441 s, window 64) | 0.897 s | 3.87 MB/s (48 msgs) | Dominant Wi-Fi load |
| `/go2_01/imu` | 18.821 Hz | 0.007–0.099 s (sd 0.02376 s, window 100) | 0.766 s | 6.27 KB/s (100 msgs) | |
| `/go2_01/odom` | 17.690 Hz | 0.000–0.143 s (sd 0.02816 s, window 100) | 0.717 s | 13.05 KB/s (100 msgs) | |
| `/go2_01/joint_states` | 18.806 Hz | 0.000–0.139 s (sd 0.02459 s, window 100) | 0.606 s | 7.06 KB/s (100 msgs) | |
| `/go2_01/camera/image_raw` | — | — | — | — | No messages received within the timeout |
| `/go2_01/camera/video/h264` | — | — | — | — | No messages received within the timeout |

Values are copied from the raw log. Rounded forms of the same figures are scan 7.28 Hz (sd 0.027 s, 11.0 KB/s), points 7.14 Hz, imu 18.82 Hz, odom 17.69 Hz, and joint_states 18.81 Hz.

## Foxglove (WebSocket bridge), roughly the same sitting

| Topic | Displayed rate |
|-------|----------------|
| `camera/video/h264` | 26.64 Hz |
| `camera_info` | 18.12 Hz |
| `imu` | 28.91 Hz |
| `scan` | 10.73 Hz |
| `audio` | 50.78 Hz |
| `diagnostics` | 1.55 Hz |

These numbers were read from the Foxglove UI, not from `ros2 topic hz`. They are not a formal second budget run.

## Interpretation

These points are hypotheses to verify, not conclusions.

1. **DDS rates over Wi-Fi are lower than Foxglove's** for topics measured both ways (scan 7.276 Hz vs 10.73 Hz; imu 18.821 Hz vs 28.91 Hz). Possible causes: Wi-Fi / DDS overhead on the laptop subscription, the measurement window, or Foxglove sampling the stream on the robot itself (the bridge runs on the robot). Needs a repeated measurement and a comparison of where each subscriber lives.

2. **The ~0.6–0.95 s `ros2 topic delay` is likely dominated by clock offset** between the robot and the laptop. There was no time sync step (chrony/NTP) before this run, so this should not be treated as true end-to-end latency. Next step: check clock offset, or measure round-trip with a method that does not depend on unsynchronised clocks.

3. **Camera topics were silent on the default CLI**, even though Foxglove showed `/camera/video/h264` at 26.64 Hz. Follow-up below points to a QoS mismatch (publishers are BEST_EFFORT; the CLI defaults to RELIABLE).

4. **`/go2_01/points` at 3.87 MB/s** is the main bandwidth item in this budget and is relevant to Wi-Fi capacity when recording or running the stack over the school network.

## Implication for the 2 Hz VLA target

The LiDAR, IMU, odometry and joint-state rates measured over DDS are all well above 2 Hz, so those sensors leave headroom for a 2 Hz VLA loop. The camera rate over DDS is **not yet confirmed** (no CLI samples in this run). Confirm camera receive rate with a BEST_EFFORT subscription before claiming the full sensor budget.

## Follow-up check (same session, read-only)

Run inside the same container after the baseline, without stopping it or commanding the robot.

`ros2 topic hz --qos-reliability` is **not available** on this Jazzy CLI (`ros2 topic hz -h` has no such flag), so the camera rate was not re-measured that way.

`ros2 topic info -v` on the camera topics:

| Topic | Type | Publisher | QoS | Subscriptions |
|-------|------|-----------|-----|----------------|
| `/go2_01/camera/image_raw` | `sensor_msgs/msg/Image` | `go2_driver_node` (`/go2_01`) | Reliability **BEST_EFFORT**, History KEEP_LAST (1), Durability VOLATILE | 0 |
| `/go2_01/camera/video/h264` | `foxglove_msgs/msg/CompressedVideo` | `go2_driver_node` (`/go2_01`) | Reliability **BEST_EFFORT**, History KEEP_LAST (1), Durability VOLATILE | 1: `foxglove_bridge` (BEST_EFFORT, KEEP_LAST 1, VOLATILE) |

This matches the idea that the default `ros2 topic hz` / `bw` / `delay` clients did not see camera frames because they subscribe RELIABLE, while the driver publishes BEST_EFFORT. Foxglove sees `h264` because `foxglove_bridge` already subscribes BEST_EFFORT. A later measurement should use a BEST_EFFORT subscriber (custom Python or another CLI that exposes QoS) to record the camera rate over DDS.

## Camera rate from the recorded bags (4 December)

The camera was not measured by the script above (BEST_EFFORT QoS). The 23 MCAP bags recorded the same day with `ros2 bag record` do contain `/go2_01/camera/video/h264`:

| Item | Value |
|------|-------|
| Resolution | 1280 x 720 (H.264) |
| Frames received on the laptop | 13.3 Hz median over 23 bags (13.0 to 13.5) |
| Longest gap between frames | 0.52 s median per bag, 1.36 s worst |

So over Wi-Fi the laptop gets about half the 26.64 Hz Foxglove shows on the robot. That is still well above the 2 Hz VLA target, but gaps over 1 s happen, so the policy loop must handle a stale frame.

## Next measurements

- Walking condition (same script, robot moving)
- VLA running condition
- The 20 evaluation trials

Also useful: time sync (chrony/NTP or a round-trip latency check), and a BEST_EFFORT camera rate over DDS.
