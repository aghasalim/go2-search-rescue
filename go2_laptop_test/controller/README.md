# Go2 phone/iPad controller (skeleton)

A web page you open on a phone or iPad on the same Wi-Fi. It drives the dog with two thumb sticks, stops it at
any time, changes posture, and shows the camera and a top-down LiDAR view. `server.py` serves the page and does the
safety logic. **The robot side is a stub**: the `Robot` class in `server.py` only prints commands and fakes the camera
and LiDAR. Wiring it to the real Go2 is the next step (see "Wiring the robot" below).

| File | What |
|---|---|
| `index.html` | the whole UI (no build step, no libraries). Landscape iPad: sticks left/right, camera over LiDAR in the middle. Portrait phone: video on top, sticks at the bottom |
| `server.py` | stdlib-only HTTP server: `Robot` (stub, wire this), `Controller` (clamps, STOP latch, watchdog), HTTP API. `--selftest` checks the safety logic |

## Run it

```bash
python3 controller/server.py --token pick-a-word        # robot container, WSL or laptop; prints the URL to open
python3 controller/server.py --selftest
```
Open the printed `http://<LAN IP>:8080/?t=pick-a-word` on the phone. Without `--token`, anyone on the Wi-Fi can drive the dog.
**Real robot from the Mac (Docker, nothing on the robot):** `bash controller/run_on_laptop.sh` runs `server.py --ros`
(`RosRobot`: Twist on `/go2_01/cmd_vel`, sport strings on `/go2_01/cmd/sport`, camera from `camera/video/h264` or the
detector's `perception/annotated/compressed`, `scan`, `battery`, the detector's `perception/persons_json` for the AI) and
prints the URL; the access word is kept in `../.access_word`, so phones stay signed in.
On an iPad, "Add to Home Screen" gives it full screen.

**AI pilot** (`pilot.py`, run inside `server.py`; `--no-ai` leaves it out). `GET /autonomy` (mode auto/paused/manual,
decision, stuck_s; 404 without the AI), `POST /autonomy {op}`: pause, resume, manual, goto_person (id), return_to_entrance,
explore (x, y). `POST /ai/vla {vx, vy, wz}`: SmolVLA's search move (`../ai/smolvla_driver.py`); `GET /frame.jpg`: raw camera.
The map laptop (`lidar_map.py`, `MAP_URL`, default http://127.0.0.1:8081) is passed on at `/map/...` behind the same token.
Rules, checked by `--selftest`: the AI waits for Resume AI; STOP, posture buttons and Pause AI pause it; a hand move takes
over (manual); its moves are dropped unless the mode is auto and STOP is not latched; the watchdog also stops a silent AI.
Try it without a robot: `STUB_PERSON=lying python3 controller/server.py` + `python3 ../go2_dashboard/perception/lidar_map.py --demo --port 8081` (the demo map has a robot position). In the Claude app's browser pane: `.claude/launch.json` → `go2-controller`.

## What the page does

| Control | Sends | Notes |
|---|---|---|
| left stick | `POST /cmd {vx, vy, wz}` | up/down = forward/back, left/right = strafe. Max speed slider 0.1-1.0 m/s |
| right stick (horizontal) | same `/cmd` | turn, 1.0 rad/s at full deflection (`TURN` in index.html) |
| **STOP** (also Space / Esc) | `POST /action {name:"stop"}` | stops at once and **latches**: driving is refused until **Resume driving** |
| Hold 1 s: motors off | `action damp` | motors go limp. **A standing dog drops.** Latches like STOP |
| Stand up / Lie down / Get up after fall / Sit / Hello | `action stand_up / lie_down / recovery / sit / hello` | |
| header | `GET /state` every 0.5 s | green dot = page↔server link, LIVE/STOPPED, `robot:` text from `Robot.state()` |
| camera panel | `GET /camera.mjpg` | MJPEG stream of `Robot.camera_jpeg()` |
| LiDAR panel | `GET /lidar` every 0.2 s | `Robot.lidar_xy()` points, robot in the middle facing up, rings every 1 m, Go2 body to scale; "nearest X m" turns orange < 1 m, red < 0.5 m |

Robot frame everywhere: x forward, y left (m, m/s), wz counter-clockwise (rad/s).

Safety logic in `Controller` (keep it when rebuilding):
- velocities clamped server-side to `MAX_V` 1.0 m/s, `MAX_W` 1.5 rad/s, whatever the page sends; bad JSON → 400;
- the page sends `/cmd` at 10 Hz only while a thumb is on a stick; **watchdog**: no `/cmd` for 0.5 s while moving
  → zero velocity + `stop` (phone locked, Wi-Fi drop, tab closed);
- while STOP/damp is latched, `tick()` calls `Robot.move(0,0,0)` every 0.1 s (see twist_mux below: this is what
  keeps an autonomous script from moving the dog);
- Ctrl+C on the server sends `stop`.

## Wiring the robot (replace the `Robot` stub)

Checked in the go2_ros2_sdk source (github.com/abizovnuralem/go2_ros2_sdk, commit b440609, 2026-07-14), not on the robot.
Simplest shape: `rclpy.init()`, make a node in `Robot.__init__`, `threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()`,
keep the HTTP server in the main thread. Run it in the driver's container (like `perception/run_detector.sh`).

| `Robot` method | Real Go2 call |
|---|---|
| `move(vx, vy, wz)` | publish `geometry_msgs/Twist` (`linear.x=vx, linear.y=vy, angular.z=wz`) on **`/cmd_vel_joy`**. The SDK's `twist_mux` (`config/twist_mux.yaml`, started with `teleop:=true`, the default) forwards `cmd_vel_joy` (priority 10, timeout 0.5 s) over `cmd_vel` (priority 5, autonomy/nav2) to `cmd_vel_out`, which the driver reads. So the phone always beats a script on `/cmd_vel`. If twist_mux is not running, publish on `cmd_vel_out` (you lose that override) |
| (same) | **The driver ignores all-zero Twists** (`robot_control_service.handle_cmd_vel`), so zero does not stop the dog: when the velocity goes to zero, also send `StopMove` once (below) |
| `action(name)` | `go2_interfaces/msg/WebRtcReq` on `/webrtc_req`: `id=0`, `topic="rt/api/sport/request"`, `api_id` below, `parameter=""`, `priority=0` |
| `camera_jpeg()` | newest `sensor_msgs/CompressedImage.data` from `/perception/annotated/compressed` (detector output, already JPEG, with boxes and posture) or the raw `/camera/image_raw` (`sensor_msgs/Image`, best-effort QoS) through `cv2.imencode('.jpg', ...)` |
| `lidar_xy()` | `sensor_msgs/PointCloud2` on `/point_cloud2` (driver in WebRTC mode) or `/utlidar/cloud` (CycloneDDS mode), best-effort QoS. Being built in the "LiDAR room mapping" session: transform to the robot frame (check `frame_id`), keep a height band (about 0.05-0.6 m above the floor), drop points inside the body (0.70 x 0.31 m), downsample to ≤ 2000 points |
| `state()` | `link`: "ok" / "no driver" (e.g. no `/go2_states` for 2 s). `posture`: from `/go2_states` (`go2_interfaces/Go2State`, field `mode`; it also has `range_obstacle[4]`, the dog's own obstacle distances, worth showing). `battery`: not in Go2State; `LowState.bms_state` in CycloneDDS mode, else leave `None` |

Sport `api_id`s (`go2_robot_sdk/domain/constants/robot_commands.py`):

| action | api_id | |
|---|---|---|
| `stop` | StopMove 1003 | stop walking, stay standing |
| `damp` | Damp 1001 | motors limp (software kill). The Go2 has no power-off command; the battery button is the real off |
| `stand_up` | StandUp 1004, **then** BalanceStand 1002 | the driver's own stand-up sends both; walking only works in BalanceStand |
| `lie_down` | StandDown 1005 | |
| `recovery` | RecoveryStand 1006 | get up after a fall or from lying/damped |
| `sit` | Sit 1009 (RiseSit 1010 to get up) | |
| `hello` | Hello 1016 | |

Worth adding later: the Go2's built-in obstacle avoidance (`rt/api/obstacles_avoid/request`, see
`robot_control_service.set_obstacle_avoidance`) as a toggle; it needs moves sent through that API instead of cmd_vel.

## Tested (2026-12-04, stub robot only)

`--selftest` passes (clamp, watchdog, STOP and damp latch, resume). HTTP checked with curl: token → 403 without it,
clamping, non-finite and unknown actions → 400, `/cmd` refused while stopped, MJPEG and LiDAR endpoints. In a browser
at iPad landscape (1180x820) and phone portrait (375x812): layout, camera and LiDAR panels, STOP → STOPPED + Resume,
a held stick sent `vx=+0.38 vy=-0.13`, then zero on release.
Not tested: real touch on iOS Safari/Android (only emulated mouse/pointer), anything on the robot.
`RosRobot` (2026-12-04): offline in ROS domain 99 with fake robot topics: sticks → `cmd_vel`, release → zero + `StopMove`,
stand_up → `StandUp`, `BalanceStand`, watchdog, STOP latch, Ctrl+C → stop, exit 0. Not tested on the real Go2; the
`cmd/sport` names are guessed from go2_ros2_sdk: check `/go2_01/vendor/responses` after the first button press.
