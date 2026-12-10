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
On an iPad, "Add to Home Screen" gives it full screen. In the Claude app's browser pane: `.claude/launch.json` → `go2-controller`.

The **new dashboard** (`../dashboard`, plan in `docs/DASHBOARD.md`) is served at `/dash/` once built (`cd dashboard; npm run build`):
`http://<LAN IP>:8080/dash/?t=pick-a-word&map=http://<laptop-ip>:8081` (the map comes from `perception/lidar_map.py --port 8081`;
the phone remembers `t` and `map`). Its files need no token; every API call carries `?t=`.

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
| (dashboard) AI status | `GET /autonomy` every 0.5 s | `Robot.autonomy()`: `{mode: auto/paused/manual, decision, since_s, stuck_s, episode_s}`. **Stub**: walks FRONTIER_1..3 and is "stuck" for the last 15 s of every minute |
| (dashboard) AI orders | `POST /autonomy {op}` | `pause`, `resume`, `manual`, `goto_person {id}`, `return_to_entrance`, `explore {x, y}` → `Robot.autonomy_op()`; validated in `parse_autonomy`, bad → 400 |

Robot frame everywhere: x forward, y left (m, m/s), wz counter-clockwise (rad/s).

Safety logic in `Controller` (keep it when rebuilding):
- velocities clamped server-side to `MAX_V` 1.0 m/s, `MAX_W` 1.5 rad/s, whatever the page sends; bad JSON → 400;
- the page sends `/cmd` at 10 Hz only while a thumb is on a stick; **watchdog**: no `/cmd` for 0.5 s while moving
  → zero velocity + `stop` (phone locked, Wi-Fi drop, tab closed);
- while STOP/damp is latched, `tick()` calls `Robot.move(0,0,0)` every 0.1 s (see twist_mux below: this is what
  keeps an autonomous script from moving the dog);
- Ctrl+C on the server sends `stop`;
- AI (`/autonomy`): STOP/damp also **pause the AI**, so "resume" clears the latch but the robot only moves on its own
  after an explicit `resume` order; while STOP is latched only `pause`/`manual` orders are taken; any non-zero `/cmd`
  switches the AI to `manual` (a hand on the stick takes over).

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
| `autonomy()`, `autonomy_op()` | the robot-side SmolVLA runner (not built yet): its last status (mode, current action, seconds without progress) and the orders above. Until then the stub fakes it |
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

`--selftest` passes (clamp, watchdog, STOP and damp latch, resume; since dashboard step 2 also: STOP pauses the AI,
no AI orders while latched, `/cmd` takes over, `parse_autonomy` rejects bad orders). `/dash/` and `/autonomy` checked in the
browser pane with the new dashboard. HTTP checked with curl: token → 403 without it,
clamping, non-finite and unknown actions → 400, `/cmd` refused while stopped, MJPEG and LiDAR endpoints. In a browser
at iPad landscape (1180x820) and phone portrait (375x812): layout, camera and LiDAR panels, STOP → STOPPED + Resume,
a held stick sent `vx=+0.38 vy=-0.13`, then zero on release.
Not tested: real touch on iOS Safari/Android (only emulated mouse/pointer), anything on the robot.
