# go2_nav: Go2 bridge, safety guard, SLAM and Nav2

Owner: Aghasalim Mustafazada. ROS 2 Jazzy, Python.

```
 Nav2 / teleop --/cmd_vel--> safety_guard --/cmd_vel_safe--> go2_bridge --> Go2 (lecturers' SDK, Wi-Fi)
                                 ^ /scan, /estop                 |
                                 |                               +--> /odom, TF odom->base_link, /scan,
 SLAM Toolbox <--/scan, TF-------+                                    /camera/image_raw, /battery
   (map->odom, /map)
```

| Node | What it does |
|---|---|
| `go2_bridge` | Reads the dog through a backend (`fake` or `sdk`), publishes odometry, TF, a 360° `/scan` cut from the 3-D LiDAR cloud (height slice 0.05–0.6 m), camera and battery. Sends `/cmd_vel_safe`. Sends zero if no command for 0.5 s and on shutdown. |
| `safety_guard` | `/cmd_vel` → `/cmd_vel_safe`. Clamps to 0.4 m/s and 0.8 rad/s. Zero on `/estop` (Bool, true = stop), on a command or scan older than 0.5 s. Slows down from 1.0 m and cuts linear speed below 0.55 m in the direction of motion (turning on the spot stays allowed). |

## Run

```bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch go2_nav bringup.launch.py backend:=fake     # fake classroom, no dog needed
ros2 launch go2_nav slam.launch.py                      # map
ros2 launch go2_nav nav2.launch.py                      # navigate (send goals from RViz)
ros2 topic pub --once /estop std_msgs/msg/Bool "{data: true}"   # emergency stop
python3 src/go2_nav/test/test_geometry.py               # self-check, no ROS needed
```

`nav2.launch.py` merges `config/nav2_overrides.yaml` (Go2 footprint 0.78 × 0.38 m, speeds, inflation) into the `nav2_params.yaml` of the installed Nav2.

## Real Go2 (lecturers' driver, checked 3 Dec 2026)

The Go2 runs a ROS 2 driver on the dog itself (namespace `/go2_01`, ROS domain 42, CycloneDDS,
Wi-Fi `Robots Howest Remote`, robot `192.168.137.201`, Foxglove `ws://192.168.137.201:8765`).
So on the real robot we do **not** run `go2_bridge`: `robot.launch.py` runs only the safety guard,
plus SLAM and Nav2 on request.

```
teleop / Nav2 --/go2_01/cmd_vel_in--> safety_guard --/go2_01/cmd_vel--> Go2 driver
                                          ^ /go2_01/scan, /go2_01/estop
go2_01/slam_map -> go2_01/map -> go2_01/odom -> go2_01/base_link   (SLAM publishes the first link)
```

| Driver topic | What we saw (3 Dec, over Wi-Fi to a laptop) |
|---|---|
| `/go2_01/odom`, `/go2_01/imu`, `/go2_01/battery` | about 15 Hz |
| `/go2_01/scan` | LaserScan, 360 beams, 1°, frame `go2_01/base_link`, `range_max` = inf, about 4 Hz |
| `/go2_01/points` | PointCloud2, about 2.5 Hz |
| `/go2_01/camera/image_raw` | no images yet (ask the lecturer) |
| `/go2_01/cmd/sport` | String; `RecoveryStand` makes the dog stand up |

Why the extra names: domain 42 is shared with the rest of the robot fleet, so our input topics
and the SLAM map frame carry the `go2_01` prefix (a stray `/cmd_vel` from another group must not
move our dog). The driver already publishes a static `go2_01/map -> go2_01/odom`, and a frame can
have only one parent, so SLAM publishes `go2_01/slam_map -> go2_01/map` on top.

```bash
export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp   # + CYCLONEDDS_URI on your Wi-Fi interface
ros2 launch go2_nav robot.launch.py slam:=true nav:=true
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/go2_01/cmd_vel_in
ros2 topic pub --once /go2_01/estop std_msgs/msg/Bool "{data: true}"   # emergency stop
```

Rules from the lecturers: publish on `/go2_01/...` only after agreeing with the lecturer, one
driver at a time, remote control in reach, at least 2 m free around the dog, every node sends
zero velocity when it stops.

## Status (1 Dec 2026)

- Done and tested with the fake backend: bridge, safety guard, cloud→scan, unit self-check (all pass). The robot stops 0.53 m before a table at 0.4 m/s and never touches it.
- SLAM and Nav2 configs are written and checked against the Jazzy parameter names, but not yet run (no SLAM Toolbox / Nav2 on the Mac). Run them on the AI server or a Linux laptop.
- `LecturerSdk` in `backends.py` is a TODO: fill in on Fri 4 Dec once we have the lecturers' SDK (pose, cloud in body frame, camera, battery, velocity command, stop).
- To calibrate on the dog: scan height slice, `stop_at` (distance from the LiDAR to the nose), camera offset in `bringup.launch.py`, and the classroom size in `FakeGo2` (placeholder 6 × 8 m).
- macOS note: separate ROS processes do not discover each other with Fast DDS here, and rclpy's MultiThreadedExecutor is very slow on the Mac. Test on Linux, or run the nodes in one process with a SingleThreadedExecutor.
