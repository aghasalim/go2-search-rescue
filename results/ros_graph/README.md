# ROS 2 graph, topics and TF tree (deliverable 4)

Captured with [`scripts/ros_graph.py`](../../scripts/ros_graph.py) while the stack runs. It only listens (never publishes)
and writes per capture: `nodes.txt`, `topics.md` (type, publishers, subscribers, measured rate),
`graph.dot/.png` (node graph like rqt_graph, `/rosout` and `/parameter_events` hidden) and `tf.dot/.png`.

| Capture | Setup | Nodes | Topics |
|---|---|---|---|
| [`fake_dog_slam/`](fake_dog_slam/) | Mac, `bringup.launch.py backend:=fake` + `slam.launch.py`, private domain 77 | 4 | 17 |
| [`real_go2_recording_4_dec/`](real_go2_recording_4_dec/) | TF tree of the real Go2 (`go2_01`), from the recording `runs/20261204_132149_room_a_setup1` (34 s, `/tf` + `/tf_static`), drawn with [`scripts/bag_tf.py`](../../scripts/bag_tf.py): 32 transforms, see [`tf.md`](real_go2_recording_4_dec/tf.md) | - | - |
| `robot_demo/` | **still to do**: real Go2 with the full demo stack | | |

## The TF tree in words (real Go2, `real_go2_recording_4_dec/`)

**What TF is:** every part of the robot (body, camera, LiDAR, each leg) has its own coordinate frame. TF is the ROS 2
system that keeps track of where each frame is relative to its parent, as a tree. With it a node can ask "where is the
person the camera saw, in the map?" and ROS answers by walking along the arrows of the tree.

![TF tree of the real Go2, with a description per frame](real_go2_recording_4_dec/tf_explained.png)

How to read it:

1. Start at the top. `map` is the room and `odom` is where the dog started.
2. The thick red arrow `odom → base_link` is the important one: it is the dog's position, updated 18.8 times a second
   from its odometry. The LiDAR map and the pilot use this as "where is the robot".
3. Under `base_link` (the body) hang the sensors with fixed arrows: they are screwed to the body, so their position
   never changes.
4. The legs move (red): 3 joints per leg, 12.5 times a second.

Files in [`real_go2_recording_4_dec/`](real_go2_recording_4_dec/):

| File | What it is |
|---|---|
| `tf_explained.png` | The picture above: the tree with a description per frame, one leg drawn. For the report and the slides. |
| `tf_explained.dot` | The text source of that picture (Graphviz). |
| `tf.png` | The complete tree exactly as recorded, all 32 transforms with their ROS names (below). This is the proof. |
| `tf.dot` | The text source of `tf.png`, written by the script. |
| `tf.md` | The same 32 transforms as a table: parent, child, fixed or moving, rate. |

The complete tree as recorded (`tf_explained.png` leaves out the three other legs and the small fixed parts
`Head_lower`, `*_calflower`, `*_calflower1`):

![TF tree of the real Go2](real_go2_recording_4_dec/tf.png)

Every frame of the dog carries the robot's namespace (`go2_01/...`), so several robots can share one ROS domain.

| Frames | Kind | What it is |
|---|---|---|
| `map` → `odom` | static | The world frame. On the dog `map` and `odom` are tied together with a fixed transform; with our SLAM running (`slam.launch.py`, capture `fake_dog_slam/`) this transform is dynamic instead: SLAM moves it to correct the odometry drift. |
| `odom` → `base_link` | dynamic, 18.8 Hz | Where the body is, from the dog's own odometry. This is the transform the pilot and the map use as the robot's position. `/go2_01/odom` carries the same pose (frame `go2_01/odom`, child `go2_01/base_link`). |
| `base_link` → `base_footprint` | static | The body centre projected on the floor. |
| `base_link` → `FL/FR/RL/RR_hip` → `_thigh` → `_calf` | dynamic, 12.5 Hz | The 12 leg joints (3 per leg), from `/go2_01/joint_states`. |
| `_calf` → `_foot`, `_calflower`, `_calflower1` | static | Fixed parts of each lower leg. |
| `base_link` → `Head_upper` → `front_camera` | static | Where the front camera sits. `/go2_01/camera/camera_info` is in `go2_01/front_camera`. |
| `base_link` → `imu` | static | The IMU's mount. The dog publishes `/go2_01/imu` already turned into `base_link`. |
| `base_link` → `radar` | static | The LiDAR's mount. The 2D scan `/go2_01/scan` is published in `base_link`, so it needs no extra transform. |

Rates are counted over the 34 s recording. What to read from the tree: one unbroken chain `map → odom → base_link → sensor`,
so any sensor reading can be placed in the map, and only two kinds of transform move (the body in `odom`, the leg joints).

## On the robot (demo stack running)

```bash
source go2_env.sh                       # domain 42, CycloneDDS, workspace
python scripts/ros_graph.py results/ros_graph/robot_demo --listen 10
```

Domain 42 is shared with other groups: their nodes show up too. Keep only `/go2_01/...` and our own nodes
when you put the graph in the report, or capture while the other groups are idle.
