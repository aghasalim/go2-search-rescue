# ROS 2 graph, topics and TF tree (deliverable 4)

Captured with [`scripts/ros_graph.py`](../../scripts/ros_graph.py) while the stack runs. It only listens (never publishes)
and writes per capture: `nodes.txt`, `topics.md` (type, publishers, subscribers, measured rate),
`graph.dot/.png` (node graph like rqt_graph, `/rosout` and `/parameter_events` hidden) and `tf.dot/.png`.

| Capture | Setup | Nodes | Topics |
|---|---|---|---|
| [`fake_dog_slam/`](fake_dog_slam/) | Mac, `bringup.launch.py backend:=fake` + `slam.launch.py`, private domain 77 | 4 | 17 |
| `robot_demo/` | **still to do**: real Go2 with the full demo stack | | |

## On the robot (demo stack running)

```bash
source go2_env.sh                       # domain 42, CycloneDDS, workspace
python scripts/ros_graph.py results/ros_graph/robot_demo --listen 10
```

Domain 42 is shared with other groups: their nodes show up too. Keep only `/go2_01/...` and our own nodes
when you put the graph in the report, or capture while the other groups are idle.
