Captured 2026-12-05 12:02, rate over 6 s.

| Topic | Type | Publishers | Subscribers | Rate (Hz) |
|---|---|---|---|---|
| `/battery` | `sensor_msgs/msg/BatteryState` | /go2_bridge | - | 20.2 |
| `/camera/image_raw` | `sensor_msgs/msg/Image` | /go2_bridge | - | 0.0 |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | - | /safety_guard | 0.0 |
| `/cmd_vel_safe` | `geometry_msgs/msg/Twist` | /safety_guard | /go2_bridge | 0.0 |
| `/estop` | `std_msgs/msg/Bool` | - | /safety_guard | 0.0 |
| `/map` | `nav_msgs/msg/OccupancyGrid` | /slam_toolbox | /slam_toolbox | 0.5 |
| `/map_metadata` | `nav_msgs/msg/MapMetaData` | /slam_toolbox | - | 0.5 |
| `/odom` | `nav_msgs/msg/Odometry` | /go2_bridge | - | 20.2 |
| `/pose` | `geometry_msgs/msg/PoseWithCovarianceStamped` | /slam_toolbox | - | 0.0 |
| `/scan` | `sensor_msgs/msg/LaserScan` | /go2_bridge | /safety_guard, /slam_toolbox | 20.2 |
| `/slam_toolbox/feedback` | `visualization_msgs/msg/InteractiveMarkerFeedback` | - | /slam_toolbox | 0.0 |
| `/slam_toolbox/graph_visualization` | `visualization_msgs/msg/MarkerArray` | /slam_toolbox | - | 0.5 |
| `/slam_toolbox/scan_visualization` | `sensor_msgs/msg/LaserScan` | /slam_toolbox | - | 0.0 |
| `/slam_toolbox/transition_event` | `lifecycle_msgs/msg/TransitionEvent` | /slam_toolbox | - | 0.0 |
| `/slam_toolbox/update` | `visualization_msgs/msg/InteractiveMarkerUpdate` | /slam_toolbox | - | 0.0 |
| `/tf` | `tf2_msgs/msg/TFMessage` | /go2_bridge, /slam_toolbox | - | 40.2 |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | /camera_tf | - | 0.2 |
