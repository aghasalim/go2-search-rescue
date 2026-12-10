#!/usr/bin/env bash
# Person detector on THIS laptop against the lab Go2, nothing installed on the robot (same Docker + DDS setup as go2-students/start.sh).
# Reads /go2_01/camera/video/h264 over Wi-Fi, publishes /go2_01/perception/*, and serves Foxglove on ws://localhost:8766.
#   bash perception/run_on_laptop.sh                                  # fine-tuned model (models/best.pt)
#   MODEL=models/yolo11n-pose.pt bash perception/run_on_laptop.sh     # stock model; also FPS=, IMGSZ=, CONF=, THREADS=
#   NAME=stock PORT=8767 PREFIX=/go2_01/perception_stock MODEL=models/yolo11n-pose.pt bash perception/run_on_laptop.sh   # a 2nd detector next to the 1st
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
TAG=ros2-jazzy-go2rescue:20261204
NAME="${NAME:-detector}"; PORT="${PORT:-8766}"; PREFIX="${PREFIX:-/go2_01/perception}"   # change all three to run a second copy
source "$HERE/../net.sh"   # HOST_IP + DDS_XML (robot IP: ROBOT_IP=), on Mac, Linux and Windows WSL
docker build -t "$TAG" -f "$HERE/Dockerfile.laptop" "$HERE"
docker run ${DOCKER_TTY:--it} --rm --network host --name "ros2-jazzy-42-go2rescue-$NAME-node" \
  -v "$DDS_XML:/cyclonedds.xml:ro" -e "HOST_IP=$HOST_IP" -e ROS_DOMAIN_ID="${DOMAIN:-42}" -v "$HERE:/perception" \
  -e PORT="$PORT" -e PREFIX="$PREFIX" -e MODEL -e POSTURE -e FPS -e IMGSZ -e CONF -e THREADS="${THREADS:-0}" \
  "$TAG" bash -c 'source /opt/ros/jazzy/setup.bash
    ros2 run foxglove_bridge foxglove_bridge --ros-args -p port:=$PORT > /tmp/foxglove_bridge.log 2>&1 &
    echo "Foxglove: open ws://localhost:$PORT, Image panel on $PREFIX/annotated/compressed"
    TOPIC=/go2_01/camera/video/h264 exec bash run_detector.sh'
