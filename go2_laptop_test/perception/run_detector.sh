#!/usr/bin/env bash
# Start the detector. Usage:
#   bash run_detector.sh                          # fine-tuned model, robot camera
#   MODEL=yolo11n-pose.pt bash run_detector.sh    # stock COCO model (baseline)
#   TOPIC=/camera/compressed FPS=8 IMGSZ=480 DEVICE=cpu bash run_detector.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL:-$HERE/models/best.pt}"
TOPIC="${TOPIC:-/camera/image_raw}"
FPS="${FPS:-5}"
IMGSZ="${IMGSZ:-640}"
CONF="${CONF:-0.35}"
DEVICE="${DEVICE:-auto}"
THREADS="${THREADS:-2}"   # CPU threads for YOLO; the rest stay free for the Go2 driver
PREFIX="${PREFIX:-/perception}"   # output topics; in the Howest lab use /go2_01/perception (only publish under your robot)
POSTURE="${POSTURE-$HERE/models/posture_sitft.pt}"   # posture from the person's crop (Salim); POSTURE= = from the keypoints
[ -z "$POSTURE" ] || [ -f "$POSTURE" ] || { echo "posture model not found: $POSTURE (POSTURE= uses the keypoint classifier)"; exit 1; }
[ -f "$MODEL" ] || [ "$(basename "$MODEL")" = "$MODEL" ] || { echo "model not found: $MODEL"; exit 1; }
# shellcheck disable=SC1090
[ -n "$ROS_DISTRO" ] || source /opt/ros/*/setup.bash
[ -f /ros2_ws/install/setup.bash ] && source /ros2_ws/install/setup.bash
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-/tmp/ultralytics}"
exec python3 "$HERE/yolo_person_node.py" --ros-args \
  -p model:="$MODEL" -p image_topic:="$TOPIC" -p max_fps:="$FPS" -p imgsz:="$IMGSZ" -p conf:="$CONF" -p device:="$DEVICE" -p threads:="$THREADS" -p out_prefix:="$PREFIX" ${POSTURE:+-p posture_model:=$POSTURE}
