#!/usr/bin/env bash
# Record one Go2 run as an MCAP bag for the dataset (fine-tuning + evaluation).
#
#   ./scripts/record_run.sh <episode> [notes...]
#   ./scripts/record_run.sh 07 "on side, bystander standing near victim, robot facing away"
#
# Episodes follow Rafa's go2_episode_plan.xlsx (Drive "Robo-dog"). Stop with Ctrl+C.
# Each run goes to runs/ep_<MMDD_HHMMSS>_<episode>/ (the "Bag name" column) with a notes.txt.
# Camera is recorded as the driver's H.264 stream (small enough for Wi-Fi), not raw images.
# Add RECORD_POINTS=1 to also record the 3-D point cloud (large, about 2.5 Hz).
set -euo pipefail
setup="${1:?usage: record_run.sh <episode> [notes...]}"; shift || true
ns="${ROBOT_NS:-/go2_01}"
out="$(cd "$(dirname "$0")/.." && pwd)/runs/ep_$(date +%m%d_%H%M%S)_${setup}"
mkdir -p "$(dirname "$out")"

topics=(
  "$ns/camera/video/h264" "$ns/camera/camera_info"
  "$ns/odom" "$ns/scan" "$ns/imu" "$ns/joint_states" "$ns/battery"
  "$ns/cmd_vel" "$ns/cmd_vel_out" "$ns/cmd_vel_in" "$ns/cmd/sport" "$ns/joy"
  /tf /tf_static /map
)
[ "${RECORD_POINTS:-0}" = 1 ] && topics+=("$ns/points")

# Live check before recording, so we never film 30 runs into empty bags.
# (read the list first: with pipefail, grep -q closing the pipe early would fail the check)
live="$(ros2 topic list --no-daemon --spin-time 5)"
if ! grep -qx "$ns/odom" <<<"$live"; then
  echo "No $ns/odom on ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}. Source go2_env.sh and check the robot." >&2
  exit 1
fi

# Ctrl+C must stop only the recorder, not this script, so the notes still get written.
trap ':' INT
ros2 bag record -s mcap -o "$out" --topics "${topics[@]}" || true
trap - INT
{ echo "episode: $setup"; echo "bag: $(basename "$out")"; echo "notes: $*"; echo "recorded: $(date -Iseconds)"; } > "$out/notes.txt"
ros2 bag info "$out" | grep -E 'Duration|Bag size|Topic: '
