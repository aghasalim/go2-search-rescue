#!/usr/bin/env bash
# Phone/iPad controller driving the lab Go2, running in Docker on this Mac (nothing goes on the robot).
#   bash controller/run_on_laptop.sh        # prints the URL (with the access word kept in ../.access_word) to open on the phone
# Camera panel: the detector's picture if perception/run_on_laptop.sh runs in another terminal, else the live camera.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
DDS_XML="${DDS_XML:-$HERE/../../go2-students/cyclonedds-mac.xml}"   # the robot's IP lives in this file
TAG=ros2-jazzy-go2rescue:20261204
W="$HERE/../.access_word"   # kept, so devices stay signed in; without a token anyone on the Wi-Fi could drive the dog
TOKEN="${TOKEN:-$( [ -s "$W" ] && cat "$W" || (umask 077; openssl rand -hex 4 | tee "$W") )}"
[ -f "$DDS_XML" ] || { echo "DDS config not found: $DDS_XML (set DDS_XML=/path/to/cyclonedds-mac.xml)" >&2; exit 1; }
HOST_IP=$(ipconfig getifaddr en0) || { echo "No Wi-Fi IP on en0: join the robot's Wi-Fi first" >&2; exit 1; }
DASH="$HERE/../../go2_dashboard/dashboard/dist"   # new dashboard, served at /dash/ once built (go2_dashboard/run_on_laptop.sh)
DASH_MOUNT=(); if [ -f "$DASH/index.html" ]; then DASH_MOUNT=(-v "$DASH:/dash:ro" -e DASH_DIST=/dash); fi
docker build -q -t "$TAG" -f "$HERE/../perception/Dockerfile.laptop" "$HERE/../perception" >/dev/null   # same image as the detector (cached)
docker run ${DOCKER_TTY:--it} --rm --network host --name ros2-jazzy-42-go2rescue-controller-node \
  -v "$DDS_XML:/cyclonedds.xml:ro" -e "HOST_IP=$HOST_IP" -e ROS_DOMAIN_ID="${DOMAIN:-42}" -v "$HERE/..:/kit:ro" "${DASH_MOUNT[@]}" \
  "$TAG" bash -c "source /opt/ros/jazzy/setup.bash && exec python3 /kit/controller/server.py --ros --token $TOKEN ${NO_AI:+--no-ai}"
