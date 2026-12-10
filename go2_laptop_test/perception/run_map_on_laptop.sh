#!/usr/bin/env bash
# LiDAR map + path-to-people dashboard in Docker on this Mac (same image as the detector and the controller).
# Dashboard on http://localhost:8081 (also inside the controller's /all page); maps are saved to lidar_maps/ in this kit.
#   bash perception/run_map_on_laptop.sh                                          # live, reads the detector's ws://localhost:8766
#   bash perception/run_map_on_laptop.sh --url ws://10.32.1.59:8765 --ns /go2_01  # no detector: robot's bridge, flat scan map
#   bash perception/run_map_on_laptop.sh --load demo/demo_map.npz                 # demo map, no robot
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
TAG=ros2-jazzy-go2rescue:20261204
# --cloud-topic: wait for the 3D cloud, else /scan can win when everything starts at once (run_all_on_laptop.sh)
ARGS=("$@"); [ $# -gt 0 ] || ARGS=(--url ws://localhost:8766 --ns /go2_01 --cloud-topic /go2_01/points)
docker build -q -t "$TAG" -f "$HERE/Dockerfile.laptop" "$HERE" >/dev/null   # same image as the detector (cached)
docker run ${DOCKER_TTY:--it} --rm --network host --name ros2-jazzy-42-go2rescue-map-node -v "$HERE/..:/kit" -w /kit \
  "$TAG" python3 perception/lidar_map.py --port 8081 "${ARGS[@]}"
