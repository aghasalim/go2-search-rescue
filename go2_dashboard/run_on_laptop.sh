#!/usr/bin/env bash
# This dashboard on the lab Go2, everything in Docker on this laptop (macOS, Linux or Windows WSL), nothing on the robot. Runs ../go2_laptop_test/run_all_on_laptop.sh:
# YOLO detector + controller (RosRobot, serves dashboard/dist at /dash/ and the map at /map/, runs the AI pilot) + LiDAR map.
# The AI waits for "Start search" on the dashboard (dog at the entrance); STOP, Pause AI or a stick move take it over. Optional SmolVLA: go2_laptop_test/ai/.
#   bash run_on_laptop.sh             # builds dashboard/dist when needed, prints the DASHBOARD URL; Ctrl+C stops all three
#   DOMAIN=99 bash run_on_laptop.sh   # dry run on another ROS domain, nothing reaches the dog
#   bash run_on_laptop.sh demo        # no robot: the real controller + AI pilot with a stub robot and a demo map, http://localhost:8080/dash/?t=demo
#   bash run_on_laptop.sh stop        # clean stop of containers left running
# Changed dashboard/src while it runs? Rebuild: cd dashboard && npm run build (the running controller serves the new files at once).
set -e
cd "$(dirname "$0")"
[ -f ../go2_laptop_test/run_all_on_laptop.sh ] || { echo "needs the laptop kit go2_laptop_test/ next to this folder (README.md, section 4); without the robot: bash dashboard/run_demo_mac.sh" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "Docker is not running: start Docker Desktop, wait until it says running, then run this again" >&2; exit 1; }
# dashboard/dist is built in Docker (no Node.js needed) the first time and whenever the source is newer, e.g. after a git pull
if [ "$1" != stop ] && { [ ! -f dashboard/dist/index.html ] || [ -n "$(find dashboard/src dashboard/public dashboard/index.html \
     dashboard/package-lock.json dashboard/vite.config.ts -newer dashboard/dist/index.html 2>/dev/null | head -1)" ]; }; then
  echo "building the dashboard (dashboard/dist) in Docker..."
  docker run --rm -v "$PWD/dashboard:/app" -v /app/node_modules -w /app node:22-slim \
    sh -c "npm ci --no-audit --no-fund --loglevel=error && npm run build && chown -R $(id -u):$(id -g) dist"
fi
if [ "$1" = demo ]; then   # one container, no ROS: the controller is standard-library Python, the demo map needs numpy
  # HOST_IP: the links it prints (else the container's own address); --out: Start search saves the old map first,
  # and /kit is read-only, so demo saves go to the container and are gone when it stops
  echo "DEMO, no robot: starting. Open the 'New dashboard' link below once it appears (a phone on the same Wi-Fi: http://<this laptop's IP>:8080/dash/?t=demo)"
  exec docker run ${DOCKER_TTY:--it} --rm --name go2rescue-dashboard-demo -p 8080:8080 -v "$PWD/../go2_laptop_test:/kit:ro" \
    -v "$PWD/dashboard/dist:/dash:ro" -e DASH_DIST=/dash -e HOST_IP=localhost -e PYTHONDONTWRITEBYTECODE=1 -w /kit python:3.12-slim sh -c \
    'pip install -q --root-user-action=ignore numpy && { python3 perception/lidar_map.py --load demo/demo_map.npz --port 8081 --out /tmp/lidar_maps & exec python3 controller/server.py --token demo; }'
fi
DASH=1 exec bash ../go2_laptop_test/run_all_on_laptop.sh "$@"   # DASH=1: print only this dashboard's URL, not the old /all page
