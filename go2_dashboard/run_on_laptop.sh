#!/usr/bin/env bash
# This dashboard on the lab Go2, everything in Docker on this laptop (macOS, Linux or Windows WSL), nothing on the robot. Runs ../go2_laptop_test/run_all_on_laptop.sh:
# YOLO detector + controller (RosRobot, serves dashboard/dist at /dash/ and the map at /map/, runs the AI pilot) + LiDAR map.
# The AI waits for "Start search" on the dashboard (dog at the entrance); STOP, Pause AI or a stick move take it over. Optional SmolVLA: go2_laptop_test/ai/.
#   bash run_on_laptop.sh             # builds dashboard/dist when needed, prints the DASHBOARD URL; Ctrl+C stops all three
#   DOMAIN=99 bash run_on_laptop.sh   # dry run on another ROS domain, nothing reaches the dog
#   bash run_on_laptop.sh stop        # clean stop of containers left running
# Changed dashboard/src while it runs? Rebuild: cd dashboard && npm run build (the running controller serves the new files at once).
set -e
cd "$(dirname "$0")"
[ -f ../go2_laptop_test/run_all_on_laptop.sh ] || { echo "needs the laptop kit go2_laptop_test/ next to this folder (README.md, section 4); without the robot: bash dashboard/run_demo_mac.sh" >&2; exit 1; }
# dashboard/dist is built in Docker (no Node.js needed) the first time and whenever the source is newer, e.g. after a git pull
if [ "$1" != stop ] && { [ ! -f dashboard/dist/index.html ] || [ -n "$(find dashboard/src dashboard/public dashboard/index.html \
     dashboard/package-lock.json dashboard/vite.config.ts -newer dashboard/dist/index.html 2>/dev/null | head -1)" ]; }; then
  docker info >/dev/null 2>&1 || { echo "Docker is not running: start Docker Desktop, wait until it says running, then run this again" >&2; exit 1; }
  echo "building the dashboard (dashboard/dist) in Docker..."
  docker run --rm -v "$PWD/dashboard:/app" -v /app/node_modules -w /app node:22-slim \
    sh -c "npm ci --no-audit --no-fund --loglevel=error && npm run build && chown -R $(id -u):$(id -g) dist"
fi
DASH=1 exec bash ../go2_laptop_test/run_all_on_laptop.sh "$@"   # DASH=1: print only this dashboard's URL, not the old /all page
