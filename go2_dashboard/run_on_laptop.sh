#!/usr/bin/env bash
# This dashboard on the lab Go2, everything in Docker on this Mac, nothing on the robot. Runs ../go2_laptop_test/run_all_on_laptop.sh:
# YOLO detector + controller (RosRobot, serves dashboard/dist at /dash/ and the map at /map/, runs the AI pilot) + LiDAR map.
# The AI waits for "Start search" on the dashboard (dog at the entrance); STOP, Pause AI or a stick move take it over. Optional SmolVLA: go2_laptop_test/ai/.
#   bash run_on_laptop.sh             # builds dashboard/dist the first time, prints the DASHBOARD URL; Ctrl+C stops all three
#   DOMAIN=99 bash run_on_laptop.sh   # dry run on another ROS domain, nothing reaches the dog
#   bash run_on_laptop.sh stop        # clean stop of containers left running
# Changed dashboard/src? Rebuild: cd dashboard && npm run build (the running controller serves the new files at once).
set -e
cd "$(dirname "$0")"
[ -f ../go2_laptop_test/run_all_on_laptop.sh ] || { echo "needs the laptop kit go2_laptop_test/ next to this folder (README.md, section 4); without the robot: bash dashboard/run_demo_mac.sh" >&2; exit 1; }
[ -f dashboard/dist/index.html ] || (cd dashboard && npm ci && npm run build)
DASH=1 exec bash ../go2_laptop_test/run_all_on_laptop.sh "$@"   # DASH=1: print only this dashboard's URL, not the old /all page
