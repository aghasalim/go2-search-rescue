#!/usr/bin/env bash
# Mac (or Linux) demo without the robot: stub robot server (port 8080), demo LiDAR map (8081), dashboard dev server (5173).
# Run from anywhere:  bash dashboard/run_demo_mac.sh      Then open http://localhost:5173   Ctrl+C stops all three.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -x .venv/bin/python ] || { echo "first run: making .venv with numpy"; python3 -m venv .venv; .venv/bin/pip install -q numpy; }
[ -d dashboard/node_modules ] || (cd dashboard && npm ci)

python3 controller/server.py &
ROBOT=$!
.venv/bin/python perception/lidar_map.py --demo --port 8081 &
MAP=$!
trap 'kill $ROBOT $MAP 2>/dev/null' EXIT

cd dashboard
npm run dev
