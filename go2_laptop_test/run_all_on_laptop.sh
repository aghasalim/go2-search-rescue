#!/usr/bin/env bash
# Detector + controller + LiDAR map against the lab Go2 from ONE terminal (macOS, Linux or Windows WSL), each in its own Docker container
# (the three run_*on_laptop.sh scripts, started in the background), then open the printed /all URL.
#   bash run_all_on_laptop.sh              # Ctrl+C stops all three: the controller sends its final stop, the map is saved
#   DOMAIN=99 bash run_all_on_laptop.sh    # dry run on another ROS domain: nothing reaches the dog (it is on 42)
#   bash run_all_on_laptop.sh stop         # same clean stop, for containers left running (e.g. the terminal window was closed)
set -e
cd "$(dirname "$0")"
NAMES=(ros2-jazzy-42-go2rescue-detector-node ros2-jazzy-42-go2rescue-controller-node ros2-jazzy-42-go2rescue-map-node)
follow() {  # container logs with a [detector-node] / [controller-node] / [map-node] prefix
  for n in "${NAMES[@]}"; do
    [ -n "$(docker ps -q -f "name=^$n\$")" ] || continue
    docker logs -f "$@" "$n" 2>&1 | sed -u "s/^/[${n#ros2-jazzy-42-go2rescue-}] /" &
  done
}
stop() {
  set +e; trap '' INT TERM HUP  # a 2nd Ctrl+C or a closed window (dead terminal) must not cut the shutdown short
  docker kill -s INT "${NAMES[@]}" >/dev/null 2>&1  # first, = Ctrl+C inside each container: final stop to the dog, map save
  echo "stopping all three (controller sends its final stop, map is saved)..."
  follow --since 1s  # Ctrl+C also ended the log followers: show the shutdown lines
  docker stop -t 15 "${NAMES[@]}" >/dev/null 2>&1   # waits for them; anything still up after 15 s is killed
  wait
}
docker info >/dev/null 2>&1 || { echo "Docker is not running: start Docker Desktop (open -a Docker), wait until it says running, then run this again" >&2; exit 1; }
[ "$1" != stop ] || { stop; exit 0; }
for n in "${NAMES[@]}"; do  # never adopt (and later stop) containers started from another terminal
  [ -z "$(docker ps -aq -f "name=^$n\$")" ] || { echo "$n is already running: Ctrl+C in its terminal, or: bash $0 stop" >&2; exit 1; }
done
source ./net.sh   # HOST_IP + the DDS config (Mac, Linux, Windows WSL), shared with the three scripts below
# the access word is kept in .access_word, so a phone or iPad that opened the dashboard once stays signed in
W=.access_word
export DOCKER_TTY=-d TOKEN="${TOKEN:-$( [ -s $W ] && cat $W || (umask 077; openssl rand -hex 4 | tee $W) )}"
trap stop EXIT
trap exit INT TERM HUP
bash perception/run_on_laptop.sh >/dev/null  # also builds the image (cached)
bash controller/run_on_laptop.sh >/dev/null
bash perception/run_map_on_laptop.sh >/dev/null
follow
[ -n "$DASH" ] || echo "ALL ON ONE PAGE: http://$HOST_IP:8080/all?t=$TOKEN   (old pages)"
echo "DASHBOARD: http://$HOST_IP:8080/dash/?t=$TOKEN"
[ "$(uname)" != Darwin ] || echo "  same, by name (stays valid when the IP changes; iPhone/iPad/Mac): http://$(scutil --get LocalHostName).local:8080/dash/?t=$TOKEN"
echo "  a device that opened it once only needs .../dash/ (Home Screen icon: open it, Share > Add to Home Screen)"
echo "  AI pilot: put the dog at the entrance, tap Start search. STOP, Pause AI or any stick move takes it over at once."
if command -v qrencode >/dev/null; then   # brew install qrencode / sudo apt install qrencode
  qrencode -t ansiutf8 -m 2 "http://$HOST_IP:8080/dash/?t=$TOKEN"
  # the same as a picture, rewritten every run (an old one has an old IP / access word); scans better than the text one
  qrencode -s 12 -o dashboard_robot_qr.png "http://$HOST_IP:8080/dash/?t=$TOKEN" && { [ "$(uname)" != Darwin ] || open dashboard_robot_qr.png; }
fi
echo "Ctrl+C here stops all three"
wait
