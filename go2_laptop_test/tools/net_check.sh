#!/usr/bin/env bash
# Where the Wi-Fi goes, while the robot stack runs (go2_dashboard/run_on_laptop.sh) and the dashboard is open on the iPad.
# Read only: nothing is sent to the dog. About a minute; run it once the stack has run for a while. Prints this Mac's
# Wi-Fi traffic, the bandwidth of the robot topics as the robot sends them (the map takes only one cloud a second of
# /points), and ping loss / delay to the Wi-Fi gateway and to every device that has the dashboard open.
#   bash tools/net_check.sh
set -u
C=ros2-jazzy-42-go2rescue-controller-node
[ -n "$(docker ps -q -f "name=^$C\$")" ] || { echo "start the robot stack first: bash go2_dashboard/run_on_laptop.sh" >&2; exit 1; }

read -r i0 o0 < <(netstat -ib -I en0 | awk 'NR==2 {print $7, $10}')
sleep 5
read -r i1 o1 < <(netstat -ib -I en0 | awk 'NR==2 {print $7, $10}')
echo "Mac Wi-Fi now: in $(( (i1 - i0) * 8 / 5 / 1000 )) kbit/s, out $(( (o1 - o0) * 8 / 5 / 1000 )) kbit/s"
system_profiler SPAirPortDataType 2>/dev/null | sed -n '/Current Network Information:/,/Other Local/p' | grep -E "Channel|Signal|Transmit Rate"

echo "robot topics (each measured 12 s; the measuring adds one more copy of that topic meanwhile):"
for t in points camera/video/h264 scan odom; do
  printf "  /go2_01/%-18s " "$t"
  out=$(docker exec "$C" bash -c "source /opt/ros/jazzy/setup.bash && timeout 12 ros2 topic bw /go2_01/$t 2>/dev/null" \
    | grep -E "/s from" | tail -1)
  echo "${out:-(no data)}"
done
echo

gw=$(route -n get default 2>/dev/null | awk '/gateway/ {print $2}')
pads=$(lsof -nP -iTCP:8080 -sTCP:ESTABLISHED 2>/dev/null | awk 'NR > 1 {split($9, a, "->"); split(a[2], b, ":"); print b[1]}' \
  | grep -vE '^(127\.|::1|\[)' | sort -u)
for h in $gw $pads; do
  printf "ping %-15s %s " "$h" "$([ "$h" = "$gw" ] && echo "(gateway)" || echo "(dashboard)")"
  ping -c 40 -i 0.2 -q "$h" 2>/dev/null | awk -F'[ /]+' '/packet loss/ {l = $7} /round-trip/ {r = "avg " $8 " ms, max " $9 " ms"} END {print "loss " l ", " r}'
done
[ -n "$pads" ] || echo "no dashboard connected over Wi-Fi right now (open it on the iPad, then run this again)"
