#!/usr/bin/env bash
OUT=/tmp/budget_$(date +%Y%m%d_%H%M).txt
TOPICS="/go2_01/camera/image_raw /go2_01/camera/video/h264 /go2_01/scan /go2_01/points /go2_01/imu /go2_01/odom /go2_01/joint_states"
echo "Go2 budget run $(date)  network: $(hostname -I)" | tee $OUT
ros2 topic echo --once /go2_01/battery 2>/dev/null | grep -E "percentage|voltage" | tee -a $OUT
for t in $TOPICS; do
  echo "== $t" | tee -a $OUT
  timeout 12 ros2 topic hz $t --window 100 2>&1 | grep -E "average rate|min:" | tail -2 | tee -a $OUT
  timeout 8 ros2 topic delay $t 2>&1 | grep -E "average delay" | tail -1 | tee -a $OUT
  timeout 8 ros2 topic bw $t 2>&1 | grep -E "MB/s|KB/s" | tail -1 | tee -a $OUT
done
echo "Saved to $OUT"
