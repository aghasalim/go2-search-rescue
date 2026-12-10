#!/usr/bin/env bash
# Installs the detector's Python packages INSIDE your existing ROS 2 container (e.g. the go2_ros2_sdk one).
# Safe to re-run. Keeps numpy 1.x and the container's existing torch / OpenCV, so the Go2 driver keeps working.
#   bash install_in_container.sh
set -e
echo "== python: $(python3 --version)  arch: $(uname -m)  ROS: ${ROS_DISTRO:-not sourced}"

# 1. torch: the go2_ros2_sdk image already has it. Only install if missing (CPU build: small and works everywhere).
if python3 -c "import torch" 2>/dev/null; then
  echo "== torch already installed: $(python3 -c 'import torch; print(torch.__version__, "cuda" if torch.cuda.is_available() else "cpu")')"
elif [ "$(uname -m)" = "x86_64" ]; then
  pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
else
  pip3 install torch torchvision          # PyPI aarch64 wheels are CPU builds
fi

# 2. ultralytics, without letting pip upgrade numpy to 2.x or OpenCV to a numpy-2-only version
if pip3 show opencv-python >/dev/null 2>&1; then CV="opencv-python<4.12"; else CV="opencv-python-headless<4.12"; fi
pip3 install "ultralytics>=8.3.0" "numpy<2" "$CV"

# 3. optional message packages (Foxglove overlay + standard detections topic). The node runs without them.
if [ -n "$ROS_DISTRO" ]; then
  (apt-get update -qq && apt-get install -y -qq ros-$ROS_DISTRO-vision-msgs ros-$ROS_DISTRO-foxglove-msgs) \
    || echo "!! could not apt-install vision_msgs/foxglove_msgs (no internet or no root?). Fine: you still get the annotated image + JSON."
fi

python3 - <<'PY'
import numpy, cv2, torch, ultralytics
print(f"== OK  numpy {numpy.__version__}  opencv {cv2.__version__}  torch {torch.__version__} "
      f"(cuda={torch.cuda.is_available()})  ultralytics {ultralytics.__version__}")
assert numpy.__version__.startswith("1."), "numpy 2 got installed: run  pip3 install 'numpy<2'"
PY
