#!/usr/bin/env bash
# One-time setup of the VLA node on the laptop that drives the dog (Ubuntu 22.04, ROS Humble, NVIDIA GPU).
# The Go2's own board (Cortex-A55, no GPU, Python 3.8) cannot run SmolVLA.
#   bash scripts/setup_vla_laptop.sh
set -e
cd "$(dirname "$0")/.."
sudo apt install -y ros-humble-foxglove-msgs unzip
pip install "lerobot[smolvla]" av
if [ ! -d ~/smolvla_go2_scan_v1 ]; then
  gh release download scan_v1-model -R AldazRafa/go2-search-rescue -p smolvla_go2_scan_v1.zip -D /tmp --clobber
  unzip -q /tmp/smolvla_go2_scan_v1.zip -d ~
fi
source /opt/ros/humble/setup.bash
(cd ros2_ws && colcon build --packages-select go2_nav)
python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA: the model will be too slow'; print('GPU ok')"
echo "Ready. In every terminal: source ros2_ws/install/setup.bash && export ROS_DOMAIN_ID=42"
