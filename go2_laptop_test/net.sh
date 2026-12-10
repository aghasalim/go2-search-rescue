# shellcheck shell=bash
# Sourced by the run_*on_laptop.sh scripts, on macOS, Linux and Windows (WSL), with Docker Desktop or Docker Engine:
# HOST_IP = this computer's IP as the robot and the phone see it, DDS_XML = the CycloneDDS config for the containers.
# Set HOST_IP=, ROBOT_IP= or DDS_XML= (your own config file) to override.
ROBOT_IP="${ROBOT_IP:-10.32.1.59}"   # the lab Go2
if [ -z "$HOST_IP" ] && [ "$(uname)" = Darwin ]; then
  HOST_IP=$(ipconfig getifaddr en0 || ipconfig getifaddr "$(route -n get "$ROBOT_IP" | awk '/interface:/{print $2}')") || true
elif [ -z "$HOST_IP" ] && grep -qi microsoft /proc/version 2>/dev/null; then   # WSL: Windows' own IP (WSL's is NAT'ed)
  HOST_IP=$(powershell.exe -NoProfile -Command "(Find-NetRoute -RemoteIPAddress $ROBOT_IP).IPAddress | Select-Object -First 1" 2>/dev/null | tr -d '\r') || true
fi
[ -n "$HOST_IP" ] || HOST_IP=$(ip route get "$ROBOT_IP" 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p')
[ -n "$HOST_IP" ] || { echo "No IP towards the robot ($ROBOT_IP): join the robot's Wi-Fi first (or set HOST_IP=)" >&2; exit 1; }
if [ -z "$DDS_XML" ]; then
  DDS_IF=eth0   # Docker Desktop, and any Docker on a Mac: --network host is a Linux VM whose network card is eth0
  if [ "$(uname)" != Darwin ] && ! docker info --format '{{.OperatingSystem}}' 2>/dev/null | grep -q 'Docker Desktop'; then
    DDS_IF=$(ip -o -4 addr show | awk -v ip="$HOST_IP/" 'index($4, ip) == 1 {print $2; exit}')   # Docker Engine: the card itself
    [ -n "$DDS_IF" ] || { echo "No network card here has $HOST_IP. Docker Engine inside WSL: set networkingMode=mirrored in %UserProfile%\\.wslconfig and run 'wsl --shutdown', or use Docker Desktop" >&2; exit 1; }
  fi
  DDS_XML="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.cyclonedds.xml"   # rewritten every run, gitignored (holds this computer's IP)
  cat > "$DDS_XML" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<!-- Written by net.sh. Multicast does not get through Docker Desktop, so find the robot by unicast and advertise
     this computer's IP instead of Docker's internal one. 127.0.0.1 lets the containers on this computer find each other. -->
<CycloneDDS xmlns="https://cdds.io/config"><Domain id="any">
  <General>
    <Interfaces><NetworkInterface name="$DDS_IF"/></Interfaces>
    <AllowMulticast>false</AllowMulticast>
    <ExternalNetworkAddress>$HOST_IP</ExternalNetworkAddress>
  </General>
  <Discovery>
    <ParticipantIndex>auto</ParticipantIndex>
    <MaxAutoParticipantIndex>30</MaxAutoParticipantIndex>
    <Peers><Peer address="$ROBOT_IP"/><Peer address="127.0.0.1"/></Peers>
  </Discovery>
</Domain></CycloneDDS>
XML
fi
export HOST_IP DDS_XML   # the scripts started by run_all_on_laptop.sh reuse them
