# Dashboard on Windows (WSL), step by step

Everything runs in Docker inside WSL: no Node.js or Python on Windows, nothing installed on the robot.

## 1. Once: WSL, Docker Desktop, the repo

1. PowerShell **as administrator**: `wsl --install -d Ubuntu`, restart Windows, open **Ubuntu** from the Start menu and
   choose a Linux user name and password.
2. Install **Docker Desktop** (4.34 or newer) and start it. In its Settings, then Apply & restart:
   - General › **Use the WSL 2 based engine**: on
   - Resources › WSL integration › **Ubuntu**: on
   - Resources › Network › **Enable host networking**: on (needed for the robot)
3. In the Ubuntu terminal, check Docker works: `docker run --rm hello-world`
4. The repo is private: log in to GitHub once, then clone **inside WSL** (your Linux home, not under `/mnt/c/...`):
   ```bash
   sudo apt update && sudo apt install -y gh
   gh auth login        # GitHub.com, HTTPS, log in with a web browser
   gh auth setup-git
   cd ~ && gh repo clone AldazRafa/go2-search-rescue && cd go2-search-rescue
   ```

## 2. Without the robot (demo)

```bash
bash go2_dashboard/run_on_laptop.sh demo
```
The first run downloads two Docker images and builds the dashboard (a few minutes). Then open
http://localhost:8080/dash/?t=demo in a Windows browser. Ctrl+C in the terminal stops it.

## 3. With the robot

1. Connect Windows to the robot's Wi-Fi. Settings › Network & internet › Wi-Fi › that network › Network profile type:
   **Private** (on Public the firewall blocks the robot and the phone). If Windows asks whether Docker Desktop may use
   the network, allow it.
2. Only one laptop runs the robot stack at a time: check nobody else has it running.
3. Start it:
   ```bash
   bash go2_dashboard/run_on_laptop.sh
   ```
   The first run builds the robot image (ROS 2 + YOLO, large: 10 to 20 minutes). Then it prints a `DASHBOARD:` link:
   open it on a phone or iPad on the same Wi-Fi, or on this laptop. The AI waits for **Start search**; STOP, Pause AI
   or a stick move takes over. Ctrl+C stops all three containers and sends the dog a final stop.
   To try the setup without the dog listening: `DOMAIN=99 bash go2_dashboard/run_on_laptop.sh`.

## 4. Newest version

```bash
cd ~/go2-search-rescue && git pull
```
Then run it again: the dashboard rebuilds by itself when it changed.

## If something goes wrong

| You see | Fix |
|---|---|
| `$'\r': command not found` | the repo was cloned in Windows: clone it again inside WSL (step 1.4) |
| `Docker is not running` or `docker: command not found` | start Docker Desktop; Resources › WSL integration › Ubuntu on |
| `No IP towards the robot` | join the robot's Wi-Fi first (or `HOST_IP=<the Wi-Fi's IPv4 from ipconfig> bash go2_dashboard/run_on_laptop.sh`) |
| the DASHBOARD link does not open on the phone | Wi-Fi profile Private, Docker allowed in the firewall, host networking on (step 1.2) |
| `... is already running` | `bash go2_dashboard/run_on_laptop.sh stop` |
| port 8080 already in use | a dashboard or demo is still running: Ctrl+C it first |
