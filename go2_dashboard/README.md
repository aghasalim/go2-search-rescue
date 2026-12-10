# Go2 rescue dashboard: rebuild and run on a Mac

The rescuer's dashboard for the Go2: camera, LiDAR map with the people found, alerts, AI orders and driving by hand,
for phones (upright and sideways), tablets and laptops. Plan, mockups and what was tested: `docs/DASHBOARD.md`.

| Folder | What |
|---|---|
| `dashboard/` | the app (React 19 + Vite 8 + TypeScript). `src/App.tsx` layouts, `src/panels.tsx` pieces, `src/data.ts` talks to the servers, `src/drive.ts` sticks/keys, `src/settings.ts` customizing, `src/logic.ts` pure logic (+ `logic.check.ts`) |
| `controller/server.py` | robot-side server (Python standard library only): API, STOP latch, watchdog, serves the built app at `/dash/`. **Its `Robot` class is a stub**: wiring notes in `controller/README.md` |
| `perception/lidar_map.py` | map laptop: LiDAR map + path to people from the robot's Foxglove bridge; `--demo` = two fake rooms, no robot |

## 1. Once: tools

```bash
xcode-select --install          # gives python3 and git, skip if you have them
brew install node               # or the Node 24 LTS installer from nodejs.org (built and tested with Node 24.19)
node -v                         # 22.18 or newer: `npm run check` runs a .ts file directly
```

## 2. Rebuild

```bash
cd go2_dashboard/dashboard
npm ci                          # exact versions from package-lock.json (it has the Apple Silicon and Intel builds)
npm run check                   # typecheck + logic self-test, prints "logic check ok"
npm run build                   # -> dashboard/dist, what controller/server.py serves at /dash/
cd ..
python3 controller/server.py --selftest          # robot server safety test, prints "selftest ok"
python3 -m venv .venv && .venv/bin/pip install numpy
.venv/bin/python perception/lidar_map.py --selftest
```

## 3. Try it without the robot

Any laptop with Docker (macOS, Linux, Windows WSL): `bash run_on_laptop.sh demo`, then open http://localhost:8080/dash/?t=demo.
That is the real controller and AI pilot (`go2_laptop_test/controller`) with a stub robot and the saved demo map.
To change the app (Node.js 20.19+ and Python on the laptop, the page reloads on every save):

```bash
bash dashboard/run_demo_mac.sh  # stub robot :8080 + demo map :8081 + dashboard :5173; Ctrl+C stops all three
```
Open http://localhost:5173. The stub "gets stuck" for the last 15 s of every minute and a third person turns up after
30 s, so every alert can be seen. "Take over" shows the sticks (keys on a laptop: W A S D, Q E turn, Space = STOP).
On a phone on the same Wi-Fi: `http://<mac-ip>:5173` (System Settings › Wi-Fi › Details shows the IP).

## 4. With the robot (Howest lab Go2, all in Docker on the laptop)

Same setup as `go2_laptop_test` (it must sit next to this folder, as in the repo): laptop on the robot's Wi-Fi, Docker
running, nothing installed on the robot. Works on macOS, Linux and Windows (WSL); no Node.js or Python needed on the laptop.
- Docker Desktop (4.34 or newer): Settings › Resources › Network › **Enable host networking** (the containers use `--network host`).
- Windows (step by step: `go2_dashboard/WINDOWS.md`): run it in a WSL terminal (e.g. Ubuntu) on a clone made inside WSL (`cd ~ && git clone ...`, not under `/mnt/c`),
  with Docker Desktop › Settings › Resources › WSL integration on for that distro. Allow Docker through the Windows
  firewall when asked (the robot and the phone connect in). Docker Engine inside WSL instead of Docker Desktop works too,
  with `networkingMode=mirrored` under `[wsl2]` in `%UserProfile%\.wslconfig` (then `wsl --shutdown`).
- The robot is `10.32.1.59` (another one: `ROBOT_IP=... bash run_on_laptop.sh`); `go2_laptop_test/net.sh` finds this
  laptop's IP and writes the CycloneDDS config for the containers.
```bash
bash run_on_laptop.sh           # YOLO detector + controller + LiDAR map, 3 containers; Ctrl+C stops all three
DOMAIN=99 bash run_on_laptop.sh # dry run: another ROS domain, nothing reaches the dog
```
It builds `dashboard/dist` in Docker the first time and again after a pull that changes it, then runs `go2_laptop_test/run_all_on_laptop.sh`. Its controller (`RosRobot`,
the one that drives the lab dog) serves this dashboard at `/dash/` and passes its map (`lidar_map.py`, port 8081) on at `/map/`.
Open the `DASHBOARD:` link it prints (`http://MAC:8080/dash/?t=WORD`, the `.local` one, on a Mac, or its QR code after
`brew install qrencode` / `sudo apt install qrencode`). The access word is kept in `go2_laptop_test/.access_word`, so a device that opened the link once
only needs `http://MAC:8080/dash/`. iPad: open it, then Share › Add to Home Screen for full screen (type the word once there).
Steady link: keep the iPad on the same Wi-Fi as the Mac (the robot's network), and use one tab or the Home Screen icon
(every QR scan opens a new Safari tab; each open page streams the camera, hidden ones pause it). The controller keeps
connections open (HTTP keep-alive) and the page shows "link lost" only after 3 s without an answer; the robot still
stops on its own 0.5 s after the sticks go quiet. Measured 2026-12-10: the robot's 3D cloud (/go2_01/points, 0.41 MB 8x/s,
26 Mbit/s) filled the Wi-Fi and the iPad's pings took up to 1.9 s, so the map now takes one cloud a second
(`lidar_map.py --cloud-every`, 0 = all). `bash go2_laptop_test/tools/net_check.sh` (while it runs) shows the Wi-Fi load and delays.

**AI pilot** (`go2_laptop_test/controller/pilot.py`, inside the controller on the Mac; nothing runs on the robot). It does
nothing until you put it at the entrance and press **Start search** (shown before a search and after one is done: new map,
entrance = where the dog stands, the old map is saved first; after a pause the same button is **Resume AI**). Then it searches the room: it drives along paths planned on the LiDAR map (around
desks) to the floor its camera has not seen yet, and into space the LiDAR has not mapped yet (behind desks, through
open doors), so it needs no map made by hand first. A person the detector calls lying: it walks up, stands 3 s to report, and
searches on. Once the camera has seen all the floor the dog can reach, it walks back to the entrance and pauses ("Search
done: back at the entrance"); the map draws the rescue walk from the entrance (E) past every person, most need of help
first (lying, then sitting or posture unknown, then standing), the shortest walk within that, each with a small badge
giving its place in that walk. People are coloured by need of help: yellow standing, orange sitting, red lying. The header shows how much of the reachable floor is searched. **Send robot** (to a
person), **Return to entrance** and **Explore a spot** also follow a planned path; held within 1 m of the spot for 3 s counts as there, and 12 s without getting anywhere ends the order ("No way through"). An order the robot does not answer within 5 s or turns down shows "Order not taken". Always 0.3 m/s at most; walking stops
0.5 m from the body centre (~15 cm from the nose) to anything in its path, things beside the path (door frames) do not count.
Its LiDAR sense: the live scan plus the 3D map's obstacles within 1.5 m (the map counts anything from 20 cm up: a lying
body, bags, chair seats; lower, the Go2's floor is too noisy, and 10 cm turned floor rings around the start into walls; where
the dog has stood is always floor); half speed with something close beside the path, slow turns with anything within 45 cm of
the body (it sweeps around when turning); routes keep 30 cm from obstacles (it never plans through a gap it could not walk) and go around what the LiDAR sees right now (a
person walking by), planning again as soon as it is held up. A spot it cannot reach in 6 s is skipped and stays uncoloured.
Taking over always works, because only the controller drives the dog and the AI just asks it: **STOP** (stops; AI paused
until Resume AI), **Pause AI**, **Take over** or any stick/key move (MANUAL until Hand back to AI), any posture button.
`NO_AI=1 bash run_on_laptop.sh` leaves the AI out (NO AI, drive by hand).
**SmolVLA** (optional, suggests the search moves only while there is no LiDAR map; with a map the pilot's own search wins,
because SmolVLA sees one frame and remembers nothing, so it cannot finish a room): `go2_laptop_test/ai/smolvla_driver.py`, native on the Mac, see its header.
`controller/server.py` and `perception/lidar_map.py` in this folder stay the stubs for the demo in section 3.

**Making a LiDAR map** (from the phone, while the three containers run): put the dog at the entrance, open
**Stand · Sit · More › Map › New map from here** (start point = where the dog stands; the map so far is saved first), drive it
slowly through the rooms and turn it on the spot now and then, then **Save map**. Maps land in `go2_laptop_test/lidar_maps/`
(`map_*.npz`, and `.ply` for CloudCompare / MeshLab / Blender); Ctrl+C in the terminal saves one too. **Clear people** drops
the detector's people (e.g. students walking past), not the ones placed by hand. Look at a saved map without the robot:
`bash go2_laptop_test/perception/run_map_on_laptop.sh --load lidar_maps/map_....npz`.
The map is the robot's own LiDAR cloud (`/go2_01/points`, odom frame) merged into 5 cm voxels; 10-60 cm above the floor =
obstacle. Odometry drift is not corrected (no loop closure), so keep a session to a few rooms.


## Notes

- Without `--token` anyone on the Wi-Fi can drive the dog.
- STOP also pauses the AI; after STOP the robot only moves on its own again after "Resume AI".
- iPhone: no vibration on alerts (Safari has none); the alert beep works after the first tap on the page.
- Not tested yet on real phones, with gloves, or with the real Go2: see the end of `docs/DASHBOARD.md`.
- Phone sizes checked in a browser (2026-12-09, emulated, stub robot + a real saved map): 375x812, 360x640, 812x375,
  768x1024, 1280x800. Without SmolVLA: no AI button (STOP keeps its place), AI orders hidden, map in the More menu.
- Phone upright (checked again 2026-12-09 at real browser sizes, i.e. minus the browser bars: 430x732, 393x660, 360x560):
  camera full width (no black bars), people card floating on the map (tap: the list takes the whole screen), drive stick in
  the bottom bar next to STOP, obstacle distances on the camera, map in calm greys with a 1 m grid. Sideways: at most 3
  people chips. iPhone: STOP's label used to sit at the top of the button (fixed with flex centring, not re-checked on iOS).
- iPad (checked 2026-12-09 in Safari on the iOS 26.2 Simulator: iPad Air 11" and iPad mini, both ways up): own layout with
  camera, map, people and Robot (postures, motors off, speed) always on screen as a 2x2 grid (upright: camera on top),
  map buttons on the map. Bottom bar: each side is a stick pad (touch anywhere in it, the stick centres under the thumb and
  starts at zero, so a touch never moves the dog), STOP in the middle; while the AI drives the sides hold Pause AI / Take over. Size 125 %: the grid stays upright;
  sideways there is no room, so it switches to the full-screen camera layout. Half-screen Split View gets the phone layout.
  Sticks tested with simulated touch, also at the pad edges and at Size 125 % (stub robot got forward only / turn only,
  stop on release; Safari measures zoomed pages differently from Chrome, see `pointerRect` in settings.ts).
  Also on iPadOS 27 (iPad Air 11" M4 Simulator) at 125 % and 150 %: there a stick knob sized with `aspect-ratio` grew
  into a tall bar after the first drag, so knobs now set width and height in % (styles.css, `.stick .knob`).
  Not tested on a real iPad.
