# Rescuer dashboard: plan (2026-12-04)

One web app for the rescuer, usable on any screen from a phone to a laptop. It shows the **camera**, the **map with people found**,
and the robot's state. **SmolVLA drives the Go2 by itself.** Manual control is only a fallback for when the robot is stuck or wrong.
It replaces `controller/index.html` (sticks, STOP, camera) and `perception/lidar_dashboard.html` (LiDAR map, path to people) once it
does everything they do. The safety logic stays server-side in `controller/server.py` and does not change.

Decided with Pawel:
| Question | Answer |
|---|---|
| Who uses it | **One rescuer** does everything on one device (no separate driver and watcher roles) |
| Who drives | **SmolVLA**. Manual control = fallback when it gets stuck |
| How customizable | **Presets + per-panel tweaks** (swap, PiP, split size, show/hide, theme), saved per device. No free widget grid |
| Tech | **React + Vite** (TypeScript). Built files are served offline by the Python server |
| Field conditions | **Gloves, darkness/smoke, bright sunlight, one-handed phone use**: design for all four |
| Direction (after comparing 3) | **Hybrid**: phone upright = camera on top + map below; phone sideways = camera **cockpit** (taking over only fades the sticks in); tablet and laptop = camera-first split |

## 1. Control ladder (the core idea)

The rescuer moves down the ladder only when needed. **STOP is on every rung and every screen.**

| Rung | What the rescuer does | UI |
|---|---|---|
| 1. Watch (default) | Watches. SmolVLA explores and reports people | camera + map + people sheet, **no sticks on screen** |
| 2. Steer | Gives a high-level order **in SmolVLA's own action vocabulary** | buttons: *Go to person #2*, *Return to entrance*, *Explore here* (tap on map), *Pause / Resume AI* |
| 3. Take over | Drives by hand; the AI is paused | sticks appear, banner `MANUAL · AI paused · [Hand back to AI]` |

The rung-2 orders map onto SmolVLA's actions (`APPROACH_PERSON`, `RETURN_TO_ENTRANCE`, `FRONTIER_n`, see `docs/SMOLVLA.md`).
That lets the rescuer fix most "stuck" cases without touching a stick. Taking over by hand is already safe: phone commands go to
`/cmd_vel_joy`, which `twist_mux` puts above the autonomy's `/cmd_vel` (`controller/README.md`).

Warn in two steps, as take-over studies recommend (an early, calm warning, then the actual request):
first a quiet amber line `Slowing: no progress 6 s`; then, if it doesn't recover, an amber banner `Robot stuck 12 s · [Take over]`
right above the thumb bar, so taking over is one tap.

## 2. What is always on screen (cannot be hidden by customizing)

- **STOP**: biggest target, bottom centre on a phone, also Space/Esc. Fires on `pointerdown`, as in today's controller.
- **Link dot + mode chip**: `AUTO · exploring` / `PAUSED` / `MANUAL` / `STOPPED` / `NO LINK`.
- **People found count** (peek of the bottom sheet).
- Battery, when the driver gives it.

## 3. Layouts per screen size

The breakpoints follow the shape of the screen, not the device name: phone portrait (< 600 px wide), phone landscape (height < 500),
tablet (600-1199), laptop (≥ 1200). Each one has its own default preset, and the rescuer's changes are saved **per breakpoint**.
Xero's dashboard does the same ("save different layouts for different screen sizes").

Mockups of every screen below: https://claude.ai/artifact/39UBrKMCp5f26iPMRWDLmY (private design canvas).

**Phone portrait: Stacked (default).** The camera sits on top at its own 16:9 shape. A full-bleed camera in portrait
would crop the sides of the frame, where people may be. The map fills the space under it, then the people sheet and a thumb bar.
```
┌───────────────────────────┐
│● AUTO · exploring    82%  │ status bar
│┌─────────────────────────┐│
││ CAMERA 16:9 (boxes +    ││ swap button: map on top instead
││ posture from detector)  ││
│└─────────────────────────┘│
│ MAP (grid, path, people)  │ +/- and re-centre buttons
│ ⚠ Robot stuck 12 s [Take over] │ only when stuck
│╭─────────────────────────╮│
││ 2 people · lying 4.2 m ^ ││ bottom sheet (drag up: list + orders)
│╰─────────────────────────╯│
│ [Pause AI] [STOP] [Take over] │ thumb bar, mirrored for left-handed
└───────────────────────────┘
```
**Phone sideways: Cockpit.** The camera fills the screen, like the Spot and DJI controller apps. On top of it sit a minimap
(tap to swap), people chips with a direction arrow, obstacle-distance bars and the path hint. STOP is a big round button under
the right thumb. **Take over does not change the layout**: the sticks fade in over the video, and the mode chip turns amber.
Upright take-over uses a **one-stick mode** (up/down = forward/back, left/right = turn, no strafe) so it works with one hand.
```
┌──────────────────────────────────────────────────────┐
│ cam·15fps        [AUTO · Exploring frontier 2]   82% │
│                                       [#1 LYING 4.2 m ↙]│
│ [Pause AI]        (move)       (turn)  [#2 SITTING ↑] │
│ ┌minimap┐   [1.4 m][front 0.8 m][2.1 m] [Take over] (STOP)│
└──────────────────────────────────────────────────────┘
```
**Tablet / laptop: Split (default), camera first.** A big camera (16:9) with people chips on it. Under it: a NOW / NEXT card
(what SmolVLA is doing, from Runna's "current / up next") and a top-down obstacle view. The map and people list are docked on the right.
The laptop adds keyboard driving (WASD + QE turn) in take-over mode.

Other screens in the mockups: **Connect** (robot address, map laptop address, access word or QR code, then a check list:
link, camera, detector, LiDAR map, AI driver, so a missing SmolVLA shows up as "you can still drive by hand"), and the
**alerts and states**: person found (snapshot + "Send robot to #3"), low battery ("Return to entrance"), STOPPED
(latched: "Resume AI" / "Drive by hand"), link lost (red banner, frozen last frame, controls greyed; the robot's watchdog stops it).
```
┌──────────────────────────────────────────────────────────┐
│● AUTO · FRONTIER_2 · 03:12   2 people   82%   [⚙]        │
├───────────────────────────────┬──────────────────────────┤
│ CAMERA                        ║ MAP (grid, path, robot,  │
│                               ║ people 1 2, tap = order) │
│                               ║──────────────────────────│
│                               ║ #1 LYING   4.2 m  [Go to]│
│                               ║ #2 person  7.9 m  [Go to]│
├───────────────────────────────┴──────────────────────────┤
│ [Pause AI] [Return to entrance] [Take over]   [ STOP ]   │
└──────────────────────────────────────────────────────────┘
```

## 4. Customization (presets + tweaks)

Presets: **Stacked** (phone default: camera on top, map below), **Split** (tablet/laptop default: side by side),
**Map focus** (map fills the screen, camera as PiP), **Camera focus** (camera big, map as PiP), and **Cockpit** (phone sideways;
taking over happens on this same screen).

Tweaks, one JSON object in `localStorage` per breakpoint, with a **Reset to default** button:
```ts
{ preset: 'stacked'|'split'|'map'|'camera', main: 'camera'|'map', pipCorner: 'tr'|'tl'|'br'|'bl', split: 0.6,
  panels: { proximity: true, people: true, decisionLog: false, cloud3d: false },
  theme: 'dark'|'sunlight', textScale: 1|1.25|1.5, hand: 'right'|'left',
  stick: 'two'|'one', maxSpeed: 0.4, alertSound: true }
```
Out of scope: free drag-and-resize widgets. They take a lot of code and a broken layout mid-mission is dangerous.
Rivian's and Mercedes' "Customise remote controls" pattern (reorder a fixed list of actions) is enough for the action buttons.

## 5. Visual design

- **Colour carries meaning only.** `danger/STOP` red, `warning/stuck/near obstacle` amber, `AUTO/link ok` green, `robot` cyan,
  `people + path` yellow. Posture is shown as **icon + label**, not colour. A lying person gets a pulsing ring and the `LYING` label.
  Changed 2026-12-10 at Pawel's request (`dashboard/` and `dashboard-enhanced/`): people are coloured by need of help, yellow standing,
  orange sitting (or unknown), red lying (`.sev1/.sev2` in styles.css, `HELP` in logic.ts); buttons stay yellow so the only
  red button is STOP. The map's rescue walk visits lying, then sitting, then standing people (perception/lidar_map.py).
  (Today `lidar_dashboard.html` colours lying people red, which clashes with STOP; change that when porting.)
- **Dark theme (default, smoke/night):** bg `#0b0d11`, surface `#161a21`, line `#2a2f3a`, text `#e6e8ec`, dim `#9aa3b2`.
  Dark map chips on the video, like Citizen and Tesla Robotaxi.
- **Sunlight theme:** white background, black text, 2 px borders, bold weights, at least 7:1 contrast. A setting, plus a one-tap toggle in the status bar.
- **Gloves:** touch targets ≥ 56 px with 8 px gaps. STOP ≥ 80 px tall. No hover-only UI, no small icons without a label,
  no pinch needed (map has +/- and **Re-centre** buttons, like Google Maps). Dangerous actions (motors off) keep **hold 1 s**:
  holding is easier than sliding with gloves.
- **Type:** system-ui, base 17 px on phones, `tabular-nums` for distances and times, text scale up to 150 %.
- **Alerts:** person found = toast at the top + sheet count + vibration (Android only; iOS Safari has no Vibration API)
  + optional beep (WebAudio, unlocked by the first tap). Link lost = full-width red banner, sticks disabled, last frame greyed with "last seen 3 s ago".
- No decorative animation; respect `prefers-reduced-motion`.

## 6. Tech

- `dashboard/` (new): Vite + React + TypeScript. No UI kit. Plain CSS with variables for the themes, CSS grid for the layouts.
  Dependencies limited to `react`, `react-dom`, and maybe `react-resizable-panels` for the split divider.
  A web app manifest gives "Add to Home Screen" full screen on iPad and iPhone.
- State: polling loops, as today (`/state` 2 Hz, `/lidar` 5 Hz, map 1 Hz), in one tiny store read with `useSyncExternalStore`.
  No Redux or Zustand. Camera stays `<img src="/camera.mjpg">`. Switch to WebSocket/SSE only if polling proves too slow.
- Components: `StatusBar`, `StopButton`, `CameraView`, `MapView` (port `drawMap` from `lidar_dashboard.html`), `PipFrame`,
  `PeopleSheet`, `StuckBanner`, `ThumbBar`, `Sticks` (port `makeStick` from `controller/index.html`), `ActionsMenu`, `SettingsSheet`.
- Build: `npm run build` → `dashboard/dist`, served by `controller/server.py` (add a static route).
  Dev: `npm run dev -- --host` with a Vite proxy to both Python servers. Keep `node_modules` and the npm cache on D: (`npm config set cache D:\roomgen\.npm-cache`).

## 7. Backend contract (what the servers must give)

| Server | Have | Need |
|---|---|---|
| `controller/server.py` (robot) | `/cmd`, `/action`, `/state`, `/camera.mjpg`, `/lidar`, STOP latch, watchdog | serve `dashboard/dist`; `GET /autonomy` → `{mode, decision, since_s, stuck_s, episode_s}`; `POST /autonomy {op: pause\|resume\|goto_person id\|return_to_entrance\|explore x y}`; a manual `/cmd` sets mode `manual` |
| `perception/lidar_map.py` (laptop) | `/state` (grid, plan, people, robot pose), `/cloud`, `/cmd` ops | run on `--port 8081` (both servers default to **8080**); add `Access-Control-Allow-Origin` or let the dashboard proxy it |
| **SmolVLA on the robot** | **nothing yet**: SmolVLA only runs in the Isaac closed loop (`isaac/procedural_envs.py`) | a robot-side runner that publishes its decision/stuck state and accepts the rung-2 orders. Until then the UI is built against a fake `/autonomy` |

## 8. Build order

1. **Shell** (done 2026-12-04, `dashboard/`): Vite 8 + React 19 + TypeScript, dark and sunlight themes, three layouts picked by
   screen shape (`src/logic.ts` `pickLayout`: phone upright, phone sideways = cockpit, tablet/laptop = split), camera,
   LiDAR map (port of `drawMap`), people ranked lying-first with distance and direction, Pause/Resume AI, Take over, STOP
   (touch-down, Space/Esc). Fed by fake data at first (`src/fake.ts`, replaced by live data in step 2; shapes in `src/types.ts`).
   Checked in the browser at 375x812, 844x390, 1180x820 (sunlight) and 1280x800.
   ```powershell
   cd D:\roomgen\dashboard; npm run dev      # http://localhost:5173 (also on the LAN for a phone)
   cd D:\roomgen\dashboard; npm run check    # typecheck + logic self-check
   ```
2. **Watch** (done 2026-12-04): the dashboard polls the real servers (`src/data.ts`): `controller/server.py` `/state` and
   the new stand-in `/autonomy` (2 Hz), `lidar_map.py` `/state` (1 Hz, `?map=` or the Vite `/map` proxy), camera from
   `/camera.mjpg` (reopens after a drop). Orders: Pause / Resume AI, Take over, Send robot, Return to entrance.
   Alerts (`alertOf` in `src/logic.ts`, one banner, most urgent first): link lost (camera greyed, controls off),
   STOPPED, stuck ≥ 10 s with Take over, battery ≤ 20 % with Return to entrance, calm "slowing" ≥ 5 s; plus a
   "person found" popup for each new confirmed person (Send robot / Later, vibrates on Android). Phone upright: the
   people bar opens a sheet over the map. Server side: STOP also pauses the AI; `controller/server.py` serves `dist/` at `/dash/`;
   `lidar_map.py --demo` (two fake rooms, a third person after 30 s) and CORS on its `/state`.
   Checked in the browser pane against the stub + demo map: all of the above, link loss and recovery (server stopped
   and restarted), cockpit, and `/dash/` with a cross-origin map at 1280x800.
   ```powershell
   # three windows; stop each with Ctrl+C
   wsl -d Ubuntu-24.04 --cd /mnt/d/roomgen -e python3 controller/server.py
   wsl -d Ubuntu-24.04 --cd /mnt/d/roomgen -e .venv/bin/python perception/lidar_map.py --demo --port 8081
   cd D:\roomgen\dashboard; npm run dev      # http://localhost:5173
   ```
3. **Steer + take over** (done 2026-12-04): sticks ported from `controller/index.html` (`src/drive.ts`, `Stick` in
   `src/panels.tsx`): each follows its own finger; `/cmd` at 10 Hz only while held + one zero on release; reset on STOP,
   tab hidden, window blur and when manual driving ends. Upright: one stick (forward + turn). Sideways and tablet/laptop:
   move + turn sticks (or one, Settings). Laptop keys: W A S D, Q E turn, T take over, Space/Esc STOP. "Stand · Sit · More":
   stand, lie down, get up after fall, sit, hello, max speed, **hold 1 s: motors off**. Obstacle distances left/front/right
   from `/lidar` while driving. Orders: Send robot, Return to entrance, **Explore a spot** (tap the map → `explore {x, y}`).
4. **Customize** (done): Settings sheet (gear in the status bar / cockpit): layout per screen shape (`src/settings.ts`,
   `localStorage go2.layout.<upright|cockpit|split>`): Stacked or Side by side, Map focus, Camera focus; which view comes
   first; small window corner. The small window: **tap = swap**, **drag = other corner**. Wide split: drag the divider.
   Panels: people list, obstacle distances, AI decision log, 3D point cloud (wide only). Reset this layout.
5. **Field polish** (done): device prefs (`go2.prefs`): theme, size 100/125/150 % (CSS `zoom`), left/right hand (mirrors the
   thumb bar, the one-hand stick and the cockpit), stick count, max speed, alert sound (beep on person found / stuck; the
   browser allows sound after the first tap). Connection section = the mockup's Connect screen: checks (robot, AI driver,
   LiDAR map, detector), map laptop address, access word; opens by itself when the robot says 403. Web app manifest
   (Add to Home Screen). Not done: Gamepad API, PNG icon for iOS (it uses a screenshot).
6. **Device checks** (done in the browser pane, emulated sizes, stub robot + `--demo` map): 375x812, 844x390, 1180x820,
   1280x800, dark and sunlight, 125 %, left hand; drove with each stick and the keys and read the commands in the server
   log (`vx=+0.39 wz=-0.23`, `wz=+1.00`, `vx=+0.40 wz=+1.00`, each followed by one zero); hold-to-damp (a 0.3 s press does
   nothing, 1 s latches STOPPED); explore tap (`explore {x: 1.52, y: 2.02}`); PiP tap/drag; divider; `/dash/` build.
   **Still to do on real hardware:** iPhone Safari and Android Chrome with real touch and gloves, two thumbs at once,
   in the dark and outdoors, Wi-Fi pulled mid-drive, and the robot side (SmolVLA runner, real Go2 calls in `Robot`).

Done for v1 means: on a phone, the rescuer watches an autonomous run, sees people appear on the map and in the list, gets the stuck alert,
takes over in ≤ 2 taps, hands back, and can hit STOP from any screen in 1 tap.

## 9. Mobbin references

Saved in the private Mobbin collection **"Go2 rescue dashboard – references"** (only Pawel and his Mobbin teammates can open it):
https://mobbin.com/collections/1a20257c-4e72-4061-9da8-7b177e409762/mobile/screens

| Take from | For |
|---|---|
| [WhatsApp call](https://mobbin.com/screens/7f3446e8-8426-4561-93fa-7453609bcee0), [Gmail Meet](https://mobbin.com/screens/c4885495-c83b-475e-ab70-a7df3cf9626d) | full-bleed main view + PiP; control pill with a red "end" (= STOP) |
| [inDrive](https://mobbin.com/screens/4f3526c8-d63f-43a7-aaa2-22d9822b6f17), [DoorDash](https://mobbin.com/screens/845105d1-bd98-469f-8d16-1d38829fcc56) | map + bottom sheet with a progress line (people sheet, mission progress) |
| [Google Maps nav](https://mobbin.com/screens/a4af176b-89ed-4984-9c3f-e652ec03ed21) | round floating map buttons, **Re-centre**, bottom bar with a red Exit |
| [Tesla Robotaxi](https://mobbin.com/screens/e0f2eaab-b059-4f3d-a0ca-99e308526c67), [Citizen](https://mobbin.com/screens/06924ec0-917d-492d-933c-4d351b9fefd8) | dark map, status toast, telemetry chips (heading, speed, ETA) |
| [Tesla route](https://mobbin.com/screens/f514ed86-c953-4159-a7f6-2a1790d7f0de) | "Send to car" = **Go to person** order |
| [Oura trail](https://mobbin.com/screens/56fdddee-5ee8-4120-9232-26d920b584ed) | the robot's breadcrumb trail on the map, layer button |
| [Tesla controls](https://mobbin.com/screens/4192225f-7091-4300-95e6-d9cf953072e1) | top-down vehicle with readings around it (proximity panel) + action row |
| [Rivian controls](https://mobbin.com/screens/88145445-c530-44fd-ab96-a6c77c3e186c), [Mercedes](https://mobbin.com/screens/2afbf202-bdde-4842-aa60-b6b1a2184123) | big labelled action tiles, reorderable "Customise" |
| [DoorDash SOS](https://mobbin.com/screens/5f829794-614d-4369-babc-c961c9923e70), [Lyft ADT](https://mobbin.com/screens/9957b9d1-86d7-45c3-92fe-814a41e54553) | confirm-by-gesture for dangerous actions |
| [Xero](https://mobbin.com/screens/4e8528b4-dcab-4a06-a22c-b415b0a8e4da), [Aboard](https://mobbin.com/screens/e903329c-269e-47fb-955f-52dd40c2b6b0), [Jira](https://mobbin.com/screens/cd388882-e8d7-4976-bc18-a2e31085a015) | layouts per screen size, edit mode with Done pill, layout preset picker |
| [Felt](https://mobbin.com/screens/58a17ddb-ae85-48cf-96d8-aa8c632517d7), [Felt + table](https://mobbin.com/screens/d6bb0004-32d3-48c9-a2c1-bc2e77663bf3), [Uber Eats web](https://mobbin.com/screens/fbbc20da-52f8-4211-b0ea-a0bedf3fd0f6) | laptop: full map with floating side cards, selected-item popover, list under the map |

Added after comparing directions: [Runna](https://mobbin.com/screens/6593d4ad-3afe-4795-8b46-a23056393891) (current / up next card),
[Forest](https://mobbin.com/screens/3e81837a-4285-418d-90fa-8572fa91cf4e) (pause + stop pair),
[Strava](https://mobbin.com/screens/87b6fc43-9486-431c-917b-65bb030431ff) (one big button over a live map),
[Kino](https://mobbin.com/screens/4effc95b-ba06-4ee7-b1d4-5ad971cab066) (readouts over a camera view),
[Abode](https://mobbin.com/screens/268a7cd5-6514-4b78-bbab-82acfd955b5a), [Yubo](https://mobbin.com/screens/f249e428-0156-45d5-9369-fe46f36dd593) (people on a map + list),
[Circle](https://mobbin.com/screens/5ed5126a-b7dd-4c39-9593-52e10cbf72b8) (big video + control bar).

Research behind the hybrid:
- Rescue-robot competition studies split interfaces into video-centric and map-centric. Video-centric gave better awareness of
  the surroundings, map-centric of where the robot is, and operators spent about 30 % of their time re-acquiring awareness
  ([MITRE 06-1114](https://mitre.org/sites/default/files/pdf/06_1114.pdf), [DTIC ADA456128](https://apps.dtic.mil/sti/pdfs/ADA456128.pdf)). So: camera first, map always visible.
- Take-over requests work better with an early, calm warning before the actual request ([arXiv 2409.08253](https://arxiv.org/html/2409.08253v2)).
- Spot's tablet app: status bar, STOP, camera view, two joysticks ([user guide](https://www.generationrobots.com/media/spot-boston-dynamics/spot-user-guide-r2.0-va.pdf));
  DJI Pilot 2 shrinks map or camera into a corner and swaps them with a tap.

Using it later: in a Claude session, say *"use my Mobbin collection Go2 rescue dashboard – references"*. Claude reads it
(screens + any comments you add on Mobbin) before building a screen. Mobbin has **no drone or robot apps**, so search for the closest
pattern instead: ride tracking, video-call PiP, car remote controls, SOS, editable dashboards. Queries for "drone live camera
controls" and "robot vacuum map" returned nothing.

## 10. Enhancing today's look (2026-12-10)

Decided with Pawel: no new skins (Instrument, Field kit, Signal, Tiles, Wayfinding and Broadcast were tried and dropped).
Keep today's layout, colours, font and behaviour and polish them. Built and checked in `dashboard-enhanced/`, a copy of
`dashboard/` on port 5174 (`bash dashboard-enhanced/run_demo_mac.sh`); `dashboard/` itself is unchanged until this is
approved. Canvas with the reasoning: https://claude.ai/artifact/KCKHUsbc7qppDL2AUKYU41 (private).

| # | Enhancement | Where | Checked (stub robot + demo map, 5174 next to 5173) |
|---|---|---|---|
| 1 | One shape rule: 8 px small labels, 12 px controls and rows, 16 px cards, bar buttons and STOP | `styles.css` | buttons and cards use only 12 and 16 px |
| 2 | No glass: the people card loses its blur; shadows tinted with the slate ground | `styles.css` | blur gone, dark theme looks as before |
| 3 | Pressed state: every button darkens and moves down 1 px while pressed, STOP included (a state, not an animation) | `styles.css` | rule active on all buttons |
| 4 | Sunlight map: black edge on the yellow path, people and entrance (was about 1.4:1 on white) | `MapView.tsx` | side by side with today in sunlight |
| 5 | Glove targets: icon buttons and people chips take taps 4 px around them (56 px) without moving | `styles.css` | a tap 3 px outside the gear hits it; buttons 10 px apart keep their own taps |

**Readability and layout pass (2026-12-10), copied into `dashboard/` the same day** (old source kept in
`backups/dashboard-src-2026-12-10/`; `dist/` rebuilt). Text is 13 px or larger (secondary 14, main buttons 15, phone body 17).
Four test agents, each on its own stub robot + demo map (`bash dashboard-enhanced/test_stack.sh N`: robot 809N, map 819N, app
518N), checked phone upright, phone sideways, tablet (`?touch=1` fakes a touch screen on a desktop browser) and laptop at
100/125/150 %, both hands, dark and sunlight, in every state; 81 findings in round 1, fixed and re-checked over up to four rounds.
Main rules that came out of it: STOP and its bar stay above every backdrop, banner and stick, and an open sheet ends before
them; Size is capped where a layout would lose its room (sideways phone at least 320 px tall, a laptop window stays split);
sizes that use `vw` divide by the zoom; the camera box never takes its size from the video frame; the tablet's STOP column
keeps its x and width in every mode and is the widest thing in its bar; sunlight graphics and the focus ring reach 3:1.
Drive sticks follow the joystick reference: rounded-square pad with direction ticks, two-level knob, centre ring amber while held.
The last round also fixed a camera bug that was already in the old code: every link drop left the previous MJPEG stream
open, and after about six drops the browser's per-host connection limit was full (NO LINK for good, STOP queued behind them);
`CameraView` now closes the old stream. Sideways, the person-found toast waits while you drive so it never lands on the stick.
Known limits: at 150 % on 360-375 px phones the map is small while driving; the people list shows about one card on short
landscape tablets; keyboard driving does not move the on-screen knobs.

Still to do from section 5: posture as icon + label, 17 px base text on phones, a slow pulse on a lying person (still under
reduced motion), one icon stroke. Not checked: tablet layout, driving with sticks, real phones and gloves.

**Room look for the LiDAR (2026-12-10), copied into `dashboard/` the same day** (old files in `backups/dashboard-src-2026-12-10-before-room-look/`; `dist/` rebuilt). `lidar_map.py` (both copies) adds `view.grid.top`:
the highest point per 10 cm cell in cm above the floor (ceiling over 1.8 m left out); the robot pilot ignores it. The 2D map
shades obstacles by that height (10 cm faint, 70 cm and up today's obstacle colour) and gives them a drop shadow, so desks and
walls stand out from knee-high clutter; old map laptops without `top` draw as before. The 3D panel draws each 5 cm voxel as a
block its true size on screen, the floor slate grey, things above it coloured by height (under ~40 cm blended toward the floor),
with eye-dome lighting (depth-edge shading). About 10 ms per redraw in the panel. Checked on the 9 Dec lab map and the demo,
dark and sunlight. The Go2 voxel map stops at about 1 m, so walls cannot be told from desks by height alone.
