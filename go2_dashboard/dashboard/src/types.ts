// Shapes of what the Python servers send. Keep in step with them.

/** controller/server.py GET /state */
export type ControllerState = {
  stopped: boolean;
  moving: boolean;
  robot: { link: string; posture: string; battery: number | null };
};

/** controller/server.py GET /autonomy (stub there until the robot-side SmolVLA runner exists). */
export type Autonomy = {
  mode: 'auto' | 'paused' | 'manual';
  decision: string; // SmolVLA action, e.g. FRONTIER_2, APPROACH_PERSON
  since_s: number;
  stuck_s: number; // seconds without progress
  episode_s: number;
  searched?: number; // share of the reachable floor the camera has seen (controller/pilot.py)
  speed?: number; // AI speed, times 0.3 m/s / 0.5 rad/s (POST /ai/speed)
};

/** perception/lidar_map.py GET /state, only the parts the dashboard reads. */
export type Person = { id: number; x: number; y: number; posture: string; score?: number; hits: number; how: string };
export type MapView = {
  grid: { w: number; h: number; res: number; ox: number; oy: number; data: string; top?: string }; // data: base64 uint8, 0 unmapped .. 4 obstacle, row 0 = lowest y; top: highest point per cell, cm above the floor
  start: [number, number];
  plan: { order: number[]; path: [number, number][]; legs: number[]; total: number; unreachable: number[]; note: string };
  people: Person[];
};
export type MapState = {
  robot: [number, number, number] | null; status: string; view: MapView | null;
  version?: number; dets?: number; // version bumps when the 3D cloud changes; dets = detector messages received
  clouds?: number; cloud_age?: number | null; // LiDAR clouds merged so far, seconds since the last one
};

/** controller/server.py GET /ai/searched: floor the AI's camera has seen (grid like the map's, 1 = searched), its route. */
export type Searched = {
  w: number; h: number; res: number; ox: number; oy: number; data: string;
  path: [number, number][]; goal: [number, number] | null; searched: number;
};

export type Dash = {
  link: boolean; // controller /state answered within the last poll
  denied: boolean; // controller said 403: wrong or missing access word
  camKey: number; // bumps when the link comes back, to reopen the camera stream
  ctrl: ControllerState;
  auto: Autonomy | null; // null: no answer from /autonomy
  searched: Searched | null; // null: no AI or no search yet
  log: { t: number; decision: string }[]; // AI decisions seen, newest first
  near: { front: number; left: number; right: number; back: number } | null; // from /lidar while driving by hand
  map: MapState;
  refused: boolean; // the last AI order (Send robot, Start search, ...) got no answer or was turned down: shown for 5 s
};
export type Theme = 'dark' | 'sunlight';
