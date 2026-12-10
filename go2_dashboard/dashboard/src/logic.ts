// Pure helpers (no DOM), checked by logic.check.ts.
import type { Dash, Person } from './types.ts';

export type Layout = 'upright' | 'cockpit' | 'split' | 'tablet';

/** Phone upright = stacked, phone sideways = cockpit, tablet/laptop = split. */
/** w, h: CSS px left after Settings › Size, so 125 % on an iPad can drop to a phone layout instead of squeezing the grid. */
export function pickLayout(w: number, h: number, touch = false): Layout {
  // iPad either way up; a narrow Split View window gets a phone layout. Never the laptop split on touch: its sticks cover the video
  if (touch) return w >= 600 && h >= 600 ? 'tablet' : w > h ? 'cockpit' : 'upright';
  if (w >= 900 && h >= 500) return 'split';
  return w > h ? 'cockpit' : 'upright';
}

export type Mode = 'auto' | 'paused' | 'manual' | 'stopped' | 'nolink' | 'noai';

export function modeOf(d: Pick<Dash, 'link' | 'ctrl' | 'auto'>): Mode {
  if (!d.link) return 'nolink';
  if (d.ctrl.stopped) return 'stopped';
  return d.auto ? d.auto.mode : 'noai';
}

export const SLOWING_S = 5, STUCK_S = 10, LOW_BATTERY = 20;
export type AlertKind = 'nolink' | 'stopped' | 'stuck' | 'battery' | 'slowing';

/** The one banner to show, most urgent first. Warns in two steps: calm "slowing", then "stuck" with Take over. */
export function alertOf(d: Pick<Dash, 'link' | 'ctrl' | 'auto'>): AlertKind | null {
  const m = modeOf(d), stuck = m === 'auto' ? d.auto?.stuck_s ?? 0 : 0, bat = d.ctrl.robot.battery;
  if (m === 'nolink' || m === 'stopped') return m;
  if (stuck >= STUCK_S) return 'stuck';
  if (bat != null && bat <= LOW_BATTERY) return 'battery';
  if (stuck >= SLOWING_S) return 'slowing';
  return null;
}

// ---------------------------------------------------------------- manual driving

export type DriveInput = { move: [number, number]; turn: number; one: [number, number]; keys: Set<string> };
export const DEAD = 0.08; // stick dead zone, fraction of full deflection
export const TURN = 1.0; // rad/s at full turn, as controller/index.html
const dz = (a: number) => (Math.abs(a) < DEAD ? 0 : a);
const clamp1 = (a: number) => Math.max(-1, Math.min(1, a));
const key = (k: Set<string>, plus: string, minus: string) => Number(k.has(plus)) - Number(k.has(minus));

/** Sticks (screen: x right, y down, -1..1) and W A S D / Q E keys -> robot velocity: vx forward, vy left (m/s),
 *  wz counter-clockwise (rad/s). `move` = forward + strafe, `turn` = horizontal turn stick,
 *  `one` = one-hand stick: forward + turn, no strafe. */
export function toCmd(i: DriveInput, speed: number): { vx: number; vy: number; wz: number } {
  const fwd = clamp1(-dz(i.move[1]) - dz(i.one[1]) + key(i.keys, 'KeyW', 'KeyS'));
  const left = clamp1(-dz(i.move[0]) + key(i.keys, 'KeyA', 'KeyD'));
  const ccw = clamp1(-dz(i.turn) - dz(i.one[0]) + key(i.keys, 'KeyQ', 'KeyE'));
  return { vx: fwd * speed + 0, vy: left * speed + 0, wz: ccw * TURN + 0 }; // + 0: no -0 in the JSON
}

export type Near = { front: number; left: number; right: number; back: number };

/** Nearest obstacle (m) per 90-degree sector from controller /lidar points (robot frame: x forward, y left). */
export function nearest(points: [number, number][]): Near {
  const n: Near = { front: Infinity, left: Infinity, right: Infinity, back: Infinity };
  for (const [x, y] of points) {
    const a = (Math.atan2(y, x) * 180) / Math.PI, d = Math.hypot(x, y);
    const k = Math.abs(a) <= 45 ? 'front' : a > 45 && a < 135 ? 'left' : a < -45 && a > -135 ? 'right' : 'back';
    n[k] = Math.min(n[k], d);
  }
  return n;
}

/** Grid fitted into a canvas (device px), as lidar_dashboard.html: world <-> canvas, both ways. */
export function fitGrid(g: { w: number; h: number; res: number; ox: number; oy: number }, cw: number, ch: number, top = 0) {
  const s = Math.min(cw / g.w, (ch - top) / g.h), offX = (cw - g.w * s) / 2, offY = top + (ch - top - g.h * s) / 2; // top: kept clear
  return {
    s, offX, offY,
    X: (x: number) => offX + ((x - g.ox) / g.res) * s,
    Y: (y: number) => offY + (g.h - (y - g.oy) / g.res) * s, // row 0 = lowest y
    toWorld: (px: number, py: number): [number, number] => [g.ox + ((px - offX) / s) * g.res, g.oy + (g.h - (py - offY) / s) * g.res],
  };
}

/** First confirmed person (hand-placed, or seen in 3+ frames, like lidar_map's MIN_HITS) not in `seen`. */
export function newPerson(people: Person[], seen: Set<number>): Person | undefined {
  return people.find((p) => !seen.has(p.id) && (p.how === 'manual' || p.hits >= 3));
}

const ACTIONS: Record<string, string> = {
  APPROACH_PERSON: 'Approaching a person', STOP_AND_REPORT: 'Reporting a person',
  RETURN_TO_ENTRANCE: 'Returning to entrance', TURN_LEFT_45: 'Turning left', TURN_RIGHT_45: 'Turning right',
  // controller/pilot.py
  READY: 'Ready: dog at the entrance, press Start search', SEARCH: 'Searching', EXPLORE_HERE: 'Exploring the tapped spot',
  EXPLORED: 'At the tapped spot', AT_ENTRANCE: 'At the entrance', NO_MAP_POSITION: 'Waiting for the map position',
  SEARCH_COMPLETE: 'Search done: back at the entrance',
  NO_ROUTE: 'No way through: drive closer by hand',
};

/** SmolVLA action name -> words for the status bar. */
export function describe(decision: string): string {
  const f = /^FRONTIER_(\d+)$/.exec(decision);
  return f ? `Exploring frontier ${f[1]}` : ACTIONS[decision] ?? decision;
}

export function clock(s: number): string {
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
}

/** Distance (m) and bearing (rad, 0 = straight ahead, + = to the left) from the robot pose to a person. */
export function relative(p: { x: number; y: number }, robot: [number, number, number]): { dist: number; bearing: number } {
  const dx = p.x - robot[0], dy = p.y - robot[1];
  let b = Math.atan2(dy, dx) - robot[2];
  b = Math.atan2(Math.sin(b), Math.cos(b)); // wrap to -pi..pi
  return { dist: Math.hypot(dx, dy), bearing: b };
}

export type Seen = Person & { dist: number | null; bearing: number | null };

/** Need of help, as perception/lidar_map.py SEVERITY (its rescue order): standing 0, sitting 1, lying 2; unknown 1. */
export const severity = (p: { posture: string }): 0 | 1 | 2 => (p.posture === 'lying' ? 2 : p.posture === 'standing' ? 0 : 1);
/** People colour per severity on the map canvas; styles.css .sev1/.sev2 set the same for the rest of the UI. */
export const HELP = ['#ffd23f', '#ff8a1f', '#ff3b30'];

/** Most need of help first (lying, sitting, standing), then nearest first. */
export function rankPeople(people: Person[], robot: [number, number, number] | null): Seen[] {
  return people
    .map((p) => ({ ...p, ...(robot ? relative(p, robot) : { dist: null, bearing: null }) }))
    .sort((a, b) => severity(b) - severity(a) || (a.dist ?? 1e9) - (b.dist ?? 1e9));
}
