// Live data: polls controller/server.py (/state, /autonomy, /lidar while driving) and perception/lidar_map.py (/state),
// sends orders. ?t=TOKEN (as controller/index.html) is remembered on this device. The map comes through the same server
// at /map (controller/server.py passes it on; dev: Vite); ?map=http://LAPTOP:8081 picks another map laptop instead.
import { useSyncExternalStore } from 'react';
import type { Autonomy, ControllerState, Dash, MapState, Searched } from './types.ts';
import { modeOf, nearest } from './logic.ts';

const q = new URLSearchParams(location.search);
for (const k of ['t', 'map']) {
  const v = q.get(k);
  if (v !== null) localStorage.setItem(`go2.${k}`, v);
}
export const TOKEN = localStorage.getItem('go2.t') ?? '';
export const MAP = localStorage.getItem('go2.map') || '/map';

/** Save the connection and start over with it. */
export function setConnection(map: string, token: string) {
  localStorage.setItem('go2.map', map.trim().replace(/\/+$/, ''));
  localStorage.setItem('go2.t', token);
  location.replace(location.pathname); // drop ?t=/?map= so the saved values win
}

export const api = (p: string) => (TOKEN ? `${p}${p.includes('?') ? '&' : '?'}t=${encodeURIComponent(TOKEN)}` : p);

let state: Dash = {
  link: false,
  denied: false,
  camKey: 0,
  ctrl: { stopped: false, moving: false, robot: { link: '', posture: '', battery: null } },
  auto: null,
  searched: null,
  log: [],
  near: null,
  map: { robot: null, status: MAP ? 'connecting to the map laptop…' : 'No map laptop set: Settings › Connection', view: null },
  refused: false,
};
const listeners = new Set<() => void>();
function set(next: (s: Dash) => Dash) {
  const n = next(state);
  if (n !== state) {
    state = n;
    listeners.forEach((l) => l());
  }
}
const subscribe = (l: () => void) => (listeners.add(l), () => void listeners.delete(l));
export const useDash = (): Dash => useSyncExternalStore(subscribe, () => state);
export const driving = () => state.link && ['manual', 'noai'].includes(modeOf(state));

async function getJSON<T>(url: string): Promise<T> {
  const r = await fetch(url, { cache: 'no-store', signal: AbortSignal.timeout(1500) });
  if (!r.ok) throw Object.assign(new Error(`${url}: ${r.status}`), { status: r.status });
  return r.json();
}
function every(ms: number, fn: () => Promise<void>) {
  const run = () => fn().finally(() => setTimeout(run, ms));
  void run();
}

export const LINK_LOST_MS = 3000; // no answer this long = link lost; one late answer on Wi-Fi is not (the robot's own
let lastOk = 0;                   // watchdog still stops it 0.5 s after the sticks go quiet)
every(500, async () => {
  try {
    const ctrl = await getJSON<ControllerState>(api('/state'));
    lastOk = Date.now();
    set((s) => ({ ...s, ctrl, link: true, denied: false, camKey: s.link ? s.camKey : s.camKey + 1 }));
  } catch (e) {
    const denied = (e as { status?: number }).status === 403;
    if (denied || Date.now() - lastOk > LINK_LOST_MS) set((s) => (s.link || s.denied !== denied ? { ...s, link: false, denied } : s));
  }
});
every(500, async () => {
  try {
    const auto = await getJSON<Autonomy>(api('/autonomy'));
    set((s) => ({
      ...s, auto,
      log: s.log[0]?.decision === auto.decision ? s.log : [{ t: Date.now(), decision: auto.decision }, ...s.log].slice(0, 20),
    }));
  } catch {
    set((s) => (s.auto ? { ...s, auto: null } : s));
  }
});
every(2000, async () => { // what the AI has searched, drawn on the map
  if (!state.auto) return void set((s) => (s.searched ? { ...s, searched: null } : s));
  try {
    const searched = await getJSON<Searched>(api('/ai/searched'));
    set((s) => ({ ...s, searched }));
  } catch {
    set((s) => (s.searched ? { ...s, searched: null } : s));
  }
});
every(200, async () => { // obstacle distances, only while someone drives by hand
  if (!driving()) return void set((s) => (s.near ? { ...s, near: null } : s));
  try {
    const { points } = await getJSON<{ points: [number, number][] }>(api('/lidar'));
    set((s) => ({ ...s, near: nearest(points) }));
  } catch {
    set((s) => (s.near ? { ...s, near: null } : s));
  }
});
if (MAP) {
  every(1000, async () => {
    try {
      const m = await getJSON<MapState>(api(`${MAP}/state`));
      set((s) => ({ ...s, map: m })); // view only turns null again after "New map from here"
    } catch {
      set((s) => ({ ...s, map: { ...s.map, status: `map laptop not reachable (${MAP})` } }));
    }
  });
}

async function post(path: string, body: object, ms = 1500): Promise<boolean> {
  try {
    const r = await fetch(api(path), {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: AbortSignal.timeout(ms),
    });
    const j = await r.json();
    set((s) => ({ ...s, ctrl: { ...s.ctrl, stopped: j.stopped ?? s.ctrl.stopped }, auto: j.autonomy ?? s.auto }));
    return r.ok && j.ok !== false;
  } catch {
    return false;
  }
}
/** AI speed, 0.5-2 times the pilot's 0.3 m/s / 0.5 rad/s; the obstacle stop distances stay. */
export const aiSpeed = (speed: number) => post('/ai/speed', { speed });

/** lidar_map.py /cmd: save, reset (new map from here, old one saved first), clear (detected people). */
export async function mapCmd(op: 'save' | 'reset' | 'clear'): Promise<{ saved?: string | null } | null> {
  try {
    const r = await fetch(api(`${MAP}/cmd`), { method: 'POST', body: JSON.stringify({ op }), signal: AbortSignal.timeout(10000) });
    return r.ok ? await r.json() : null;
  } catch {
    return null;
  }
}

// 5 s, not the polls' 1.5 s: lab Wi-Fi answers took up to 1.9 s (10 Dec), and Send robot then ordered nothing, silently
const order = (op: string, extra: object = {}) => post('/autonomy', { op, ...extra }, 5000);
const resume = () => post('/action', { name: 'resume' }, 5000); // clears the STOP latch; the server keeps the AI paused
let refusedTimer = 0;
/** An AI order that got no answer or was turned down: the banner says so for 5 s. */
const told = (ok: boolean) => {
  if (ok) return;
  set((s) => ({ ...s, refused: true }));
  clearTimeout(refusedTimer);
  refusedTimer = window.setTimeout(() => set((s) => ({ ...s, refused: false })), 5000);
};

export const act = {
  stop: () => {
    set((s) => ({ ...s, ctrl: { ...s.ctrl, stopped: true, moving: false } })); // show it at once
    void post('/action', { name: 'stop' });
  },
  pauseAI: async () => told(await order('pause')),
  resumeAI: async () => told((await resume()) && (await order('resume'))),
  /** Start search: the dog stands at the entrance. New map from here (the old one is saved first), then search it all. */
  startSearch: async () => told(!!(await mapCmd('reset')) && (await resume()) && (await order('start'))),
  takeOver: async () => told((await resume()) && (await order('manual'))),
  goTo: async (id: number) => told((await resume()) && (await order('goto_person', { id }))),
  returnHome: async () => told((await resume()) && (await order('return_to_entrance'))),
  explore: async (x: number, y: number) => told((await resume()) && (await order('explore', { x, y }))),
  /** Posture and motors-off actions of controller/server.py (stand_up, lie_down, recovery, sit, hello, damp). */
  action: (name: string) => void post('/action', { name }),
  drive: (c: { vx: number; vy: number; wz: number }) => void post('/cmd', c),
};
