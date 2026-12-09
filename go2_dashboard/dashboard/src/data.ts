// Live data: polls controller/server.py (/state, /autonomy, /lidar while driving) and perception/lidar_map.py (/state),
// sends orders. ?t=TOKEN (as controller/index.html) and ?map=http://LAPTOP:8081 are remembered on this device.
import { useSyncExternalStore } from 'react';
import type { Autonomy, ControllerState, Dash, MapState } from './types.ts';
import { modeOf, nearest } from './logic.ts';

const q = new URLSearchParams(location.search);
for (const k of ['t', 'map']) {
  const v = q.get(k);
  if (v !== null) localStorage.setItem(`go2.${k}`, v);
}
export const TOKEN = localStorage.getItem('go2.t') ?? '';
export const MAP = localStorage.getItem('go2.map') || (import.meta.env.DEV ? '/map' : ''); // dev: Vite proxies /map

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
  log: [],
  near: null,
  map: { robot: null, status: MAP ? 'connecting to the map laptop…' : 'No map laptop set: Settings › Connection', view: null },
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

every(500, async () => {
  try {
    const ctrl = await getJSON<ControllerState>(api('/state'));
    set((s) => ({ ...s, ctrl, link: true, denied: false, camKey: s.link ? s.camKey : s.camKey + 1 }));
  } catch (e) {
    const denied = (e as { status?: number }).status === 403;
    set((s) => (s.link || s.denied !== denied ? { ...s, link: false, denied } : s));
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
      const m = await getJSON<MapState>(`${MAP}/state`);
      set((s) => ({ ...s, map: m })); // view only turns null again after "New map from here"
    } catch {
      set((s) => ({ ...s, map: { ...s.map, status: `map laptop not reachable (${MAP})` } }));
    }
  });
}

async function post(path: string, body: object): Promise<boolean> {
  try {
    const r = await fetch(api(path), {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: AbortSignal.timeout(1500),
    });
    const j = await r.json();
    set((s) => ({ ...s, ctrl: { ...s.ctrl, stopped: j.stopped ?? s.ctrl.stopped }, auto: j.autonomy ?? s.auto }));
    return r.ok && j.ok !== false;
  } catch {
    return false;
  }
}
/** lidar_map.py /cmd: save, reset (new map from here, old one saved first), clear (detected people). */
export async function mapCmd(op: 'save' | 'reset' | 'clear'): Promise<{ saved?: string | null } | null> {
  try {
    const r = await fetch(`${MAP}/cmd`, { method: 'POST', body: JSON.stringify({ op }), signal: AbortSignal.timeout(10000) });
    return r.ok ? await r.json() : null;
  } catch {
    return null;
  }
}

const order = (op: string, extra: object = {}) => post('/autonomy', { op, ...extra });
const resume = () => post('/action', { name: 'resume' }); // clears the STOP latch; the server keeps the AI paused

export const act = {
  stop: () => {
    set((s) => ({ ...s, ctrl: { ...s.ctrl, stopped: true, moving: false } })); // show it at once
    void post('/action', { name: 'stop' });
  },
  pauseAI: () => void order('pause'),
  resumeAI: async () => void ((await resume()) && order('resume')),
  takeOver: async () => void ((await resume()) && order('manual')),
  goTo: async (id: number) => void ((await resume()) && order('goto_person', { id })),
  returnHome: async () => void ((await resume()) && order('return_to_entrance')),
  explore: async (x: number, y: number) => void ((await resume()) && order('explore', { x, y })),
  /** Posture and motors-off actions of controller/server.py (stand_up, lie_down, recovery, sit, hello, damp). */
  action: (name: string) => void post('/action', { name }),
  drive: (c: { vx: number; vy: number; wz: number }) => void post('/cmd', c),
};
