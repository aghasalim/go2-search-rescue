// Pieces shared by the three layouts.
import { useEffect, useRef, useState, useSyncExternalStore, type PointerEvent as PE, type ReactNode } from 'react';
import type { Dash, MapState, Person, Theme } from './types.ts';
import { alertOf, clock, describe, LOW_BATTERY, modeOf, newPerson, severity, type Mode, type Seen } from './logic.ts';

/** The AI paused itself because a task ended (controller/pilot.py): say which. */
const ENDED = new Set(['SEARCH_COMPLETE', 'STOP_AND_REPORT', 'AT_ENTRANCE', 'EXPLORED', 'READY', 'NO_ROUTE']); // said in the header while paused
import { act, api, mapCmd } from './data.ts';
import { input, onReset, resetSticks, stopNow } from './drive.ts';
import { getPrefs, pointerRect, setPrefs } from './settings.ts';

export const MODE_LABEL: Record<Mode, string> = {
  auto: 'AUTO', paused: 'PAUSED', manual: 'MANUAL', stopped: 'STOPPED', nolink: 'NO LINK', noai: 'NO AI',
};

export function headline(d: Dash): [string, string] {
  switch (modeOf(d)) {
    case 'nolink': return ['Reconnecting…', 'no answer from the robot'];
    case 'stopped': return ['Stopped', 'stays still until you choose'];
    case 'manual': return ['You are driving', 'AI paused'];
    case 'paused': return [ENDED.has(d.auto?.decision ?? '') ? describe(d.auto!.decision) : 'AI paused', 'robot waits for you'];
    case 'noai': return ['Drive by hand', 'no AI driver connected'];
    default: {
      const a = d.auto!, searched = a.searched != null ? ` · ${Math.round(a.searched * 100)}% searched` : '';
      return [describe(a.decision), `${clock(a.episode_s)}${searched} · ${a.decision}`]; // clock first: a narrow bar cuts the code, not the time
    }
  }
}

/** The two buttons beside STOP, by mode. While you drive, the right one opens the posture / motors-off menu.
 *  Before a search and after one is done the left one is Start search (new map, entrance = where the dog stands). */
export function sideButtons(m: Mode, onMore: () => void, decision = '') {
  const left = m === 'noai' ? null // no AI to pause or resume: STOP gets the room
    : m === 'auto' ? { label: 'Pause AI', cls: 'btn', on: act.pauseAI }
    : m === 'paused' && (decision === 'READY' || decision === 'SEARCH_COMPLETE') ? { label: 'Start search', cls: 'btn go', on: act.startSearch }
    : { label: m === 'manual' ? 'Hand back to AI' : 'Resume AI', cls: 'btn go', on: act.resumeAI };
  const right = m === 'manual' || m === 'noai' ? { label: 'Stand\u00a0· Sit\u00a0· More', cls: 'btn', on: onMore } // breaks after a dot, not before
    : { label: m === 'stopped' ? 'Drive by hand' : 'Take over', cls: 'btn', on: act.takeOver };
  return { left, right, off: m === 'nolink', leftOff: m === 'nolink' };
}

export function ThemeButton({ theme, onTheme }: { theme: Theme; onTheme: () => void }) {
  return (
    <button className="iconbtn theme" onClick={onTheme} aria-label={theme === 'dark' ? 'Switch to sunlight theme' : 'Switch to dark theme'}>
      <svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
        <circle cx="12" cy="12" r="4.5" /><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M4.9 19.1l1.8-1.8M17.3 6.7l1.8-1.8" />
      </svg>
    </button>
  );
}

export function LinkDot({ ok }: { ok: boolean }) {
  return <span className={`dot ${ok ? '' : 'bad'}`} role="img" aria-label={ok ? 'Link to robot: connected' : 'Link to robot: lost'} />;
}

/** The robot's battery: an icon filled to the level (amber at 40 % and below, red from the low-battery alert) and the number. */
export function Battery({ pct }: { pct: number }) {
  const w = (18 * Math.min(Math.max(pct, 0), 100)) / 100;
  return (
    <span className={`battery ${pct <= LOW_BATTERY ? 'low' : pct <= 40 ? 'mid' : ''}`} role="img" aria-label={`Robot battery ${pct}%`} title="Robot battery">
      <svg viewBox="0 0 28 14" aria-hidden="true">
        <rect x="1" y="1" width="23" height="12" rx="3" fill="none" stroke="currentColor" strokeWidth="2" />
        <rect x="25" y="4.5" width="2.5" height="5" rx="1" fill="currentColor" />
        <rect className="lvl" x="3.5" y="3.5" width={w} height="7" rx="1.5" />
      </svg>
      {pct}%
    </span>
  );
}

export function GearButton({ onClick }: { onClick: () => void }) {
  return (
    <button className="iconbtn" onClick={onClick} aria-label="Customize layout and connection">
      <svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
        <path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12" /><circle cx="16" cy="6" r="2" /><circle cx="10" cy="12" r="2" /><circle cx="18" cy="18" r="2" />
      </svg>
    </button>
  );
}

export function StatusBar({ d, theme, onTheme, onSettings, children }:
  { d: Dash; theme: Theme; onTheme: () => void; onSettings: () => void; children?: ReactNode }) {
  const m = modeOf(d), [title, sub] = headline(d), bat = d.ctrl.robot.battery;
  return (
    <header className="status">
      <LinkDot ok={d.link} />
      <span className={`mode ${m}`}>{MODE_LABEL[m]}</span>
      <span className="title" aria-live="polite"><b>{title}</b><small>{sub}</small></span>
      {children}
      {bat != null && d.link && <Battery pct={bat} />}
      <ThemeButton theme={theme} onTheme={onTheme} />
      <GearButton onClick={onSettings} />
    </header>
  );
}

const onVisibility = (f: () => void) => (document.addEventListener('visibilitychange', f), () => document.removeEventListener('visibilitychange', f));

/** MJPEG from the robot; reopens after an error or when the link comes back. Greyed with the last frame when the link is lost.
 *  Closed while the page is hidden (another tab or app, screen locked): an old tab must not hold a stream and a connection. */
export function CameraView({ d, children }: { d: Dash; children?: ReactNode }) {
  const hidden = useSyncExternalStore(onVisibility, () => document.hidden);
  const [retry, setRetry] = useState(0), k = `${d.camKey}.${retry}.${hidden}`, img = useRef<HTMLImageElement>(null);
  useEffect(() => { // a removed <img> keeps its MJPEG stream open: close it, or after a few link drops the browser's
    const el = img.current; // per-host connection limit is full and every poll (STOP too) waits behind them
    return () => { if (el) el.src = ''; };
  }, [k]);
  return (
    <div className={`camera ${d.link ? '' : 'frozen'}`}>
      <img key={k} ref={img} src={hidden ? undefined : api(`/camera.mjpg?k=${k}`)} alt="Robot front camera" draggable={false}
        onError={() => d.link && setTimeout(() => setRetry((n) => n + 1), 2000)} />
      {!d.link && <span className="chip lastframe">Last frame · link lost</span>}
      {children}
    </div>
  );
}

/** STOP fires on touch-down, not on release (as in controller/index.html). */
export function StopButton() {
  // onClick only for the keyboard (detail 0), so a tap sends one stop, not two
  return <button className="stop" onPointerDown={stopNow} onClick={(e) => e.detail === 0 && stopNow()}>STOP</button>;
}

export function Controls({ d, onMore, stick, stopLast = false }: { d: Dash; onMore: () => void; stick?: ReactNode; stopLast?: boolean }) {
  const { left, right, off, leftOff } = sideButtons(modeOf(d), onMore, d.auto?.decision);
  if (stick) { // phone upright, driving by hand: stick under the thumb, STOP stays in the middle, the other buttons stack opposite
    return (
      <nav className="controls driving" aria-label="Robot controls">
        <div className="side">
          {left && <button className={left.cls} disabled={leftOff} onClick={left.on}>{left.label}</button>}
          <button className={right.cls} disabled={off} onClick={right.on}>{right.label}</button>
        </div>
        <StopButton />
        {stick}
      </nav>
    );
  }
  return (
    <nav className="controls" aria-label="Robot controls">
      {left ? <button className={left.cls} disabled={leftOff} onClick={left.on}>{left.label}</button> : <span aria-hidden="true" />}
      {!stopLast && <StopButton />}
      {right && <button className={right.cls} disabled={off} onClick={right.on}>{right.label}</button>}
      {stopLast && <StopButton />}
    </nav>
  );
}

const name = (p: Person) => (p.posture === 'person' ? 'PERSON' : p.posture.toUpperCase());
const away = (p: Seen) => (p.dist == null ? '' : `${p.dist.toFixed(1)}\u00a0m`); // number and unit stay on one line

export function Arrow({ bearing }: { bearing: number | null }) {
  if (bearing == null) return null;
  const deg = Math.round((-bearing * 180) / Math.PI);
  const where = Math.abs(deg) < 30 ? 'ahead' : Math.abs(deg) > 150 ? 'behind' : deg < 0 ? 'to the left' : 'to the right';
  return (
    <svg role="img" aria-label={where} width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--person)"
      strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" style={{ transform: `rotate(${deg}deg)` }}>
      <path d="M12 19V5M6 11l6-6 6 6" />
    </svg>
  );
}

export function PeoplePeek({ people, open, onToggle }: { people: Seen[]; open: boolean; onToggle: () => void }) {
  const top = people[0];
  return (
    <button className={`peek ${top ? `sev${severity(top)}` : 'none'}`} aria-expanded={open} aria-label={`People found: ${people.length}. ${open ? 'Close' : 'Open'} the list`} onClick={onToggle}>
      <span className="row">
        {top && <span className="badge">{people.length}</span>}
        <span style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
          {top ? <>
            <b>{people.length === 1 ? '1 person found' : `${people.length} people found`}</b>
            <small>First: #{top.id} <b style={{ color: 'var(--text)' }}>{name(top)}</b>{top.dist != null && ` · ${away(top)} away`}</small>
          </> : <small>No people found yet</small>}
        </span>
        <svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2"
          strokeLinecap="round" strokeLinejoin="round" style={{ transform: open ? 'rotate(180deg)' : undefined }}><path d="M6 15l6-6 6 6" /></svg>
      </span>
    </button>
  );
}

export function PeopleList({ people, off }: { people: Seen[]; off: boolean }) {
  return (
    <section className="people" aria-label="People found">
      <h2>People found · {people.length}</h2>
      {people.length === 0 && <small>None yet. The detector adds people here as the robot finds them.</small>}
      {people.map((p, i) => (
        <div key={p.id} className={`person sev${severity(p)} ${i === 0 && p.posture === 'lying' ? 'priority' : ''}`}>
          <span className="badge">{p.id}</span>
          <span><b>{name(p)}</b><small>{p.dist != null ? `${away(p)} away` : p.how === 'manual' ? 'added by hand' : `seen ${p.hits} times`}</small></span>
          {!off && <button className={`btn ${i === 0 ? 'person' : ''}`} onClick={() => act.goTo(p.id)}>Send robot</button>}
        </div>
      ))}
    </section>
  );
}

/** Orders that don't need a person. "Explore a spot" waits for a tap on the map. */
export function Orders({ off, onExplore }: { off: boolean; onExplore: () => void }) {
  if (off) return <small className="offnote">Orders need the link to the robot and the AI driver. Without the AI you can still drive by hand.</small>;
  return (
    <div className="orders">
      <button className="btn" disabled={off} onClick={act.returnHome}>Return to entrance</button>
      <button className="btn" disabled={off} onClick={onExplore}>Explore a spot</button>
    </div>
  );
}

/** Phone upright: the people list pulled up over the map, with the orders. */
export function PeopleSheet({ people, off, onExplore, log }: { people: Seen[]; off: boolean; onExplore: () => void; log?: ReactNode }) {
  return (
    <div className="sheet">
      <PeopleList people={people} off={off} />
      <Orders off={off} onExplore={onExplore} />
      {log}
    </div>
  );
}

export function PickHint({ onCancel }: { onCancel: () => void }) {
  return (
    <div role="status" className="alert pick">
      <span><b>Tap the map where the robot should explore</b><small>It plans its own way there.</small></span>
      <button className="btn" onClick={onCancel}>Cancel</button>
    </div>
  );
}

export function DecisionLog({ log }: { log: Dash['log'] }) {
  return (
    <section className="people" aria-label="AI decisions">
      <h2>AI decisions</h2>
      {log.length === 0 && <small>None yet.</small>}
      {log.slice(0, 8).map((e) => (
        <div key={e.t} className="logrow"><b>{describe(e.decision)}</b><small>{Math.max(0, Math.round((Date.now() - e.t) / 1000))} s ago</small></div>
      ))}
    </section>
  );
}

const fmt = (m: number) => (Number.isFinite(m) ? `${m.toFixed(1)} m` : '–');
const level = (m: number) => (m < 0.5 ? 'bad' : m < 1 ? 'warn' : '');

/** Nearest obstacle left / front / right while driving by hand (from the robot's LiDAR). */
export function NearChips({ near }: { near: Dash['near'] }) {
  if (!near) return null;
  return (
    <div className="near" role="status" aria-label={`Obstacles: left ${fmt(near.left)}, front ${fmt(near.front)}, right ${fmt(near.right)}`}>
      <span className={level(near.left)}>◀ {fmt(near.left)}</span>
      <span className={level(near.front)}>▲ {fmt(near.front)}</span>
      <span className={level(near.right)}>{fmt(near.right)} ▶</span>
    </div>
  );
}

/** A thumb stick (controller/index.html makeStick): follows its own finger, so two thumbs work at once.
 *  move = forward/strafe, turn = left/right only, one = one-hand forward/turn.
 *  float (tablet bar): the element is a pad and the stick centres wherever the thumb lands (Apple HIG, game controls). */
export function Stick({ kind, label, float = false }: { kind: 'move' | 'turn' | 'one'; label: string; float?: boolean }) {
  const ref = useRef<HTMLDivElement>(null), ring = useRef<HTMLSpanElement>(null), id = useRef<number | null>(null);
  const box = useRef({ cx: 0, cy: 0, rx: 1, ry: 1 }); // stick centre and half-size, client px, fixed while the finger is down
  const [k, setK] = useState<[number, number]>([0, 0]);
  const [at, setAt] = useState<[number, number] | null>(null); // float: centre in % of the pad; null = resting place (CSS)
  const write = (x: number, y: number) => {
    if (kind === 'turn') input.turn = x; else input[kind] = [x, y];
    setK([x, y]);
  };
  useEffect(() => onReset(() => { id.current = null; setK([0, 0]); setAt(null); }), []);
  const follow = (e: PE) => {
    const { cx, cy, rx, ry } = box.current;
    let x = (e.clientX - cx) / rx, y = kind === 'turn' ? 0 : (e.clientY - cy) / ry;
    const d = Math.hypot(x, y);
    if (d > 1) { x /= d; y /= d; }
    write(x, y);
  };
  const end = (e: PE) => {
    if (e.pointerId !== id.current) return;
    id.current = null;
    write(0, 0);
    setAt(null);
  };
  const knob = <span className="knob" style={{ left: `${50 + k[0] * 50}%`, top: `${50 + k[1] * 50}%` }} />;
  return (
    <div ref={ref} className={`stick ${kind} ${float ? 'float' : ''} ${k[0] || k[1] ? 'active' : ''}`} role="img"
      aria-label={`${label} stick (keyboard: W A S D, Q E)`}
      onPointerDown={(e) => {
        if (id.current !== null) return;
        id.current = e.pointerId;
        ref.current!.setPointerCapture(e.pointerId);
        const r = pointerRect((float ? ring : ref).current!), rx = r.width / 2, ry = r.height / 2;
        let cx = r.left + rx, cy = r.top + ry;
        if (float) { // centre = where the finger landed, so touching never moves the dog; only the drawing stays inside the pad
          const p = pointerRect(ref.current!), clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);
          [cx, cy] = [e.clientX, e.clientY];
          setAt([((clamp(cx, p.left + rx, p.right - rx) - p.left) / p.width) * 100, ((clamp(cy, p.top + ry, p.bottom - ry) - p.top) / p.height) * 100]);
        }
        box.current = { cx, cy, rx, ry };
        follow(e);
      }}
      onPointerMove={(e) => e.pointerId === id.current && follow(e)}
      onPointerUp={end} onPointerCancel={end} onLostPointerCapture={end}>
      {float ? <span ref={ring} className="ring" style={at ? { left: `${at[0]}%`, top: `${at[1]}%` } : undefined}>{knob}</span> : knob}
      <span className="label">{label}{float && <span className="hint"> · touch anywhere here</span>}</span>
    </div>
  );
}

/** Needs a 1 s hold (motors off drops a standing dog), as controller/index.html. */
export function HoldButton({ onFire, disabled = false, children }: { onFire: () => void; disabled?: boolean; children: ReactNode }) {
  const [holding, setHolding] = useState(false), t = useRef(0);
  const cancel = () => { clearTimeout(t.current); setHolding(false); };
  return (
    <button className={`btn danger ${holding ? 'holding' : ''}`} disabled={disabled} onPointerUp={cancel} onPointerLeave={cancel} onPointerCancel={cancel}
      onPointerDown={() => { setHolding(true); t.current = window.setTimeout(() => { setHolding(false); onFire(); }, 1000); }}>
      <i aria-hidden="true" />{children}
    </button>
  );
}

const POSTURES: [string, string][] = [['stand_up', 'Stand up'], ['lie_down', 'Lie down'], ['recovery', 'Get up after fall'], ['sit', 'Sit'], ['hello', 'Hello']];

const file = (path?: string | null) => `${path?.split('/').pop()}.npz`; // saved in lidar_maps/ on the map laptop

/** Building the LiDAR map while you drive: lidar_map.py merges every cloud; Save writes lidar_maps/map_*.npz + .ply.
 *  `bar`: one row over the tablet's map tile instead of a section of the More sheet. */
export function MapMenu({ map, bar = false }: { map: MapState; bar?: boolean }) {
  const [msg, setMsg] = useState('');
  const run = async (op: 'save' | 'reset' | 'clear', done: (r: { saved?: string | null }) => string) => {
    setMsg('…');
    const r = await mapCmd(op);
    setMsg(r ? done(r) : 'map laptop not reachable');
  };
  const live = map.clouds ? `${map.clouds} LiDAR scans merged${map.cloud_age != null ? `, last ${map.cloud_age} s ago` : ''}` : map.status;
  const buttons = <>
    <button className="btn" onClick={() => run('save', (r) => `Saved ${file(r.saved)}`)}>Save map</button>
    <button className="btn" aria-label="New map from here (the old one is saved first)"
      onClick={() => run('reset', (r) => (r.saved ? `New map from here · old one saved as ${file(r.saved)}` : 'New map from here'))}>{bar ? 'New map' : 'New map from here'}</button>
    <button className="btn" onClick={() => run('clear', () => 'Detected people cleared')}>Clear people</button>
  </>;
  if (bar) return <div className="maptools"><small className="maplive">{msg || live}</small>{buttons}</div>;
  return (
    <>
      <h2>Map</h2>
      <small className="maplive">{msg || live}</small>
      <div className="grid">{buttons}</div>
    </>
  );
}

/** Postures, motors off and max speed: in the More sheet, and always on screen as the tablet's Robot tile. */
export function RobotActions({ onDone, off = false }: { onDone?: () => void; off?: boolean }) {
  const speed = getPrefs().speed; // the App re-renders on every prefs change
  return (
    <>
      <div className="grid">
        {POSTURES.map(([name, label]) => <button key={name} className="btn" disabled={off} onClick={() => act.action(name)}>{label}</button>)}
        <HoldButton disabled={off} onFire={() => { resetSticks(); act.action('damp'); onDone?.(); }}>Hold 1&nbsp;s: motors off</HoldButton>
      </div>
      <label className="speed">Max speed
        <input type="range" min="0.1" max="1" step="0.05" value={speed} onChange={(e) => setPrefs({ speed: +e.target.value })} />
        <output>{speed.toFixed(2)} m/s</output>
      </label>
    </>
  );
}

export function ActionsMenu({ map, onClose }: { map: MapState; onClose: () => void }) {
  return (
    <div className="menu-back" onClick={onClose}>
      <div className="menu" role="dialog" aria-modal="true" aria-label="Robot actions" onClick={(e) => e.stopPropagation()}>
        <div className="sethead"><span><h2>Robot</h2></span><button className="btn" autoFocus onClick={onClose}>Close</button></div>
        <RobotActions onDone={onClose} />
        <MapMenu map={map} />
      </div>
    </div>
  );
}

let audio: AudioContext | null = null;
addEventListener('pointerdown', () => { audio ??= new AudioContext(); void audio.resume(); }, { once: true }); // browsers unlock sound on a tap

/** Short beep for alerts (Settings › Alert sound). */
export function beep(hz = 880) {
  if (!audio || !getPrefs().sound) return;
  const o = audio.createOscillator(), g = audio.createGain();
  o.frequency.value = hz;
  g.gain.setValueAtTime(0.2, audio.currentTime);
  g.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.25);
  o.connect(g).connect(audio.destination);
  o.start();
  o.stop(audio.currentTime + 0.25);
}

export function AlertBanner({ d }: { d: Dash }) {
  const k = alertOf(d), stuck = Math.floor(d.auto?.stuck_s ?? 0); // floor: 'Slowing … 10 s' never shows before the stuck alert
  if (k === 'nolink') {
    return <div role="alert" className="alert bad"><span><b>Link lost · reconnecting</b>
      <small>The robot stops by itself 0.5&nbsp;s after losing you. Controls come back with the link.</small></span></div>;
  }
  if (d.refused) {
    return <div role="alert" className="alert warn"><span><b>Order not taken</b>
      <small>No answer from the robot, or it turned the order down (person no longer on the map?). Try again.</small></span></div>;
  }
  if (k === 'stopped') {
    return <div role="alert" className="alert card"><span><b>Robot stopped</b>
      <small>It stays still until you press Resume AI or Drive by hand.</small></span></div>;
  }
  if (k === 'stuck') {
    return <div role="alert" className="alert warn"><span><b>Robot stuck · {stuck}&nbsp;s</b><small>No progress while {d.auto ? describe(d.auto.decision).toLowerCase() : 'exploring'}</small></span>
      <button className="btn ink" onClick={act.takeOver}>Take over</button></div>;
  }
  if (k === 'battery') {
    return <div role="alert" className="alert warn"><span><b>Battery {d.ctrl.robot.battery}%</b><small>Time to bring it back</small></span>
      <button className="btn ink" onClick={act.returnHome}>Return to entrance</button></div>;
  }
  if (k === 'slowing') return <div role="status" className="alert calm">Slowing: no progress for {stuck}&nbsp;s</div>;
  return null;
}

/** Toast when a new confirmed person appears. People already there when the page opens don't count. */
export function useNewPerson(people: Person[], ready: boolean): [Person | null, () => void] {
  const seen = useRef<Set<number> | null>(null);
  const [fresh, setFresh] = useState<Person | null>(null);
  useEffect(() => {
    if (!ready) return;
    if (!seen.current) {
      seen.current = new Set(people.filter((p) => p.how === 'manual' || p.hits >= 3).map((p) => p.id));
      return;
    }
    const p = newPerson(people, seen.current);
    if (p) {
      seen.current.add(p.id);
      setFresh(p);
      navigator.vibrate?.(300); // Android; iOS Safari has no vibration
      beep();
    }
  }, [people, ready]);
  return [fresh, () => setFresh(null)];
}

export function FoundToast({ p, people, off, onClose }: { p: Person; people: Seen[]; off: boolean; onClose: () => void }) {
  const s = people.find((q) => q.id === p.id);
  return (
    <div role="alert" className={`alert found sev${severity(p)}`}>
      <span className="badge">{p.id}</span>
      <span><b>Person found · {name(p)}</b><small>{s?.dist != null ? `${s.dist.toFixed(1)} m from the robot` : 'on the map'}</small></span>
      <button className="btn person" disabled={off} onClick={() => { void act.goTo(p.id); onClose(); }}>Send robot</button>
      <button className="btn" onClick={onClose}>Later</button>
    </div>
  );
}
