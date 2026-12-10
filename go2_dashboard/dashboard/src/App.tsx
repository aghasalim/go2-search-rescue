import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent as RPE, type ReactNode } from 'react';
import type { Dash } from './types.ts';
import { alertOf, modeOf, pickLayout, rankPeople, severity, type Layout, type Seen } from './logic.ts';
import { act, useDash } from './data.ts';
import { stopNow } from './drive.ts';
import { appZoom, getLayout, getPrefs, pointerRect, setLayout, setPrefs, useSettings, type Corner, type LayoutPrefs, type Prefs } from './settings.ts';
import { MapView } from './MapView.tsx';
import { Cloud3D } from './Cloud3D.tsx';
import { SettingsSheet } from './SettingsSheet.tsx';
import {
  ActionsMenu, AlertBanner, Arrow, Battery, beep, CameraView, Controls, DecisionLog, FoundToast, GearButton, headline, LinkDot, MODE_LABEL,
  MapMenu, NearChips, Orders, PeopleList, PeoplePeek, PeopleSheet, PickHint, RobotActions, sideButtons, StatusBar, Stick, StopButton,
  ThemeButton, useNewPerson,
} from './panels.tsx';

const touch = { matches: matchMedia('(any-pointer: coarse)').matches || new URLSearchParams(location.search).has('touch') }; // a touch screen: iPad (also with a keyboard/trackpad attached); ?touch=1 fakes one for desktop tests

/** Size as applied to a laptop window: never so big that it pushes the window out of the laptop layout. */
const zoomFor = (scale: number, isTouch: boolean) => (!isTouch && innerWidth >= 900 && innerHeight >= 500 ? Math.min(scale, innerWidth / 900, innerHeight / 500) : scale);

function useLayout(): Layout { // recomputed on every render: App re-renders on resize and when Size changes (useSettings)
  const [, resized] = useState(0);
  useEffect(() => {
    const on = () => resized((n) => n + 1);
    addEventListener('resize', on);
    return () => removeEventListener('resize', on);
  }, []);
  if (!touch.matches && innerWidth >= 900 && innerHeight >= 500) return 'split'; // zoomFor caps Size so these keep the laptop layout (no float edge at 900)
  const z = zoomFor(getPrefs().scale, touch.matches); // Size zooms .app, so the room left is the window divided by it
  return pickLayout(innerWidth / z, innerHeight / z, touch.matches);
}

/** The small window (PiP): tap = swap with the big view, drag = move to the nearest corner. */
function Pip({ corner, onSwap, onCorner, children }: { corner: Corner; onSwap: () => void; onCorner: (c: Corner) => void; children: ReactNode }) {
  const start = useRef<[number, number] | null>(null);
  const [off, setOff] = useState<[number, number]>([0, 0]);
  return (
    <div className={`pip ${corner}`} role="button" tabIndex={0} aria-label="Small window: tap to swap with the big view, drag to another corner"
      style={{ transform: `translate(${off[0]}px, ${off[1]}px)` }}
      onKeyDown={(e) => e.key === 'Enter' && onSwap()}
      onPointerDown={(e) => { start.current = [e.clientX, e.clientY]; e.currentTarget.setPointerCapture(e.pointerId); }}
      onPointerMove={(e) => start.current && setOff([(e.clientX - start.current[0]) / appZoom(), (e.clientY - start.current[1]) / appZoom()])} // px inside the zoomed app
      onPointerUp={(e) => {
        const s = start.current;
        start.current = null;
        setOff([0, 0]);
        if (!s) return;
        if (Math.hypot(e.clientX - s[0], e.clientY - s[1]) < 10) return onSwap();
        const r = pointerRect(e.currentTarget.parentElement!);
        onCorner(`${e.clientY - r.top < r.height / 2 ? 't' : 'b'}${e.clientX - r.left < r.width / 2 ? 'l' : 'r'}` as Corner);
      }}>
      {children}
    </div>
  );
}

function SwapButton({ onClick }: { onClick: () => void }) {
  return (
    <button className="iconbtn swap" onClick={onClick} aria-label="Swap camera and map">
      <svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M7 4v16M7 4L3.5 7.5M7 4l3.5 3.5M17 20V4M17 20l-3.5-3.5M17 20l3.5-3.5" />
      </svg>
    </button>
  );
}

type Ctx = {
  d: Dash; layout: Layout; p: Prefs; l: LayoutPrefs; people: Seen[]; off: boolean; driving: boolean; zoom: number;
  overlay: ReactNode; onMore: () => void; onSettings: () => void; picking: boolean; setPicking: (v: boolean) => void;
};

function sticks(c: Ctx) {
  if (!c.driving || c.layout === 'upright' || c.picking) return null; // upright: the stick sits in the bottom bar (Controls), not on the map
  // small phones sideways: two sticks would cover each other and the people chips
  if (c.p.sticks === 'one' || (c.layout === 'cockpit' && innerWidth / c.zoom < 780)) return <Stick kind="one" label="Drive" />;
  return <><Stick kind="move" label="Move" /><Stick kind="turn" label="Turn" /></>;
}

/** Camera and map for the phone upright and the wide split, by preset. `extras` go on the big view, `camExtras` on the
 *  camera (or the big map when the camera is only the small window). */
function Views({ c, extras, camExtras }: { c: Ctx; extras: ReactNode; camExtras?: ReactNode }) {
  const { d, l, layout, picking, setPicking } = c;
  const theme = c.p.theme, set = (v: Partial<LayoutPrefs>) => setLayout(layout, v);
  const pick = picking ? (x: number, y: number) => { setPicking(false); void act.explore(x, y); } : undefined;
  const hint = picking && <PickHint onCancel={() => setPicking(false)} />;
  const pad = layout === 'upright' && l.panels.people ? 56 : 0; // the people card
  if (l.preset === 'map') {
    return (
      <MapView map={d.map} theme={theme} onPick={pick} padTop={pad}>
        {hint}{extras}{camExtras}
        <Pip corner={l.pip} onSwap={() => set({ preset: 'camera' })} onCorner={(pip) => set({ pip })}><CameraView d={d} /></Pip>
      </MapView>
    );
  }
  if (l.preset === 'camera') { // (picking a spot switches to map focus first, see App)
    return (
      <CameraView d={d}>
        {extras}{camExtras}
        <Pip corner={l.pip} onSwap={() => set({ preset: 'map' })} onCorner={(pip) => set({ pip })}>
          <MapView map={d.map} theme={theme} compact />
        </Pip>
      </CameraView>
    );
  }
  const swap = <SwapButton onClick={() => set({ first: l.first === 'camera' ? 'map' : 'camera' })} />;
  const cam = <CameraView d={d}>{swap}{camExtras}{layout === 'split' && l.first === 'camera' && extras}</CameraView>;
  const map = (
    <MapView map={d.map} theme={theme} onPick={pick} padTop={pad}>
      {hint}{(layout === 'upright' || l.first === 'map') && extras}{layout === 'split' && l.first === 'map' && swap}
    </MapView>
  );
  if (layout === 'split') return l.first === 'camera' ? <>{cam}<Divider />{null}</> : <>{map}<Divider />{null}</>;
  return l.first === 'camera' ? <>{cam}{map}</> : <>{map}{cam}</>;
}

/** Drag to change how wide the main view is (wide split). */
function Divider() {
  const drag = (e: RPE<HTMLDivElement>) => {
    if (!e.buttons) return;
    const r = pointerRect(e.currentTarget.parentElement!);
    setLayout('split', { split: Math.max(0.4, Math.min(0.8, (e.clientX - r.left) / r.width)) });
  };
  const key = (e: React.KeyboardEvent) => {
    const k = e.key === 'ArrowLeft' ? -0.05 : e.key === 'ArrowRight' ? 0.05 : 0;
    if (!k) return;
    e.preventDefault();
    setLayout('split', { split: Math.max(0.4, Math.min(0.8, getLayout('split').split + k)) });
  };
  return <div className="divider" role="separator" tabIndex={0} aria-label="Resize: drag, or arrow keys" aria-orientation="vertical"
    onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)} onPointerMove={drag} onKeyDown={key} />;
}

function Upright(c: Ctx) {
  const [sheet, setSheet] = useState(false);
  const log = c.l.panels.log && <DecisionLog log={c.d.log} />;
  const extras = <>
    {sheet && <PeopleSheet people={c.people} off={c.off} log={log} onExplore={() => { setSheet(false); c.setPicking(true); }} />}
    <div className="overlay">{c.overlay}</div>
    {c.l.panels.people && <PeoplePeek people={c.people} open={sheet} onToggle={() => setSheet((s) => !s)} />}
  </>;
  return (
    <main className={`upright ${c.l.preset === 'both' ? '' : 'focus'} ${sheet ? 'listing' : ''}`}>
      <Views c={c} extras={extras} camExtras={c.l.panels.near && <NearChips near={c.d.near} />} />
      <Controls d={c.d} onMore={c.onMore} stick={c.driving && <Stick kind="one" label="Drive" />} />
    </main>
  );
}

function Split(c: Ctx) {
  const { d, l } = c;
  const extras = <><div className="overlay">{c.overlay}</div>{l.panels.near && <NearChips near={d.near} />}{sticks(c)}</>;
  const other = l.preset === 'both' && (l.first === 'camera'
    ? <MapView map={d.map} theme={c.p.theme} onPick={c.picking ? (x, y) => { c.setPicking(false); void act.explore(x, y); } : undefined}>
        {c.picking && <PickHint onCancel={() => c.setPicking(false)} />}
      </MapView>
    : <CameraView d={d} />);
  return (
    <main className="split" style={{ gridTemplateColumns: `minmax(0, ${l.split / (1 - l.split)}fr) 6px minmax(300px, 1fr)` }}>
      {l.preset === 'both' ? <Views c={c} extras={extras} /> : <><Views c={c} extras={extras} /><Divider /></>}
      <aside>
        {other}
        {l.panels.people && <PeopleList people={c.people} off={c.off} />}
        {l.panels.log && <DecisionLog log={d.log} />}
        {l.panels.cloud && <Cloud3D map={d.map} />}
        <Orders off={c.off} onExplore={() => c.setPicking(true)} />
      </aside>
    </main>
  );
}

/** Phone sideways: camera fills the screen, everything else floats on it. */
function Cockpit(c: Ctx & { onTheme: () => void }) {
  const { d, people } = c, m = modeOf(d), [title] = headline(d), { left, right, off, leftOff } = sideButtons(m, c.onMore, d.auto?.decision);
  const H = innerHeight / c.zoom, fit = Math.max(1, Math.floor((H - 202) / 50)); // chips between the top bars and STOP, 50 px a row
  const shown = Math.min(3, people.length > fit ? Math.max(1, Math.floor((H - 226) / 50)) : fit); // leave a line for "+N more"
  return (
    <main className="cockpit">
      <CameraView d={d} />
      <div className="hud top" aria-live="polite"><span className={`mode ${m}`}>{MODE_LABEL[m]}</span><b>{title}</b></div>
      <div className="hud right">
        <LinkDot ok={d.link} />
        {d.link && d.ctrl.robot.battery != null && <Battery pct={d.ctrl.robot.battery} />}
        <ThemeButton theme={c.p.theme} onTheme={c.onTheme} />
        <GearButton onClick={c.onSettings} />
      </div>
      {c.l.panels.people && (
        <div className="chips">
          {people.slice(0, shown).map((p, i) => ( // the ones that matter most; the rest are on the map
            <button key={p.id} className={`pchip sev${severity(p)} ${i === 0 && p.posture === 'lying' ? 'priority' : ''}`} disabled={c.off}
              onClick={() => act.goTo(p.id)} aria-label={`Person ${p.id}, ${p.posture}${p.dist != null ? `, ${p.dist.toFixed(1)} m` : ''}: send the robot`}>
              <span className="badge">{p.id}</span>{p.posture.toUpperCase()}{p.dist != null && ` ${p.dist.toFixed(1)} m`} <Arrow bearing={p.bearing} />
            </button>
          ))}
          {people.length > shown && <span className="more">+{people.length - shown} more on the map</span>}
        </div>
      )}
      <MapView className="minimap" map={d.map} theme={c.p.theme} compact />
      {c.l.panels.near && <NearChips near={d.near} />}
      {sticks(c)}
      <div className="overlay">{c.overlay}</div>
      {left && <button className={`${left.cls} left`} disabled={leftOff} onClick={left.on}>{left.label}</button>}
      <button className={`${right.cls} take`} disabled={off} onClick={right.on}>{right.label}</button>
      <StopButton />
    </main>
  );
}

/** Tablet (iPad, either way up): camera, map, people and robot always on screen as a 2x2 grid (styles.css). */
function Tablet(c: Ctx) {
  const { d, l } = c;
  const pick = c.picking ? (x: number, y: number) => { c.setPicking(false); void act.explore(x, y); } : undefined;
  return (
    <main className="tablet">
      <CameraView d={d}>
        <div className="overlay">{c.overlay}</div>
        {l.panels.near && <NearChips near={d.near} />}
      </CameraView>
      <MapView map={d.map} theme={c.p.theme} onPick={pick} padTop={60}>
        {c.picking ? <PickHint onCancel={() => c.setPicking(false)} /> : <MapMenu map={d.map} bar />}
      </MapView>
      <div className="ptile">
        <PeopleList people={c.people} off={c.off} />
        <Orders off={c.off} onExplore={() => c.setPicking(true)} />
        {l.panels.log && <DecisionLog log={d.log} />}
      </div>
      <section className="people robot" aria-label="Robot"><h2>Robot</h2><RobotActions off={!d.link} /></section>
    </main>
  );
}

/** Tablet bottom bar: sticks at the two thumbs, STOP in the middle (the Robot tile replaces the More button). */
/** Thumbs rest at the sides and reach the middle badly (Microsoft touch layout guide), so the sides are big stick pads
 *  while you drive and the AI buttons while it drives; STOP stays in the middle, where either hand can hit it. */
function TabletBar(c: Ctx) {
  const m = modeOf(c.d), { left, right, off, leftOff } = sideButtons(m, c.onMore, c.d.auto?.decision), two = c.p.sticks === 'two';
  const L = left && <button className={left.cls} disabled={leftOff} onClick={left.on}>{left.label}</button>;
  // STOP keeps its place and size in every mode: with two sticks "Hand back" sits above it, with one it takes the free side
  return (
    <nav className="controls tbar" aria-label="Robot controls">
      {c.driving && two ? <Stick float kind="move" label="Move" /> : L || <span className="tspace" aria-hidden="true" />}
      <div className="mid">{c.driving && two && L}<StopButton /></div>
      {c.driving ? <Stick float kind={two ? 'turn' : 'one'} label={two ? 'Turn' : 'Drive'} />
        : m !== 'noai' && <button className={right.cls} disabled={off} onClick={right.on}>{right.label}</button>}
    </nav>
  );
}

export function App() {
  const d = useDash(), layout = useLayout(), [p, saved] = useSettings(layout);
  const [menu, setMenu] = useState(false), [settings, setSettings] = useState<false | 'all' | 'connection'>(false);
  const [picking, setPicking] = useState(false);
  const l = picking && (layout === 'split' || layout === 'upright') ? { ...saved, preset: 'map' as const } : saved; // the spot is tapped on a big map; the saved preset comes back after
  const app = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => { // an open sheet ends above the bar (sideways: beside STOP), so STOP stays visible and live
    const el = app.current, bar = el?.querySelector<HTMLElement>('.controls'), stop = el?.querySelector<HTMLElement>('.cockpit .stop');
    el?.style.setProperty('--keep-b', `${bar?.offsetHeight ?? 0}px`);
    el?.style.setProperty('--keep-x', `${stop ? stop.offsetWidth + 24 : 0}px`);
  });
  const m = modeOf(d), mode = useRef(m);
  mode.current = m;
  const zoom = layout === 'cockpit' ? Math.min(p.scale, Math.max(1, innerHeight / 320)) : zoomFor(p.scale, touch.matches); // Size never squeezes a sideways phone under 320 px of height

  useEffect(() => {
    document.documentElement.dataset.theme = p.theme;
    document.documentElement.style.setProperty('--zoom', String(zoom));
    document.querySelector('meta[name=theme-color]')?.setAttribute('content', p.theme === 'dark' ? '#0b0d11' : '#ffffff');
  }, [p.theme, zoom]);
  useEffect(() => { // Space / Esc = STOP anywhere (as controller/index.html); T = take over
    const on = (e: KeyboardEvent) => {
      if (e.code === 'Space' || e.key === 'Escape') { e.preventDefault(); stopNow(); }
      else if (e.code === 'KeyT' && !(e.target instanceof HTMLInputElement) && ['auto', 'paused'].includes(mode.current)) void act.takeOver();
    };
    addEventListener('keydown', on);
    return () => removeEventListener('keydown', on);
  }, []);
  useEffect(() => { if (d.denied) setSettings('connection'); }, [d.denied]);
  const alert = alertOf(d);
  useEffect(() => { if (alert === 'stuck') beep(660); }, [alert]);
  useEffect(() => { if (!['manual', 'noai'].includes(m)) setMenu(false); }, [m]);

  const raw = (d.map.view?.people ?? []).filter((p) => p.how === 'manual' || p.hits >= 3), people = rankPeople(raw, d.map.robot), off = !d.link || m === 'noai'; // AI orders
  const [fresh, closeFresh] = useNewPerson(raw, d.map.view != null);
  const toast = fresh && <FoundToast p={fresh} people={people} off={off} onClose={closeFresh} />;
  const drivingNow = d.link && ['manual', 'noai'].includes(m);
  const overlay = layout === 'cockpit' && (alert || drivingNow) ? <AlertBanner d={d} /> : <><AlertBanner d={d} />{toast}</>; // the urgent one first; sideways only one fits, and no toast over the drive stick
  const flipTheme = () => setPrefs({ theme: p.theme === 'dark' ? 'sunlight' : 'dark' });
  const c: Ctx = {
    d, layout, p, l, people, off, overlay, picking, zoom,
    setPicking: (v: boolean) => { // after a pick or Cancel, focus goes back to "Explore a spot"
      setPicking(v);
      if (!v) requestAnimationFrame(() => document.querySelector<HTMLElement>('.orders .btn:last-child')?.focus({ preventScroll: true }));
    },
    driving: d.link && ['manual', 'noai'].includes(m), onMore: () => setMenu(true), onSettings: () => setSettings('all'),
  };

  return (
    <div ref={app} className={`app ${p.hand === 'left' ? 'left-hand' : ''}`}>
      {layout === 'cockpit' ? <Cockpit {...c} onTheme={flipTheme} /> : <>
        <StatusBar d={d} theme={p.theme} onTheme={flipTheme} onSettings={() => setSettings('all')} />
        {layout === 'split' ? <Split {...c} /> : layout === 'tablet' ? <Tablet {...c} /> : <Upright {...c} />}
        {layout === 'split' && <Controls d={d} onMore={() => setMenu(true)} stopLast />}
        {layout === 'tablet' && <TabletBar {...c} />}
      </>}
      {menu && <ActionsMenu map={d.map} onClose={() => setMenu(false)} />}
      {settings && <SettingsSheet d={d} layout={layout} focus={settings === 'connection' ? 'connection' : undefined} onClose={() => setSettings(false)} />}
    </div>
  );
}
