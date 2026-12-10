// Customize sheet (mockup "Customize layout" + "Connect"): layout per screen shape, device prefs, connection.
import { useState, type ReactNode } from 'react';
import type { Dash } from './types.ts';
import type { Layout } from './logic.ts';
import { aiSpeed, MAP, setConnection, TOKEN } from './data.ts';
import { resetLayout, setLayout, setPrefs, useSettings, type Corner, type Preset } from './settings.ts';

const SHAPE: Record<Layout, string> = { upright: 'the upright phone view', cockpit: 'the sideways full-screen view', split: 'this laptop', tablet: 'this tablet' };

function Seg<T extends string | number | boolean>({ label, value, options, onChange }:
  { label: string; value: T; options: [T, string][]; onChange: (v: T) => void }) {
  return (
    <div className="setrow">
      <span>{label}</span>
      <div role="group" aria-label={label} className="seg">
        {options.map(([v, text]) => (
          <button key={String(v)} aria-pressed={v === value} className={v === value ? 'on' : ''} onClick={() => onChange(v)}>{text}</button>
        ))}
      </div>
    </div>
  );
}

function Tile({ on, onClick, label, children }: { on: boolean; onClick: () => void; label: string; children: ReactNode }) {
  return (
    <button className={`tile ${on ? 'on' : ''}`} aria-pressed={on} onClick={onClick}>
      <span className="mini" aria-hidden="true">{children}</span>{label}
    </button>
  );
}

function Check({ ok, name, detail }: { ok: boolean; name: string; detail: string }) {
  return (
    <li className={ok ? '' : 'warn'}>
      <span aria-label={ok ? 'OK' : 'Problem'} role="img">{ok ? '✓' : '!'}</span><b>{name}</b><small>{detail}</small>
    </li>
  );
}

export function SettingsSheet({ d, layout, focus, onClose }: { d: Dash; layout: Layout; focus?: 'connection'; onClose: () => void }) {
  const [p, l] = useSettings(layout);
  const [map, setMap] = useState(localStorage.getItem('go2.map') ?? (MAP === '/map' ? '' : MAP));
  const [token, setToken] = useState(TOKEN);
  const preset = (v: Preset) => setLayout(layout, { preset: v });
  const panel = (k: keyof typeof l.panels, v: boolean) => setLayout(layout, { panels: { ...l.panels, [k]: v } });
  const wide = layout === 'split';

  const connection = (
    <section className="setsec" aria-label="Connection">
      <h3>Connection</h3>
      {d.denied && <p className="bad">The robot refused this page: wrong or missing access word.</p>}
      <ul className="checks">
        <Check ok={d.link} name="Robot" detail={d.link ? `link ${d.ctrl.robot.link || 'ok'}` : d.denied ? 'access word wrong' : 'no answer'} />
        <Check ok={!!d.auto} name="AI driver (SmolVLA)" detail={d.auto ? d.auto.mode : 'not reachable: you can still drive by hand'} />
        <Check ok={!!d.map.view} name="LiDAR map" detail={d.map.view ? d.map.status : d.map.status} />
        <Check ok={(d.map.dets ?? 0) > 0} name="Person detector" detail={d.map.dets != null ? `${d.map.dets} messages on the map laptop` : 'unknown (no map laptop)'} />
      </ul>
      <label className="field">Map laptop address (empty: through the robot server)
        <input type="url" inputMode="url" placeholder="empty, or http://192.168.12.20:8081" value={map} onChange={(e) => setMap(e.target.value)} />
      </label>
      <label className="field">Access word (server.py --token)
        <input type="password" autoComplete="off" value={token} onChange={(e) => setToken(e.target.value)} />
      </label>
      <button className="btn go" onClick={() => setConnection(map, token)}>Save and reconnect</button>
    </section>
  );

  return (
    <div className="menu-back" onClick={onClose}>
      <div className="menu settings" role="dialog" aria-modal="true" aria-label="Customize" onClick={(e) => e.stopPropagation()}>
        <div className="sethead">
          <span><h2>Customize</h2><small>Layout saved for {SHAPE[layout]}</small></span>
          <button className="btn" autoFocus onClick={onClose}>Done</button>
        </div>
        {focus === 'connection' && connection}

        {(layout === 'upright' || layout === 'split') && ( // sideways phone: fixed; tablet: fixed 2x2 grid
          <section className="setsec" aria-label="Layout">
            <h3>Layout</h3>
            <div className="tiles">
              <Tile on={l.preset === 'both'} onClick={() => preset('both')} label={wide ? 'Side by side' : 'Stacked'}>
                <span className={wide ? 'mini-split' : 'mini-stack'}><i /><i /></span>
              </Tile>
              <Tile on={l.preset === 'map'} onClick={() => preset('map')} label="Map focus"><span className="mini-pip map"><i /></span></Tile>
              <Tile on={l.preset === 'camera'} onClick={() => preset('camera')} label="Camera focus"><span className="mini-pip cam"><i /></span></Tile>
            </div>
            {l.preset === 'both'
              ? <Seg label={wide ? 'Left' : 'On top'} value={l.first} options={[['camera', 'Camera'], ['map', 'Map']]} onChange={(v) => setLayout(layout, { first: v })} />
              : <Seg<Corner> label="Small window" value={l.pip} options={[['tl', '↖'], ['tr', '↗'], ['bl', '↙'], ['br', '↘']]} onChange={(v) => setLayout(layout, { pip: v })} />}
          </section>
        )}

        <section className="setsec" aria-label="Panels">
          <h3>Panels</h3>
          <div className="checkgrid">
            {layout !== 'tablet' && <label><input type="checkbox" checked={l.panels.people} onChange={(e) => panel('people', e.target.checked)} />People list</label>}
            <label><input type="checkbox" checked={l.panels.near} onChange={(e) => panel('near', e.target.checked)} />Obstacle distances</label>
            {layout !== 'cockpit' && <label><input type="checkbox" checked={l.panels.log} onChange={(e) => panel('log', e.target.checked)} />AI decision log</label>}
            {wide && <label><input type="checkbox" checked={l.panels.cloud} onChange={(e) => panel('cloud', e.target.checked)} />3D point cloud</label>}
          </div>
          <small className="locked">STOP, link status and mode are always shown.</small>
        </section>

        <section className="setsec" aria-label="Display and controls">
          <h3>Display and controls</h3>
          <Seg label="Theme" value={p.theme} options={[['dark', 'Dark'], ['sunlight', 'Sunlight']]} onChange={(v) => setPrefs({ theme: v })} />
          <Seg label="Size" value={p.scale} options={[[1, '100%'], [1.25, '125%'], [1.5, '150%']]} onChange={(v) => setPrefs({ scale: v })} />
          <Seg label="Hand" value={p.hand} options={[['right', 'Right'], ['left', 'Left']]} onChange={(v) => setPrefs({ hand: v })} />
          <Seg label="Sticks" value={p.sticks} options={[['two', 'Two'], ['one', 'One-hand']]} onChange={(v) => setPrefs({ sticks: v })} />
          <Seg label="Alert sound" value={p.sound} options={[[true, 'On'], [false, 'Off']]} onChange={(v) => setPrefs({ sound: v })} />
          <label className="setrow speed"><span>Max manual speed</span>
            <input type="range" min="0.1" max="1" step="0.05" value={p.speed} onChange={(e) => setPrefs({ speed: +e.target.value })} />
            <output>{p.speed.toFixed(2)} m/s</output>
          </label>
          {d.auto && <label className="setrow speed"><span>AI speed</span>
            <input type="range" min="0.5" max="2" step="0.25" value={d.auto.speed ?? 1} onChange={(e) => aiSpeed(+e.target.value)} />
            <output>{(0.3 * (d.auto.speed ?? 1)).toFixed(2)} m/s</output>
          </label>}
        </section>

        {focus !== 'connection' && connection}
        <button className="btn" onClick={() => resetLayout(layout)}>Reset this layout to default</button>
      </div>
    </div>
  );
}
