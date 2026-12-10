// What the rescuer customizes, saved in this browser. Device-wide prefs + one layout setup per screen shape
// (phone upright, phone sideways, tablet/laptop), as planned in docs/DASHBOARD.md section 4.
import { useSyncExternalStore } from 'react';
import type { Layout } from './logic.ts';
import type { Theme } from './types.ts';

export type Prefs = {
  theme: Theme;
  scale: number; // 1, 1.25, 1.5: text and buttons
  hand: 'right' | 'left';
  sticks: 'two' | 'one'; // sideways phone and tablet/laptop; upright is always one stick
  speed: number; // max manual speed, m/s
  sound: boolean; // beep on person found / stuck
};
export type Corner = 'tl' | 'tr' | 'bl' | 'br';
export type Preset = 'both' | 'map' | 'camera'; // both = stacked (upright) or split (wide); map/camera = that one big, the other as a small window
export type LayoutPrefs = {
  preset: Preset;
  first: 'camera' | 'map'; // which one comes first in "both"
  pip: Corner;
  split: number; // camera/main share of the width in the wide split, 0.4..0.8
  panels: { people: boolean; near: boolean; log: boolean; cloud: boolean };
};

const DEF: Prefs = { theme: 'dark', scale: screen.width >= 1920 ? 1.25 : 1, // big monitors start at 125 %; a saved choice wins
   hand: 'right', sticks: 'two', speed: 0.4, sound: true };
const DEF_LAYOUT: LayoutPrefs = { preset: 'both', first: 'camera', pip: 'tr', split: 0.62, panels: { people: true, near: true, log: false, cloud: false } };

function load<T extends object>(key: string, def: T): T {
  try {
    const v = JSON.parse(localStorage.getItem(key) ?? 'null');
    return v && typeof v === 'object' ? { ...def, ...v } : def;
  } catch {
    return def;
  }
}

let prefs: Prefs = load('go2.prefs', DEF);
if (!['dark', 'sunlight'].includes(prefs.theme)) prefs.theme = DEF.theme;
if (![1, 1.25, 1.5].includes(prefs.scale)) prefs.scale = 1;
if (!(prefs.speed >= 0.1 && prefs.speed <= 1)) prefs.speed = DEF.speed;
const layouts: Record<string, LayoutPrefs> = {};
let version = 0;

const listeners = new Set<() => void>();
const changed = () => { version++; listeners.forEach((l) => l()); };
const subscribe = (l: () => void) => (listeners.add(l), () => void listeners.delete(l));

export const getPrefs = () => prefs;
/** The Size actually applied (App may cap it so a layout keeps its room); falls back to the setting. */
export const appZoom = () => parseFloat(document.documentElement.style.getPropertyValue('--zoom')) || prefs.scale;
export function setPrefs(p: Partial<Prefs>) {
  prefs = { ...prefs, ...p };
  localStorage.setItem('go2.prefs', JSON.stringify(prefs));
  changed();
}

export function getLayout(l: Layout): LayoutPrefs {
  if (!layouts[l]) {
    const v = load(`go2.layout.${l}`, DEF_LAYOUT);
    layouts[l] = { ...v, panels: { ...DEF_LAYOUT.panels, ...v.panels } };
  }
  return layouts[l];
}
export function setLayout(l: Layout, p: Partial<LayoutPrefs>) {
  layouts[l] = { ...getLayout(l), ...p };
  localStorage.setItem(`go2.layout.${l}`, JSON.stringify(layouts[l]));
  changed();
}
export function resetLayout(l: Layout) {
  localStorage.removeItem(`go2.layout.${l}`);
  delete layouts[l];
  changed();
}

/** Re-renders on any settings change. */
export function useSettings(l: Layout): [Prefs, LayoutPrefs] {
  useSyncExternalStore(subscribe, () => version);
  return [prefs, getLayout(l)];
}

/** getBoundingClientRect in the px of pointer events (clientX). Under Size (CSS zoom on .app) Safari returns rects inside the
 *  app in its unzoomed px (÷ zoom) but Chrome in screen px; the app's own width against the window says which one we got. */
export function pointerRect(el: Element) {
  const r = el.getBoundingClientRect(), app = el.closest('.app')?.getBoundingClientRect();
  const k = app?.width ? document.documentElement.clientWidth / app.width : 1;
  return { left: r.left * k, top: r.top * k, width: r.width * k, height: r.height * k, right: r.right * k, bottom: r.bottom * k };
}
