// LiDAR map from perception/lidar_map.py's /state, drawn like perception/lidar_dashboard.html's drawMap.
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { MapState, MapView as View, Searched, Theme } from './types.ts';
import { fitGrid, HELP, severity } from './logic.ts';
import { useDash } from './data.ts';
import { appZoom, pointerRect } from './settings.ts';

// cell codes 0 not mapped, 1 free, 2 near obstacles, 3 too tight, 4 obstacle
const PALETTE: Record<Theme, number[][]> = {
  dark: [[21, 23, 28], [56, 62, 72], [56, 62, 72], [70, 72, 76], [190, 196, 205]],
  sunlight: [[214, 217, 222], [255, 255, 255], [255, 255, 255], [238, 232, 220], [40, 44, 52]],
};
const INK: Record<Theme, [string, string]> = { dark: ['#e6e8ec', '#0b0d11'], sunlight: ['#000000', '#ffffff'] };

/** Floor layer (codes 0-3) and obstacle layer (code 4, else see-through), drawn apart so obstacles get a shadow.
 *  Obstacles are shaded by height: knee-high floor noise fades toward the floor, furniture and walls stay bright. */
function gridImages(g: View['grid'], pal: number[][]): [HTMLCanvasElement, HTMLCanvasElement] {
  const raw = atob(g.data), top = g.top ? atob(g.top) : '', floor = new ImageData(g.w, g.h), obst = new ImageData(g.w, g.h);
  for (let r = 0; r < g.h; r++) for (let q = 0; q < g.w; q++) {
    const i = r * g.w + q, k = raw.charCodeAt(i), o = ((g.h - 1 - r) * g.w + q) * 4; // row 0 = lowest y: flip
    let p = pal[k] ?? pal[0], img = floor;
    if (k === 4) {
      const t = top ? Math.max(0.18, Math.min(1, (top.charCodeAt(i) - 10) / 60)) : 1; // 10 cm faint .. 70 cm+ full; old map laptops send no top
      p = pal[4].map((c, j) => pal[1][j] + (c - pal[1][j]) * t);
      img = obst;
      const f = pal[1]; floor.data[o] = f[0]; floor.data[o + 1] = f[1]; floor.data[o + 2] = f[2]; floor.data[o + 3] = 255;
    }
    img.data[o] = p[0]; img.data[o + 1] = p[1]; img.data[o + 2] = p[2]; img.data[o + 3] = 255;
  }
  return [floor, obst].map((d) => {
    const c = document.createElement('canvas');
    c.width = g.w; c.height = g.h;
    c.getContext('2d')!.putImageData(d, 0, 0);
    return c;
  }) as [HTMLCanvasElement, HTMLCanvasElement];
}

function dot(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, fill: string, label: string, d: number, edge: string) {
  ctx.fillStyle = fill;
  ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill();
  if (edge) { ctx.strokeStyle = edge; ctx.lineWidth = 2 * d; ctx.stroke(); }
  ctx.fillStyle = '#141000'; ctx.font = `800 ${r * 1.1}px system-ui`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(label, x, y + 0.5 * d);
  ctx.textAlign = 'start'; ctx.textBaseline = 'alphabetic';
}

/** Searched floor as a see-through green layer, one pixel per cell (row 0 = lowest y, like the map). */
function searchedImage(g: Searched): HTMLCanvasElement {
  const raw = atob(g.data), img = new ImageData(g.w, g.h);
  for (let r = 0; r < g.h; r++) for (let q = 0; q < g.w; q++) {
    if (raw.charCodeAt(r * g.w + q) !== 1) continue;
    const o = ((g.h - 1 - r) * g.w + q) * 4;
    img.data[o] = 62; img.data[o + 1] = 207; img.data[o + 2] = 142; img.data[o + 3] = 110;
  }
  const c = document.createElement('canvas');
  c.width = g.w; c.height = g.h;
  c.getContext('2d')!.putImageData(img, 0, 0);
  return c;
}

export function MapView({ map, theme, compact = false, className = '', padTop = 0, onPick, children }:
  { map: MapState; theme: Theme; compact?: boolean; className?: string; padTop?: number; onPick?: (x: number, y: number) => void; children?: ReactNode }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const fit = useRef<ReturnType<typeof fitGrid> | null>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  useEffect(() => {
    const c = ref.current!;
    const ro = new ResizeObserver(() => setSize({ w: c.clientWidth, h: c.clientHeight }));
    ro.observe(c);
    return () => ro.disconnect();
  }, []);

  const v = map.view;
  const img = useMemo(() => (v ? gridImages(v.grid, PALETTE[theme]) : null), [v?.grid, theme]);
  const { searched, auto } = useDash();
  const seenImg = useMemo(() => (searched ? searchedImage(searched) : null), [searched]);
  const route = auto?.mode === 'auto' ? searched : null; // the AI's route only while it drives

  useEffect(() => {
    const c = ref.current!, d = (devicePixelRatio || 1) * appZoom(); // device px per CSS px under Size too, so the map stays sharp
    c.width = Math.round(size.w * d); c.height = Math.round(size.h * d);
    const ctx = c.getContext('2d')!, [ink, halo] = INK[theme];
    const edge = theme === 'sunlight' ? '#000000' : ''; // yellow on white is about 1.4:1: a black edge keeps path and people visible
    ctx.fillStyle = `rgb(${PALETTE[theme][0].join(',')})`;
    ctx.fillRect(0, 0, c.width, c.height);
    if (!v || !img) {
      ctx.fillStyle = ink; ctx.font = `${14 * d}px system-ui`;
      ctx.fillText(map.status || 'no LiDAR map yet', 16 * d, 28 * d);
      return;
    }
    const g = v.grid, f = (fit.current = fitGrid(g, c.width, c.height, padTop * d)), { s, offX, offY, X, Y } = f;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img[0], offX, offY, g.w * s, g.h * s);
    ctx.shadowColor = theme === 'dark' ? 'rgba(0, 0, 0, 0.8)' : 'rgba(40, 44, 52, 0.35)'; // light from top-left: obstacles stand up
    ctx.shadowOffsetX = ctx.shadowOffsetY = Math.max(1.5 * d, s * 0.45);
    ctx.shadowBlur = s * 0.6;
    ctx.drawImage(img[1], offX, offY, g.w * s, g.h * s);
    ctx.shadowColor = 'transparent'; ctx.shadowOffsetX = ctx.shadowOffsetY = ctx.shadowBlur = 0;
    if (!compact) { // faint 1 m grid: distances at a glance
      const [x0, y1] = f.toWorld(0, 0), [x1, y0] = f.toWorld(c.width, c.height);
      ctx.strokeStyle = ink; ctx.globalAlpha = 0.08; ctx.lineWidth = d;
      ctx.beginPath();
      for (let x = Math.ceil(x0); x <= x1; x++) { ctx.moveTo(X(x), 0); ctx.lineTo(X(x), c.height); }
      for (let y = Math.ceil(y0); y <= y1; y++) { ctx.moveTo(0, Y(y)); ctx.lineTo(c.width, Y(y)); }
      ctx.stroke(); ctx.globalAlpha = 1;
    }

    if (searched && seenImg) { // floor the AI's camera has searched
      const k = (searched.res / g.res) * s;
      ctx.drawImage(seenImg, X(searched.ox), Y(searched.oy + searched.h * searched.res), searched.w * k, searched.h * k);
    }
    if (route?.path.length) { // where the AI is going: dashed cyan line to a ring
      ctx.strokeStyle = '#4cc9f0'; ctx.lineWidth = 2 * d; ctx.setLineDash([5 * d, 5 * d]);
      ctx.beginPath();
      route.path.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
      ctx.stroke(); ctx.setLineDash([]);
    }
    if (route?.goal) {
      ctx.strokeStyle = '#4cc9f0'; ctx.lineWidth = 2.5 * d;
      ctx.beginPath(); ctx.arc(X(route.goal[0]), Y(route.goal[1]), 7 * d, 0, 7); ctx.stroke();
    }
    if (v.plan.path.length) {
      const w = (compact ? 2 : 3.5) * d;
      ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      ctx.beginPath();
      v.plan.path.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
      if (edge) { ctx.strokeStyle = edge; ctx.lineWidth = w + 3 * d; ctx.stroke(); }
      ctx.strokeStyle = '#ffd23f'; ctx.lineWidth = w; ctx.stroke();
    }
    const R = (compact ? 6 : 10) * d;
    dot(ctx, X(v.start[0]), Y(v.start[1]), R * 0.85, '#3ecf8e', 'E', d, edge);
    const stop = new Map(v.plan.order.map((id, k) => [id, k + 1])); // rescue order along the yellow path (lidar_map.py)
    for (const p of v.people) {
      const x = X(p.x), y = Y(p.y), col = HELP[severity(p)];
      ctx.globalAlpha = p.how === 'manual' || p.hits >= 3 ? 1 : 0.45; // seen in fewer than 3 frames: not planned yet
      if (p.posture === 'lying') {
        ctx.beginPath(); ctx.arc(x, y, R * 1.7, 0, 7);
        if (edge) { ctx.strokeStyle = edge; ctx.lineWidth = 4.5 * d; ctx.stroke(); }
        ctx.strokeStyle = col; ctx.lineWidth = 2.5 * d; ctx.stroke();
      }
      dot(ctx, x, y, R, col, String(p.id), d, edge);
      const n = stop.get(p.id);
      if (n) { // small dark badge: stop n of the rescue walk from the entrance (most need of help first)
        const bx = x + R * 0.95, by = y + R * 0.95, br = R * 0.62;
        ctx.fillStyle = '#141000'; ctx.beginPath(); ctx.arc(bx, by, br, 0, 7); ctx.fill();
        ctx.fillStyle = '#ffd23f'; ctx.font = `800 ${br * 1.3}px system-ui`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(String(n), bx, by + 0.5 * d);
        ctx.textAlign = 'start'; ctx.textBaseline = 'alphabetic';
      }
      if (!compact && size.h >= 220 && p.posture === 'lying') { // the one that matters; the people list says the rest
        ctx.font = `700 ${13 * d}px system-ui`; ctx.lineWidth = 3 * d; ctx.strokeStyle = halo; ctx.fillStyle = ink;
        ctx.strokeText(p.posture.toUpperCase(), x + R * 1.9, y - R * 0.6);
        ctx.fillText(p.posture.toUpperCase(), x + R * 1.9, y - R * 0.6);
      }
      ctx.globalAlpha = 1;
    }
    if (map.robot) { // arrow along the heading
      const [x, y, yaw] = map.robot, cx = X(x), cy = Y(y), L = (compact ? 10 : 15) * d;
      ctx.fillStyle = '#4cc9f0'; ctx.strokeStyle = edge || halo; ctx.lineWidth = 1.5 * d; // pale cyan needs the black edge on a white floor
      ctx.beginPath();
      ctx.moveTo(cx + L * Math.cos(yaw), cy - L * Math.sin(yaw));
      ctx.lineTo(cx + L * 0.65 * Math.cos(yaw + 2.4), cy - L * 0.65 * Math.sin(yaw + 2.4));
      ctx.lineTo(cx + L * 0.65 * Math.cos(yaw - 2.4), cy - L * 0.65 * Math.sin(yaw - 2.4));
      ctx.closePath(); ctx.fill(); ctx.stroke();
    }
    if (!compact) { // 1 m scale bar, bottom-left (the people card sits top-left on phones)
      const m = s / g.res, b = c.height - 12 * d;
      ctx.strokeStyle = ink; ctx.fillStyle = ink; ctx.lineWidth = 2 * d;
      ctx.beginPath(); ctx.moveTo(12 * d, b); ctx.lineTo(12 * d + m, b); ctx.stroke();
      ctx.font = `600 ${13 * d}px system-ui`; ctx.fillText('1 m', 12 * d, b - 6 * d);
      if (searched) { // legend for the green layer
        const lx = 12 * d + m + 14 * d;
        ctx.fillStyle = 'rgba(62, 207, 142, 0.8)'; ctx.fillRect(lx, b - 15 * d, 10 * d, 10 * d);
        ctx.fillStyle = ink; ctx.fillText(`searched ${Math.round(searched.searched * 100)}%`, lx + 14 * d, b - 6 * d);
      }
    }
  }, [size, v, img, map.robot, map.status, theme, compact, padTop, searched, seenImg, route]);

  const n = v?.people.length ?? 0;
  return (
    <div className={`map ${className} ${onPick ? 'picking' : ''}`}>
      <canvas ref={ref} role="img"
        onPointerDown={(e) => { // canvas px per pointer px, so it holds under the Size (zoom) setting too
          const f = fit.current, c = ref.current!, r = pointerRect(c);
          if (!onPick || !f || !r.width) return;
          onPick(...f.toWorld(((e.clientX - r.left) * c.width) / r.width, ((e.clientY - r.top) * c.height) / r.height));
        }} aria-label={v ? `LiDAR map, ${n} ${n === 1 ? 'person' : 'people'} found` : `LiDAR map: ${map.status}`} />
      {children}
    </div>
  );
}
