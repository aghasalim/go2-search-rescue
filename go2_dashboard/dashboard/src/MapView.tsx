// LiDAR map from perception/lidar_map.py's /state, drawn like perception/lidar_dashboard.html's drawMap.
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { MapState, MapView as View, Theme } from './types.ts';
import { fitGrid } from './logic.ts';
import { pointerRect } from './settings.ts';

// cell codes 0 not mapped, 1 free, 2 near obstacles, 3 too tight, 4 obstacle
const PALETTE: Record<Theme, number[][]> = {
  dark: [[21, 23, 28], [56, 62, 72], [56, 62, 72], [70, 72, 76], [190, 196, 205]],
  sunlight: [[214, 217, 222], [255, 255, 255], [255, 255, 255], [238, 232, 220], [40, 44, 52]],
};
const INK: Record<Theme, [string, string]> = { dark: ['#e6e8ec', '#0b0d11'], sunlight: ['#000000', '#ffffff'] };

function gridImage(g: View['grid'], pal: number[][]): HTMLCanvasElement {
  const raw = atob(g.data), img = new ImageData(g.w, g.h);
  for (let r = 0; r < g.h; r++) for (let q = 0; q < g.w; q++) {
    const p = pal[raw.charCodeAt(r * g.w + q)] ?? pal[0], o = ((g.h - 1 - r) * g.w + q) * 4; // row 0 = lowest y: flip
    img.data[o] = p[0]; img.data[o + 1] = p[1]; img.data[o + 2] = p[2]; img.data[o + 3] = 255;
  }
  const c = document.createElement('canvas');
  c.width = g.w; c.height = g.h;
  c.getContext('2d')!.putImageData(img, 0, 0);
  return c;
}

function dot(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, fill: string, label: string, d: number) {
  ctx.fillStyle = fill;
  ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill();
  ctx.fillStyle = '#141000'; ctx.font = `800 ${r * 1.1}px system-ui`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(label, x, y + 0.5 * d);
  ctx.textAlign = 'start'; ctx.textBaseline = 'alphabetic';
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
  const img = useMemo(() => (v ? gridImage(v.grid, PALETTE[theme]) : null), [v?.grid, theme]);

  useEffect(() => {
    const c = ref.current!, d = devicePixelRatio || 1;
    c.width = Math.round(size.w * d); c.height = Math.round(size.h * d);
    const ctx = c.getContext('2d')!, [ink, halo] = INK[theme];
    ctx.fillStyle = `rgb(${PALETTE[theme][0].join(',')})`;
    ctx.fillRect(0, 0, c.width, c.height);
    if (!v || !img) {
      ctx.fillStyle = ink; ctx.font = `${14 * d}px system-ui`;
      ctx.fillText(map.status || 'no LiDAR map yet', 16 * d, 28 * d);
      return;
    }
    const g = v.grid, f = (fit.current = fitGrid(g, c.width, c.height, padTop * d)), { s, offX, offY, X, Y } = f;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, offX, offY, g.w * s, g.h * s);
    if (!compact) { // faint 1 m grid: distances at a glance
      const [x0, y1] = f.toWorld(0, 0), [x1, y0] = f.toWorld(c.width, c.height);
      ctx.strokeStyle = ink; ctx.globalAlpha = 0.08; ctx.lineWidth = d;
      ctx.beginPath();
      for (let x = Math.ceil(x0); x <= x1; x++) { ctx.moveTo(X(x), 0); ctx.lineTo(X(x), c.height); }
      for (let y = Math.ceil(y0); y <= y1; y++) { ctx.moveTo(0, Y(y)); ctx.lineTo(c.width, Y(y)); }
      ctx.stroke(); ctx.globalAlpha = 1;
    }

    if (v.plan.path.length) {
      ctx.strokeStyle = '#ffd23f'; ctx.lineWidth = (compact ? 2 : 3.5) * d; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      ctx.beginPath();
      v.plan.path.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
      ctx.stroke();
    }
    const R = (compact ? 6 : 10) * d;
    dot(ctx, X(v.start[0]), Y(v.start[1]), R * 0.85, '#3ecf8e', 'E', d);
    for (const p of v.people) {
      const x = X(p.x), y = Y(p.y);
      ctx.globalAlpha = p.how === 'manual' || p.hits >= 3 ? 1 : 0.45; // seen in fewer than 3 frames: not planned yet
      if (p.posture === 'lying') {
        ctx.strokeStyle = '#ffd23f'; ctx.lineWidth = 2.5 * d;
        ctx.beginPath(); ctx.arc(x, y, R * 1.7, 0, 7); ctx.stroke();
      }
      dot(ctx, x, y, R, '#ffd23f', String(p.id), d);
      if (!compact && size.h >= 220 && p.posture === 'lying') { // the one that matters; the people list says the rest
        ctx.font = `700 ${12 * d}px system-ui`; ctx.lineWidth = 3 * d; ctx.strokeStyle = halo; ctx.fillStyle = ink;
        ctx.strokeText(p.posture.toUpperCase(), x + R * 1.9, y - R * 0.6);
        ctx.fillText(p.posture.toUpperCase(), x + R * 1.9, y - R * 0.6);
      }
      ctx.globalAlpha = 1;
    }
    if (map.robot) { // arrow along the heading
      const [x, y, yaw] = map.robot, cx = X(x), cy = Y(y), L = (compact ? 10 : 15) * d;
      ctx.fillStyle = '#4cc9f0'; ctx.strokeStyle = halo; ctx.lineWidth = 1.5 * d;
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
      ctx.font = `600 ${11 * d}px system-ui`; ctx.fillText('1 m', 12 * d, b - 6 * d);
    }
  }, [size, v, img, map.robot, map.status, theme, compact, padTop]);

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
