// 3D LiDAR points from lidar_map.py's /cloud, drawn like lidar_dashboard.html's draw3d (own tiny renderer, works offline).
import { useEffect, useRef, useState } from 'react';
import type { MapState } from './types.ts';
import { MAP } from './data.ts';

function heat(t: number): [number, number, number] { // height colour: blue 0 m, green 0.6, yellow 1.2, red 1.8
  const k = [[40, 90, 220], [40, 200, 120], [240, 210, 60], [230, 70, 50]];
  t = Math.max(0, Math.min(0.999, t)) * 3;
  const i = Math.floor(t), f = t - i, a = k[i], b = k[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

export function Cloud3D({ map }: { map: MapState }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [cloud, setCloud] = useState<Float32Array | null>(null);
  const [cam, setCam] = useState({ az: 0, el: 0.95, zoom: 1 });
  const got = useRef({ version: -1, at: 0 }), drag = useRef<[number, number] | null>(null);

  useEffect(() => { // fetch when the map changed, at most every 3 s (big over Wi-Fi)
    const v = map.version ?? -1;
    if (!MAP || v === got.current.version || Date.now() - got.current.at < 3000) return;
    got.current = { version: v, at: Date.now() };
    fetch(`${MAP}/cloud`).then((r) => r.arrayBuffer()).then((b) => setCloud(new Float32Array(b))).catch(() => {});
  }, [map.version, map.view]);

  useEffect(() => {
    const c = ref.current!, d = devicePixelRatio || 1, W = (c.width = Math.round(c.clientWidth * d)), H = (c.height = Math.round(c.clientHeight * d));
    const ctx = c.getContext('2d')!;
    ctx.fillStyle = '#0b0d11';
    ctx.fillRect(0, 0, W, H);
    const g = map.view?.grid;
    if (!cloud || !g || !W || !H) return;
    const cx = g.ox + (g.w * g.res) / 2, cy = g.oy + (g.h * g.res) / 2;
    const dist = (Math.max(g.w, g.h) * g.res * 1.1) / cam.zoom, F = Math.min(W, H);
    const ca = Math.cos(cam.az), sa = Math.sin(cam.az), ce = Math.cos(cam.el), se = Math.sin(cam.el);
    const img = ctx.getImageData(0, 0, W, H), px = img.data, zb = new Float32Array(W * H).fill(1e9), sz = Math.max(1, Math.round(1.5 * d));
    for (let i = 0; i < cloud.length; i += 3) {
      const z = cloud[i + 2];
      if (z > 1.8) continue; // hide the ceiling
      const dx = cloud[i] - cx, dy = cloud[i + 1] - cy, x1 = dx * ca + dy * sa, y1 = -dx * sa + dy * ca, depth = y1 * ce - z * se + dist;
      if (depth < 0.1) continue;
      const u = (W / 2 + (F * x1) / depth) | 0, v = (H / 2 - (F * (y1 * se + z * ce)) / depth) | 0;
      if (u < 0 || v < 0 || u >= W - sz || v >= H - sz) continue;
      const col = heat(z / 1.8);
      for (let a = 0; a < sz; a++) for (let b = 0; b < sz; b++) {
        const o = (v + a) * W + u + b;
        if (depth >= zb[o]) continue;
        zb[o] = depth;
        px[o * 4] = col[0]; px[o * 4 + 1] = col[1]; px[o * 4 + 2] = col[2]; px[o * 4 + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [cloud, cam, map.view]);

  return (
    <div className="map cloud">
      <canvas ref={ref} role="img" aria-label="3D LiDAR points, colour = height. Drag to turn, wheel to zoom."
        onPointerDown={(e) => { drag.current = [e.clientX, e.clientY]; e.currentTarget.setPointerCapture(e.pointerId); }}
        onPointerMove={(e) => {
          if (!drag.current) return;
          const [x, y] = drag.current;
          drag.current = [e.clientX, e.clientY];
          setCam((c) => ({ ...c, az: c.az + (e.clientX - x) * 0.01, el: Math.max(0.05, Math.min(1.55, c.el + (e.clientY - y) * 0.01)) }));
        }}
        onPointerUp={() => (drag.current = null)}
        onWheel={(e) => setCam((c) => ({ ...c, zoom: c.zoom * (e.deltaY < 0 ? 1.1 : 1 / 1.1) }))} />
      <span className="chip" style={{ left: 10, top: 10 }}>{cloud ? '3D points · drag to turn' : '3D points: waiting for the map laptop'}</span>
    </div>
  );
}
