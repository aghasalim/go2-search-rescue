// Self-check: `npm run check` (Node runs TypeScript directly).
import assert from 'node:assert/strict';
import { alertOf, clock, describe, fitGrid, modeOf, nearest, newPerson, pickLayout, rankPeople, relative, toCmd, TURN } from './logic.ts';
import type { Autonomy, ControllerState } from './types.ts';

// layouts: phones upright/sideways, tablets, laptops, a short laptop window
assert.equal(pickLayout(390, 844), 'upright');
assert.equal(pickLayout(844, 390), 'cockpit');
assert.equal(pickLayout(932, 430), 'cockpit');
assert.equal(pickLayout(820, 1180), 'upright');
assert.equal(pickLayout(1180, 820), 'split');
assert.equal(pickLayout(1280, 800), 'split');
assert.equal(pickLayout(1200, 480), 'cockpit');
assert.equal(pickLayout(820, 1073, true), 'tablet'); // iPad Air 11" in Safari, upright
assert.equal(pickLayout(1180, 713, true), 'tablet'); // and sideways
assert.equal(pickLayout(590, 713, true), 'upright'); // half-screen Split View
assert.equal(pickLayout(390, 664, true), 'upright');
assert.equal(pickLayout(852, 340, true), 'cockpit');
assert.equal(pickLayout(1180 / 1.25, 713 / 1.25, true), 'cockpit'); // iPad sideways at Size 125 %: the grid would leave the camera a strip
assert.equal(pickLayout(820 / 1.25, 1073 / 1.25, true), 'tablet'); // upright at 125 % still fits
assert.equal(pickLayout(820 / 1.5, 1073 / 1.5, true), 'upright');

assert.equal(describe('FRONTIER_2'), 'Exploring frontier 2');
assert.equal(describe('RETURN_TO_ENTRANCE'), 'Returning to entrance');
assert.equal(describe('SOMETHING_NEW'), 'SOMETHING_NEW');
assert.equal(clock(192), '03:12');

// robot at the origin facing +y: a person at +y is ahead, at +x is to the right (negative bearing)
const r: [number, number, number] = [0, 0, Math.PI / 2];
assert.ok(Math.abs(relative({ x: 0, y: 2 }, r).bearing) < 1e-9);
assert.ok(Math.abs(relative({ x: 3, y: 0 }, r).bearing + Math.PI / 2) < 1e-9);
assert.equal(relative({ x: 3, y: 4 }, [0, 0, 0]).dist, 5);
assert.ok(Math.abs(relative({ x: -1, y: -0.01 }, [0, 0, 3]).bearing) < 0.2); // wraps across +-pi

const ranked = rankPeople([
  { id: 1, x: 1, y: 0, posture: 'sitting', hits: 3, how: 'lidar' },
  { id: 2, x: 9, y: 0, posture: 'lying', hits: 3, how: 'lidar' },
  { id: 3, x: 5, y: 0, posture: 'lying', hits: 3, how: 'lidar' },
  { id: 4, x: 0.5, y: 0, posture: 'standing', hits: 3, how: 'lidar' },
  { id: 5, x: 7, y: 0, posture: 'person', hits: 3, how: 'lidar' },
], [0, 0, 0]);
assert.deepEqual(ranked.map((p) => p.id), [3, 2, 1, 5, 4]); // lying, sitting / unknown, standing; nearest first in each

// modes and alerts
const ctrl = (stopped = false, battery: number | null = 80): ControllerState => ({ stopped, moving: false, robot: { link: 'ok', posture: '', battery } });
const ai = (mode: Autonomy['mode'], stuck_s = 0): Autonomy => ({ mode, decision: 'FRONTIER_1', since_s: 0, stuck_s, episode_s: 0 });
assert.equal(modeOf({ link: true, ctrl: ctrl(), auto: null }), 'noai');
assert.equal(modeOf({ link: false, ctrl: ctrl(true), auto: ai('auto') }), 'nolink');
assert.equal(alertOf({ link: true, ctrl: ctrl(), auto: ai('auto', 2) }), null);
assert.equal(alertOf({ link: true, ctrl: ctrl(), auto: ai('auto', 6) }), 'slowing');
assert.equal(alertOf({ link: true, ctrl: ctrl(), auto: ai('auto', 12) }), 'stuck');
assert.equal(alertOf({ link: true, ctrl: ctrl(false, 15), auto: ai('auto', 6) }), 'battery', 'battery beats slowing');
assert.equal(alertOf({ link: true, ctrl: ctrl(false, 15), auto: ai('auto', 12) }), 'stuck', 'stuck beats battery');
assert.equal(alertOf({ link: true, ctrl: ctrl(true), auto: ai('paused', 30) }), 'stopped');
assert.equal(alertOf({ link: true, ctrl: ctrl(), auto: ai('manual', 30) }), null, 'not stuck while you drive');
assert.equal(alertOf({ link: false, ctrl: ctrl(true), auto: null }), 'nolink');

const ppl = [
  { id: 1, x: 0, y: 0, posture: 'lying', hits: 9, how: 'lidar' },
  { id: 2, x: 0, y: 0, posture: 'person', hits: 1, how: 'lidar' }, // not confirmed yet
  { id: 3, x: 0, y: 0, posture: 'person', hits: 1, how: 'manual' },
];
assert.equal(newPerson(ppl, new Set([1]))?.id, 3);
assert.equal(newPerson(ppl, new Set([1, 3])), undefined);

// driving: stick up = forward, stick left = strafe left (+vy), turn stick right = clockwise (-wz)
const idle = () => ({ move: [0, 0] as [number, number], turn: 0, one: [0, 0] as [number, number], keys: new Set<string>() });
assert.deepEqual(toCmd(idle(), 0.4), { vx: 0, vy: 0, wz: 0 });
assert.ok(!Object.is(toCmd(idle(), 0.4).vx, -0), 'no -0');
assert.deepEqual(toCmd({ ...idle(), move: [-1, -1] }, 0.5), { vx: 0.5, vy: 0.5, wz: 0 });
assert.deepEqual(toCmd({ ...idle(), turn: 1 }, 0.5), { vx: 0, vy: 0, wz: -TURN });
assert.deepEqual(toCmd({ ...idle(), move: [0.05, -0.05] }, 0.5), { vx: 0, vy: 0, wz: 0 }, 'dead zone');
assert.deepEqual(toCmd({ ...idle(), one: [1, -1] }, 0.4), { vx: 0.4, vy: 0, wz: -TURN }, 'one-hand stick: forward + turn, no strafe');
assert.deepEqual(toCmd({ ...idle(), keys: new Set(['KeyW', 'KeyA', 'KeyE']) }, 0.4), { vx: 0.4, vy: 0.4, wz: -TURN });
assert.deepEqual(toCmd({ ...idle(), move: [0, -1], keys: new Set(['KeyW']) }, 0.4), { vx: 0.4, vy: 0, wz: 0 }, 'stick + key capped at full');

const n = nearest([[2, 0], [0.8, 0.1], [0, 1.5], [0, -0.4], [-3, 0]]);
assert.ok(Math.abs(n.front - Math.hypot(0.8, 0.1)) < 1e-9 && n.left === 1.5 && n.right === 0.4 && n.back === 3);
assert.equal(nearest([]).front, Infinity);

const g = { w: 160, h: 80, res: 0.05, ox: -1, oy: 2 }, f = fitGrid(g, 400, 400);
const [wx, wy] = f.toWorld(f.X(3.2), f.Y(4.1));
assert.ok(Math.abs(wx - 3.2) < 1e-9 && Math.abs(wy - 4.1) < 1e-9, 'canvas <-> world round trip');
assert.ok(f.Y(g.oy) > f.Y(g.oy + 1), 'north is up');
const t = fitGrid({ ...g, h: 160 }, 400, 400, 56); // tall map under the phone's people card
assert.ok(t.Y(g.oy + 160 * g.res) >= 56 && Math.abs(t.toWorld(t.X(0), t.Y(3))[1] - 3) < 1e-9, 'top kept clear');

console.log('logic check ok');
