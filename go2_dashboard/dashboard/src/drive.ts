// Driving by hand, as controller/index.html: sticks and W A S D / Q E keys -> POST /cmd at 10 Hz while held,
// one zero on release; the server's watchdog stops the robot 0.5 s after the last command.
import { toCmd, type DriveInput } from './logic.ts';
import { act, driving } from './data.ts';
import { getPrefs } from './settings.ts';

export const input: DriveInput = { move: [0, 0], turn: 0, one: [0, 0], keys: new Set() };
const resetters = new Set<() => void>();

/** Sticks register here to snap back when driving ends (STOP, tab hidden, mode change). */
export function onReset(f: () => void) {
  resetters.add(f);
  return () => void resetters.delete(f);
}
export function resetSticks() {
  input.move = [0, 0]; input.turn = 0; input.one = [0, 0]; input.keys.clear();
  resetters.forEach((f) => f());
}
export function stopNow() {
  resetSticks();
  act.stop();
}

const DRIVE_KEYS = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE']);
addEventListener('keydown', (e) => {
  if (DRIVE_KEYS.has(e.code) && driving() && !(e.target instanceof HTMLInputElement)) input.keys.add(e.code);
});
addEventListener('keyup', (e) => input.keys.delete(e.code));
addEventListener('blur', resetSticks);
document.addEventListener('visibilitychange', () => document.hidden && resetSticks()); // phone locked, app switched

let was = false;
let wasDriving = false;
setInterval(() => {
  const on = driving();
  if (wasDriving && !on) resetSticks();
  wasDriving = on;
  const c = on ? toCmd(input, getPrefs().speed) : { vx: 0, vy: 0, wz: 0 };
  const moving = c.vx !== 0 || c.vy !== 0 || c.wz !== 0;
  if (moving || was) act.drive(c);
  was = moving;
}, 100);
