"""Robot backends for the bridge.

Both have the same three methods:
    read()  -> dict(pose=(x, y, yaw), vel=(vx, vy, wz), points=Nx3 | None,
                    image=HxWx3 uint8 BGR | None, battery=(volts, percent) | None)
    send_velocity(vx, vy, wz)   body frame, m/s and rad/s
    stop()

FakeGo2 is a 2-D room for testing SLAM / Nav2 / the guard without the dog.
LecturerSdk wraps the lecturers' Go2 SDK (Wi-Fi). Its calls are TODO until we
have the SDK on Friday 4 Dec.
"""
import math
import time

import numpy as np

# Howest classroom arena (KWE.A.1.103). PLACEHOLDER sizes: measure the room
# and the table rows on Fri 4 Dec and put the real numbers here.
# Room 6 x 8 m, door at (0.5, 0.5). Boxes are (x_min, y_min, x_max, y_max).
ROOM = (0.0, 0.0, 6.0, 8.0)
BOXES = [
    (2.0, 2.0, 3.2, 2.8),   # table row 1
    (1.0, 5.5, 2.8, 6.1),   # table row 2
    (4.2, 4.5, 5.0, 5.3),   # lecturer desk / cabinet
    (3.6, 6.8, 4.4, 7.0),   # person lying on the floor (victim)
]


class FakeGo2:
    def __init__(self, x=0.5, y=0.5, yaw=math.pi / 4, noise=0.01, seed=0):
        self.x, self.y, self.yaw = x, y, yaw
        self.cmd = (0.0, 0.0, 0.0)
        self.vel = (0.0, 0.0, 0.0)
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.t = time.monotonic()
        self.hit = False

    def _blocked(self, x, y, r=0.3):
        x0, y0, x1, y1 = ROOM
        if not (x0 + r <= x <= x1 - r and y0 + r <= y <= y1 - r):
            return True
        return any(bx0 - r <= x <= bx1 + r and by0 - r <= y <= by1 + r
                   for bx0, by0, bx1, by1 in BOXES)

    def _step(self):
        now = time.monotonic()
        dt, self.t = min(now - self.t, 0.2), now
        vx, vy, wz = self.cmd
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        nx = self.x + (vx * c - vy * s) * dt
        ny = self.y + (vx * s + vy * c) * dt
        self.yaw = (self.yaw + wz * dt + math.pi) % (2 * math.pi) - math.pi
        self.hit = self._blocked(nx, ny)
        if self.hit:              # a real dog would bump; here it just stops
            self.vel = (0.0, 0.0, wz)
        else:
            self.x, self.y, self.vel = nx, ny, (vx, vy, wz)

    def _ray(self, ang, max_r=10.0):
        """Distance from the robot along world angle ang to the first wall/box."""
        dx, dy = math.cos(ang), math.sin(ang)
        best = max_r
        x0, y0, x1, y1 = ROOM
        for bx0, by0, bx1, by1, inside in [(x0, y0, x1, y1, True)] + \
                [(*b, False) for b in BOXES]:
            for t in _slab_hits(self.x, self.y, dx, dy, bx0, by0, bx1, by1, inside):
                if 0 < t < best:
                    best = t
        return best

    def read(self):
        self._step()
        pts = []
        for i in range(360):
            a = math.radians(i - 180)
            r = self._ray(self.yaw + a) + self.rng.normal(0, self.noise)
            if r < 9.9:
                pts.append((r * math.cos(a), r * math.sin(a), 0.2))
        return dict(pose=(self.x, self.y, self.yaw), vel=self.vel,
                    points=np.array(pts, dtype=np.float32), image=None,
                    battery=(28.0, 80.0))

    def send_velocity(self, vx, vy, wz):
        self.cmd = (vx, vy, wz)

    def stop(self):
        self.cmd = (0.0, 0.0, 0.0)


def _slab_hits(px, py, dx, dy, x0, y0, x1, y1, inside):
    """Ray parameters t where the ray from (px, py) crosses the box edges."""
    out = []
    for edge, along in ((x0, 0), (x1, 0), (y0, 1), (y1, 1)):
        d = dx if along == 0 else dy
        if abs(d) < 1e-9:
            continue
        t = (edge - (px if along == 0 else py)) / d
        other = (py + t * dy) if along == 0 else (px + t * dx)
        lo, hi = (y0, y1) if along == 0 else (x0, x1)
        if lo <= other <= hi:
            out.append(t)
    return out


class LecturerSdk:
    """TODO(Fri 4 Dec): fill in with the lecturers' Go2 SDK calls.

    What the bridge needs from the SDK:
      * pose + velocity (odometry) of the body,
      * the LiDAR cloud as Nx3 in the body frame (x forward, z up, metres);
        if the SDK gives it in the odom/world frame, transform it with the pose,
      * the front camera frame as a BGR numpy array,
      * battery voltage / percent,
      * a velocity command (vx, vy, wz) and a stop / damp call.
    """

    def __init__(self, host):
        raise NotImplementedError(
            f"LecturerSdk({host}): wire the lecturers' SDK here, "
            "use backend:=fake until then")

    def read(self):
        raise NotImplementedError

    def send_velocity(self, vx, vy, wz):
        raise NotImplementedError

    def stop(self):
        raise NotImplementedError
