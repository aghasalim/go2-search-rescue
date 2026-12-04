"""Self-check for the pure helpers and the fake robot. Run: python3 test/test_geometry.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from go2_nav.backends import FakeGo2  # noqa: E402
from go2_nav.geometry import cloud_to_scan, guard, sector_min  # noqa: E402


def test_cloud_to_scan():
    pts = np.array([[1.0, 0.0, 0.3],    # ahead, in the slice
                    [2.0, 0.0, 0.3],    # behind the first one, same beam
                    [0.0, 1.5, 0.3],    # left
                    [0.0, -1.0, 1.5],   # too high: ignored
                    [0.1, 0.0, 0.3]])   # closer than range_min: ignored
    r = cloud_to_scan(pts, n_beams=360)
    assert abs(r[180] - 1.0) < 1e-6          # beam at 0 rad = index 180
    assert abs(r[270] - 1.5) < 1e-6          # +90 deg
    assert math.isinf(r[90])                 # -90 deg: only the high point
    assert math.isinf(cloud_to_scan(None)[0])


def test_sector_min():
    ranges = [math.inf] * 360
    ranges[180] = 0.7                        # straight ahead
    ranges[0] = 0.3                          # straight behind
    inc = 2 * math.pi / 360
    assert sector_min(ranges, -math.pi, inc, 0.0, math.radians(30)) == 0.7
    assert sector_min(ranges, -math.pi, inc, math.pi, math.radians(30)) == 0.3
    assert sector_min([float("nan")] * 4, 0, 1, 0, 1) == math.inf


def test_guard():
    ok = dict(estop=False, cmd_age=0.1, scan_age=0.1, obstacle=5.0)
    assert guard(1.0, 0, 2.0, **ok) == (0.4, 0.0, 0.8)                     # clamped
    assert guard(0.3, 0, 0.5, **{**ok, "estop": True}) == (0, 0, 0)
    assert guard(0.3, 0, 0.5, **{**ok, "cmd_age": 1.0}) == (0, 0, 0)
    assert guard(0.3, 0, 0.5, **{**ok, "scan_age": 1.0}) == (0, 0, 0)
    assert guard(0.3, 0, 0.5, **{**ok, "obstacle": 0.4}) == (0, 0, 0.5)    # turn only
    vx, _, _ = guard(0.4, 0, 0, **{**ok, "obstacle": 0.775})               # halfway
    assert abs(vx - 0.2) < 1e-9


def test_fake_robot():
    r = FakeGo2(x=1.0, y=1.0, yaw=0.0, noise=0.0)
    s = r.read()
    scan = cloud_to_scan(s["points"])
    assert abs(scan[180] - 5.0) < 0.02       # wall at x = 6 m, 5 m ahead
    assert abs(scan[90] - 1.0) < 0.02        # wall at y = 0, 1 m to the right
    r.t -= 0.1                               # pretend 0.1 s passed
    r.send_velocity(1.0, 0.0, 0.0)
    r.read()
    assert r.x > 1.05


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
