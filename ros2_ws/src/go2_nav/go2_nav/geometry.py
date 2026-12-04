"""Pure helpers (no ROS): point cloud -> scan, sector distances, the safety rule."""
import math

import numpy as np


def cloud_to_scan(points, z_min=0.05, z_max=0.6, n_beams=360,
                  range_min=0.2, range_max=10.0):
    """Flatten an Nx3 cloud (base_link frame, metres) into a 360 deg scan.

    Keeps the points between z_min and z_max (the slice the body can hit),
    returns n_beams ranges from -pi to pi, inf where a beam saw nothing.
    """
    ranges = np.full(n_beams, np.inf, dtype=np.float32)
    if points is None or len(points) == 0:
        return ranges
    p = np.asarray(points, dtype=np.float32)
    p = p[(p[:, 2] >= z_min) & (p[:, 2] <= z_max)]
    r = np.hypot(p[:, 0], p[:, 1])
    keep = (r >= range_min) & (r <= range_max)
    p, r = p[keep], r[keep]
    if len(r) == 0:
        return ranges
    a = np.arctan2(p[:, 1], p[:, 0])
    idx = ((a + math.pi) / (2 * math.pi) * n_beams).astype(int) % n_beams
    np.minimum.at(ranges, idx, r)
    return ranges


def sector_min(ranges, angle_min, angle_inc, centre, half_width,
               range_min=0.0, range_max=float("inf")):
    """Closest valid range within centre +- half_width (rad). inf if none."""
    best = float("inf")
    for i, r in enumerate(ranges):
        if not math.isfinite(r) or r < range_min or r > range_max:
            continue
        d = (angle_min + i * angle_inc - centre + math.pi) % (2 * math.pi) - math.pi
        if abs(d) <= half_width and r < best:
            best = r
    return best


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def guard(vx, vy, wz, *, estop, cmd_age, scan_age, obstacle,
          max_v=0.4, max_w=0.8, stop_at=0.55, slow_at=1.0,
          cmd_timeout=0.5, scan_timeout=0.5):
    """Return the (vx, vy, wz) that is safe to send to the dog.

    obstacle: closest range (m, from base_link) in the direction of motion.
    Zero on e-stop, old command or old scan. Linear speed is scaled down
    between slow_at and stop_at and cut below stop_at; turning stays allowed.
    """
    if estop or cmd_age > cmd_timeout or scan_age > scan_timeout:
        return 0.0, 0.0, 0.0
    vx, vy = clamp(vx, -max_v, max_v), clamp(vy, -max_v, max_v)
    wz = clamp(wz, -max_w, max_w)
    if math.hypot(vx, vy) > 1e-3:
        if obstacle < stop_at:
            vx = vy = 0.0
        elif obstacle < slow_at:
            k = (obstacle - stop_at) / (slow_at - stop_at)
            vx, vy = vx * k, vy * k
    return vx, vy, wz
