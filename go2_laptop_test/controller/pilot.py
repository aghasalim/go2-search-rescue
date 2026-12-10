"""AI pilot for the Go2, run inside controller/server.py on the laptop. Pure Python, no ROS, no ML.

It never talks to the robot: every 0.1 s step() returns a velocity, and server.py's Controller decides whether it may be
sent. STOP, Pause AI and a hand on the stick always win (Controller.ai_tick). Behaviour, most important first:
  1. an order from the dashboard: go to person #n or return to the entrance -> drive there along a path planned on the
     LiDAR map (around desks), then report and pause; explore a tapped spot -> drive there, search the floor within
     AREA_R of it again (as in 3, lying people included), then pause;
  2. a lying person in the camera (detector + crop posture, perception/yolo_person_node.py) -> walk up to them, stop and
     report for a few seconds, then search on (they are not approached again): finding people never ends the search;
  3. otherwise search the room: drive to the nearest floor the camera has not looked at yet, or to the edge of the map
     next to unmapped space it has not looked into (behind desks, through doors: the LiDAR maps it once the dog is
     there). When nothing of either is left that it can reach, every person in the room has been found: it walks back
     to the entrance and pauses ("Search done"). The map laptop (perception/lidar_map.py) draws the rescue path from
     the entrance: most need of help first (lying, sitting, standing), shortest within each.
     SmolVLA's move (ai/smolvla_driver.py) is used only while this search has had no map at all: it sees one frame and
     remembers nothing, so it cannot tell which floor is searched and would never finish the room. A map that drops out
     for a moment (a missed /state poll: the Mac busy with SmolVLA) makes the dog wait, and the search keeps its memory.
     SmolVLA was trained to stop 1 m in front of a person: when it stands still REPORT_S, the pilot moves on by itself.
Speeds are capped at 0.3 m/s and 0.5 rad/s; walking stops STOP_AT before any LiDAR point in its path (turning stays
allowed). Without a map position it falls back to turning on the spot and walking a bit.
"""
import base64
import heapq
import math

MAX_V, MAX_W = 0.3, 0.5        # AI speed caps (the hand caps in server.py are higher), times Pilot.speed
SPEED_RANGE = (0.5, 2.0)       # dashboard AI speed slider: 0.15-0.6 m/s, 0.25-1.0 rad/s
STOP_AT, SLOW_AT = 0.45, 0.7   # m from the body centre (base_link; the nose is ~0.35 m ahead of it): stop / slow down
                               # (10 Dec: was 0.5 / 0.8; lowered so it gets nearer to people and through desk gaps)
CORRIDOR = 0.18                # half-width of the path checked ahead (Go2 is 0.31 m wide): door frames beside it are fine
SIDE = 0.40                    # something this close beside the path (up to 0.6 m ahead): walk at half speed
TURN_NEAR, TURN_SLOW = 0.45, 0.25   # anything this close (any side): turn at most this fast (the 0.7 m body sweeps around)
BODY_X, BODY_Y = 0.36, 0.16    # the dog's own footprint around base_link: map obstacles inside it are stale (it stands there)
MAP_NEAR = 1.5                 # obstacles of the 3D map this close are added to the live 2D scan
PLAN_CLEAR, TIGHT_COST = 0.22, 20.0   # (10 Dec: was 0.30) routes keep this far from obstacles (> CORRIDOR, so the obstacle rule does not stop
                               # the dog on its own route); closer cells cost this much: used only to get out of a tight spot
ESCAPE = 0.5                   # ... and only to walk out of the tight spot the dog stands in, this far at most: a route
                               # never goes into a narrower gap (the obstacle rule would hold the dog in it for good)
HFOV = math.radians(89)        # Go2 front camera, cameras/go2_v0_89deg.json
VIEW_R, VIEW_HALF = 3.5, math.radians(40)   # floor counted as searched: this far from the dog, this wide, line of sight
NEAR_SEEN = 0.6                # floor this close around the dog counts as searched
MIN_GOAL = 1.0                 # search toward unsearched floor at least this far away
LOOKAHEAD = 0.6                # follow a planned path by aiming at its point this far ahead
REPLAN_S, GIVE_UP_S, REPORT_S = 2.0, 6.0, 3.0   # path refresh; unreachable search goal; stand still to report a person
STOP_AREA = 0.4                # visual approach: stop when the person's box covers this much of the image
SEARCH_W, WANDER_S = 0.3, 5.0  # no-map search: turn rate (rad/s), then walk this long after each full turn
AREA_R = 2.0                   # "Explore a spot": once there, search the floor this close to the tapped spot, then pause
EXPLORE_NEAR = 1.0             # ... "there" = this close: a tap on a desk or wall still works (lab map: 11 of 12 taps, 7 at 0.3 m)
PERSON_ERR = 0.5               # a reported person's remembered position can be this far off (sims: 4-5 re-approaches of 2 people -> 3)
ZERO = (0.0, 0.0, 0.0)
# what the dashboard shows (go2_dashboard/dashboard/src/logic.ts describes them)
GOING = {"person": "APPROACH_PERSON", "entrance": "RETURN_TO_ENTRANCE", "explore": "EXPLORE_HERE", "home": "RETURN_TO_ENTRANCE"}
DONE = {"person": "STOP_AND_REPORT", "entrance": "AT_ENTRANCE", "explore": "EXPLORED", "home": "SEARCH_COMPLETE"}
NB = [(0, 1, 1.0), (0, -1, 1.0), (1, 0, 1.0), (-1, 0, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clearance(points, vx, vy):
    """LiDAR points ([[x, y], ...] robot frame, x forward, y left) -> (ahead, beside, around): distance to the closest
    point in the dog's path (ahead in the direction of motion, within CORRIDOR of its centre line), whether something is
    close beside that path, and the distance to the closest point at all."""
    n = math.hypot(vx, vy)
    c, s = (vx / n, vy / n) if n > 1e-3 else (1.0, 0.0)
    ahead, beside, around = math.inf, False, math.inf
    for x, y in points:
        around = min(around, math.hypot(x, y))
        f, lat = x * c + y * s, abs(y * c - x * s)
        if f > 0 and lat < CORRIDOR:
            ahead = min(ahead, f)
        elif 0 < f < 0.6 and lat < SIDE:
            beside = True
    return (ahead if n > 1e-3 else math.inf), beside, around


def obstacle_ahead(points, vx, vy):
    return clearance(points, vx, vy)[0]


def guard(vx, vy, wz, ahead, beside=False, around=math.inf, scale=1.0):
    """The safety rule of Salim's go2_nav/geometry.py: caps, then slow down before an obstacle and stop at STOP_AT;
    plus half speed with something close beside the path and slow turning with anything close around the body.
    scale: the dashboard's AI speed (SPEED_RANGE) times the caps; the stop distances and TURN_SLOW stay."""
    vx, vy, wz = (max(-m, min(m, v)) for v, m in ((vx, MAX_V * scale), (vy, MAX_V * scale), (wz, MAX_W * scale)))
    if math.hypot(vx, vy) > 1e-3:
        k = 0.0 if ahead < STOP_AT else (ahead - STOP_AT) / (SLOW_AT - STOP_AT) if ahead < SLOW_AT else 1.0
        k *= 0.5 if beside else 1.0
        vx, vy = vx * k, vy * k
    if around < TURN_NEAR:
        wz = max(-TURN_SLOW, min(TURN_SLOW, wz))
    return vx, vy, wz


def approach_cmd(boxes, stop_area=STOP_AREA, v=MAX_V, k_turn=1.5):
    """Salim's scripts/vla_foxglove.py: person boxes (x1, y1, x2, y2 as fractions of the image) -> (vx, vy, wz) and the
    area of the biggest. Turn to centre the biggest person, walk when roughly centred, stop once the box is big."""
    if not boxes:
        return ZERO, 0.0
    x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    area = (x2 - x1) * (y2 - y1)
    err = 0.5 - (x1 + x2) / 2              # > 0: person left of centre -> turn left (+wz)
    if area >= stop_area:
        return ZERO, area
    v = v if area < stop_area / 2 else v / 2
    return (v if abs(err) < 0.15 else 0.0, 0.0, k_turn * err), area


def go_to_cmd(pose, target, stop_dist, v=MAX_V, k_turn=1.5):
    """Map pose (x, y, yaw) -> (vx, 0, wz) toward target (x, y), turning first; None once within stop_dist."""
    dx, dy = target[0] - pose[0], target[1] - pose[1]
    if math.hypot(dx, dy) <= stop_dist:
        return None
    err = wrap(math.atan2(dy, dx) - pose[2])
    return (v if abs(err) < 0.35 else 0.0, 0.0, max(-MAX_W, min(MAX_W, k_turn * err)))


def seen_before(box, pose, reported, tol=math.radians(10)):
    """True if a camera box points at a person already reached: within tol, wider close to them (their remembered
    position may be PERSON_ERR off, so from nearby they show at another bearing). Direction only: the 2D LiDAR may not
    see a person lying on the floor, so their distance from it would be wrong."""
    if pose is None:
        return False
    b = (0.5 - (box[0] + box[2]) / 2) * HFOV        # bearing of the box centre, + = left
    for r in reported:
        d = math.dist(r, pose[:2])
        if d < 8.0 and abs(wrap(math.atan2(r[1] - pose[1], r[0] - pose[0]) - pose[2] - b)) < max(tol, math.atan2(PERSON_ERR, d)):
            return True
    return False


class Grid:
    """The map laptop's 2D grid (perception/lidar_map.py build(): 0 unmapped, 1 free, 2 near an obstacle, 3 too tight
    for the dog, 4 obstacle; row 0 = lowest y), with the same walking costs as its planner."""
    COST = {0: 4.0, 1: 1.0, 2: 3.0}   # unmapped allowed but avoided, close to obstacles costly, 3 and 4 not walkable

    def __init__(self, g):
        self.w, self.h, self.res, self.ox, self.oy = g["w"], g["h"], g["res"], g["ox"], g["oy"]
        self.data, self.code = g["data"], base64.b64decode(g["data"])
        n, self.tight = int(PLAN_CLEAR / self.res), set()   # cells within PLAN_CLEAR of an obstacle
        self.offs = [(dr, dc) for dr in range(-n, n + 1) for dc in range(-n, n + 1) if (dr * dr + dc * dc) * self.res ** 2 <= PLAN_CLEAR ** 2]
        for i, k in enumerate(self.code):
            if k == 4:
                self.tight |= self.around(i)
        # unmapped cells right next to mapped floor: where the map ends inside the room (frontier). Not the rest of the
        # unmapped space: on real maps that is mostly the margin behind walls and floor hidden under furniture
        self.rim = {i for i, k in enumerate(self.code) if k == 0 and any(
            0 <= j < len(self.code) and self.code[j] in (1, 2) for j in (i - 1, i + 1, i - self.w, i + self.w))}

    def around(self, i):
        r, c = divmod(i, self.w)
        return {(r + dr) * self.w + c + dc for dr, dc in self.offs if 0 <= r + dr < self.h and 0 <= c + dc < self.w}

    def cell(self, x, y):
        c, r = math.floor((x - self.ox) / self.res), math.floor((y - self.oy) / self.res)
        return r * self.w + c if 0 <= c < self.w and 0 <= r < self.h else None

    def xy(self, i):
        r, c = divmod(i, self.w)
        return self.ox + (c + 0.5) * self.res, self.oy + (r + 0.5) * self.res

    def key(self, x, y):
        """Grid-independent name of the floor patch at (x, y): the map grid grows and moves as the map grows."""
        return math.floor(x / self.res), math.floor(y / self.res)

    def floor(self, i):
        return self.code[i] in (1, 2)

    def clear(self, a, b):
        """True if the straight line a -> b keeps PLAN_CLEAR from obstacles (its first 0.2 m is not checked: the dog may
        already stand close to something)."""
        n = max(1, int(math.dist(a, b) / (self.res / 2)))
        for k in range(1, n + 1):
            x, y = a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n
            i = self.cell(x, y)
            if math.dist(a, (x, y)) > 0.2 and (i is None or i in self.tight or self.code[i] == 4):
                return False
        return True

    def obstacles_near(self, pose, r):
        """Obstacle cells of the map within r of the dog, as robot-frame points like the LiDAR scan's. Cells under the dog
        itself are left out: it stands there, so they are stale (someone who walked past while mapping)."""
        c0, r0, n = math.floor((pose[0] - self.ox) / self.res), math.floor((pose[1] - self.oy) / self.res), int(r / self.res)
        ca, sa, out = math.cos(pose[2]), math.sin(pose[2]), []
        for rr in range(max(0, r0 - n), min(self.h, r0 + n + 1)):
            for cc in range(max(0, c0 - n), min(self.w, c0 + n + 1)):
                if self.code[rr * self.w + cc] == 4:
                    x, y = self.xy(rr * self.w + cc)
                    dx, dy = x - pose[0], y - pose[1]
                    fx, fy = dx * ca + dy * sa, dy * ca - dx * sa
                    if abs(fx) >= BODY_X or abs(fy) >= BODY_Y:
                        out.append((fx, fy))
        return out

    def plan(self, src, is_goal, live=(frozenset(), frozenset())):
        """Cheapest walkable path from (x, y) to the nearest cell i with is_goal(i): [(x, y), ...], or None.
        live: (cells with a LiDAR point now: not walkable, cells near one: like tight cells). Tight and blocked (code 3)
        cells are walkable only in the tight spot src is in (joined to it, within ESCAPE), to get out of it."""
        hard, soft = live
        s = self.cell(*src)
        if s is None:
            return None
        near = lambda v: v in self.tight or v in soft or self.code[v] == 3
        out, todo = {s}, [s] if near(s) else []
        while todo:                      # flood the tight spot the dog stands in
            r, c = divmod(todo.pop(), self.w)
            for dr, dc, _ in NB:
                v = (r + dr) * self.w + c + dc
                if (0 <= r + dr < self.h and 0 <= c + dc < self.w and v not in out and near(v) and v not in hard
                        and self.code[v] != 4 and math.dist(self.xy(v), src) <= ESCAPE):
                    out.add(v)
                    todo.append(v)
        dist, prev, done, pq = {s: 0.0}, {}, set(), [(0.0, s)]
        while pq:
            d, u = heapq.heappop(pq)
            if u in done:
                continue
            done.add(u)
            if is_goal(u):
                path = [u]
                while path[-1] in prev:
                    path.append(prev[path[-1]])
                return [self.xy(i) for i in reversed(path)]
            r, c = divmod(u, self.w)
            for dr, dc, step in NB:
                if 0 <= r + dr < self.h and 0 <= c + dc < self.w:
                    v = u + dr * self.w + dc
                    if v in hard or self.code[v] == 4 or (near(v) and v not in out):
                        continue
                    k = TIGHT_COST if near(v) else self.COST[self.code[v]]
                    if d + step * k < dist.get(v, math.inf):
                        dist[v], prev[v] = d + step * k, u
                        heapq.heappush(pq, (d + step * k, v))
        return None


class Pilot:
    def __init__(self):
        self.speed = 1.0     # AI speed from the dashboard, times MAX_V / MAX_W (SPEED_RANGE)
        self.reported = []   # map (x, y) of people already reached: they are not approached again
        self.marks = ()      # the map laptop's people
        self.start = None    # the map's entrance this search belongs to
        self.seen = set()    # floor patches (Grid.key) the camera has looked at
        self.skip = set()    # floor patches it could not get to: not searched, but not tried again
        self.grid, self.coverage = None, 0.0
        self.reset(None, 0.0)

    def reset(self, target, now, area=None):
        """New task. target: None = search, else (kind, (x, y), stop_dist) with kind person / entrance / explore / home.
        area: ((x, y), r) = search only the floor within r of (x, y), then end ("Explore a spot", once there)."""
        self.target, self.t0, self.area = target, now, area
        self.close_since = self.fwd_since = self.stuck_since = self.ref = self.goal = self.path = self.vla_still = None
        self.vla_off = -1e9      # until then the pilot searches by itself, not SmolVLA
        self.fwd_area, self.turn_dir, self.last_seen, self.report_until = 0.0, 1.0, -1e9, -1e9
        self.plan_t, self.stuck, self.live = -1e9, 0.0, (frozenset(), frozenset())

    def step(self, now, persons, points, pose, vla=None, grid=None, start=None, marks=()):
        """-> (vx, vy, wz), decision, stuck_s, done.
        persons: [(box as fractions, posture)], points: LiDAR [[x, y]] robot frame, pose: map (x, y, yaw) or None,
        vla: SmolVLA's (vx, vy, wz) or None, grid: the map laptop's view["grid"], start: its view["start"] (entrance),
        marks: its people [{"x", "y", ...}]. done: the task ended (the Controller then pauses the AI)."""
        self.marks = marks
        # "New map from here" on the dashboard: a new search. No start = the map laptop missed a poll: not a new map
        # (that wiped what was searched and who was reported, so the dog started over and re-approached everyone)
        if start is not None and start != self.start:
            self.seen, self.skip, self.reported, self.start, self.grid = set(), set(), [], start, None
        if grid is not None and (self.grid is None or grid["data"] != self.grid.data or grid["ox"] != self.grid.ox):
            self.grid = Grid(grid)
        g = self.grid if grid is not None else None
        if g and pose is not None:
            self._look(pose, g)
            points = list(points) + g.obstacles_near(pose, MAP_NEAR)   # the 3D map remembers what the scan misses
            self.live = self._live(g, pose, points)
        done = False
        if self.target:
            cmd, decision, done = self._drive(now, pose, g)
        else:
            cmd, decision = self._search(now, persons, points, pose, vla, g, start)
            done = decision == "EXPLORED"            # the floor around a tapped spot is searched: pause
        cmd = tuple(x * self.speed for x in cmd)
        out = guard(*cmd, *clearance(points, cmd[0], cmd[1]), scale=self.speed)
        self.stuck = self._stuck(now, cmd, out, pose)
        return out, decision, self.stuck, done

    def _drive(self, now, pose, g):
        """Order or the way home: along a planned path when there is a map, else in a straight line."""
        kind, xy, stop = self.target
        if pose is None:
            return ZERO, "NO_MAP_POSITION", False      # the map laptop has no robot pose: wait, do not drive blind
        d = math.dist(pose[:2], xy)
        # there, or held within 1 m of it (the person's own body, their chair: replays of the 10 Dec maps stood at 1.06 m forever)
        if d <= stop or (d <= stop + 1.0 and self.stuck >= 3.0):
            if kind == "person":
                self.reported.append(xy)
            if kind == "explore" and g:              # there: look at the floor around the spot again, then pause
                around = set()
                self._mark_around(xy, g, AREA_R, around)
                self.seen -= around
                self.reset(None, now, (xy, AREA_R))
                return ZERO, "EXPLORE_HERE", False
            return ZERO, DONE[kind], True
        if self.stuck >= 2 * GIVE_UP_S:                # no way through: pause and say so, do not stand there for good
            return ZERO, "NO_ROUTE", True
        if g and (self.path is None or now - self.plan_t > REPLAN_S or self._blocked(now)):
            self.path = g.plan(pose[:2], lambda i: math.dist(g.xy(i), xy) <= max(stop, g.res), self.live)
            self.plan_t = now
        # along the planned path; its last bit (and without a map: all of it) in a straight line
        cmd = (self._follow(pose, self.path) if self.path else None) or go_to_cmd(pose, xy, stop)
        return cmd or ZERO, GOING[kind], False

    def _search(self, now, persons, points, pose, vla, g, start):
        if now < self.report_until:
            return ZERO, "STOP_AND_REPORT"                   # standing next to a person for a moment
        if self.grid is not None and (g is None or pose is None):   # map lost for a moment: wait for it. Without a pose
            return ZERO, "NO_MAP_POSITION"                   # it cannot tell reported people from new ones, nor search
        lying = [box for box, posture in persons if posture == "lying" and not seen_before(box, pose, self.reported)]
        cmd, area = approach_cmd(lying)
        big = max(lying, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)
        if area:
            self.last_seen = now
            if abs(cmd[2]) > 0.05:
                self.turn_dir = math.copysign(1.0, cmd[2])   # search the way the person was last seen
            if area >= STOP_AREA:
                self.close_since = self.close_since or now
                if now - self.close_since >= 0.6:            # close for 0.6 s, not one flicker
                    return self._arrived(now, pose, big)
            else:
                self.close_since = None
            # walking but the box does not grow: the dog's own obstacle avoidance (or our guard) holds it there
            if cmd[0] > 0 and self.fwd_since is None:
                self.fwd_since, self.fwd_area = now, area
            elif cmd[0] > 0 and now - self.fwd_since > 4.0:
                if area < self.fwd_area * 1.1:
                    return self._arrived(now, pose, big)
                self.fwd_since, self.fwd_area = now, area
            elif cmd[0] <= 0:
                self.fwd_since = None
            return cmd, "APPROACH_PERSON"
        self.close_since = self.fwd_since = None
        if now - self.last_seen <= 1.0:
            return ZERO, "APPROACH_PERSON"                   # just lost them: wait a moment
        if g and pose is not None:
            return self._explore(now, pose, g, start)
        if vla is not None and now >= self.vla_off:
            self.vla_still = None if any(abs(v) > 0.02 for v in vla) else self.vla_still or now
            if self.vla_still is None or now - self.vla_still < REPORT_S:
                return tuple(vla), "SEARCH"
            # SmolVLA stopped in front of someone (its training task ends there): one turn and walk of our own, then it again
            self.vla_off, self.vla_still, self.t0 = now + 2 * math.pi / SEARCH_W + WANDER_S, None, now
        turn = 2 * math.pi / SEARCH_W                        # no map: turn a full circle, walk a bit, repeat
        walk = (now - max(self.t0, self.last_seen)) % (turn + WANDER_S) >= turn
        if walk and obstacle_ahead(points, MAX_V, 0.0) >= SLOW_AT:
            return (MAX_V, 0.0, 0.0), "SEARCH"
        return (0.0, 0.0, self.turn_dir * SEARCH_W), "SEARCH"

    def _explore(self, now, pose, g, start):
        """Drive toward the nearest floor or unmapped space the camera has not seen; none left -> home to the entrance."""
        if self.goal is not None and (g.key(*self.goal) in self.seen or self.stuck >= GIVE_UP_S):
            if self.stuck >= GIVE_UP_S:                      # cannot get there: skip that patch (it stays unsearched)
                self._mark_around(self.goal, g, 0.5, self.skip)
                self.stuck_since, self.stuck = None, 0.0     # the next goal gets its own GIVE_UP_S
            self.goal = self.path = None
        if self.goal is None or now - self.plan_t > REPLAN_S or self._blocked(now):
            goal = self.goal
            # goals: unsearched floor the dog can stand on; the floor right next to furniture is seen from there
            # the edge of the map counts too (Grid.rim): the LiDAR maps more on the way, so the search does not end at
            # what the entrance could see (frontier exploration)
            a = self.area
            new = lambda i: ((g.floor(i) or i in g.rim) and i not in g.tight and g.key(*g.xy(i)) not in self.seen
                             and g.key(*g.xy(i)) not in self.skip and math.dist(g.xy(i), pose[:2]) >= MIN_GOAL
                             and (a is None or math.dist(g.xy(i), a[0]) <= a[1]))
            same = lambda i: math.dist(g.xy(i), goal) < g.res
            self.path, self.plan_t = g.plan(pose[:2], new if goal is None else same, self.live), now
            if self.path is None and goal is not None:       # old goal no longer reachable: pick another
                self.path = g.plan(pose[:2], new, self.live)
            self.goal = self.path[-1] if self.path else None
            self.coverage = self._coverage(g, pose[:2])
        if self.goal is None and self.area:                  # the floor around the tapped spot is searched
            return ZERO, "EXPLORED"
        if self.goal is None:                                # nothing left the dog can reach: everyone is found
            home = tuple(start) if start else pose[:2]
            self.reset(("home", home, 0.5), now)
            return ZERO, "RETURN_TO_ENTRANCE"
        return self._follow(pose, self.path) or ZERO, "EXPLORE_HERE" if self.area else "SEARCH"

    def _live(self, g, pose, points):
        """Cells of what the LiDAR sees now within 2.5 m (a lying person, someone walking by, a moved chair), which the
        map may not have yet: routes go around them."""
        ca, sa, hard = math.cos(pose[2]), math.sin(pose[2]), set()
        for x, y in points:
            if x * x + y * y < 6.25:
                i = g.cell(pose[0] + x * ca - y * sa, pose[1] + x * sa + y * ca)
                if i is not None:
                    hard.add(i)
        hard.discard(g.cell(*pose[:2]))
        soft = set()
        for i in hard:
            soft |= g.around(i)
        return frozenset(hard), frozenset(soft)

    def _blocked(self, now):
        """Held by the obstacle rule for 1.5 s: plan again now, around what the LiDAR sees, not in REPLAN_S."""
        return self.stuck >= 1.5 and now - self.plan_t > 1.0

    def searched_view(self):
        """For the dashboard: the floor the camera has seen, as a grid laid out like the map's (1 = searched), the
        route the AI is on and its goal. None before the first map."""
        g, path, target = self.grid, self.path, self.target
        if g is None:
            return None
        mask = bytes(1 if g.floor(i) and g.key(*g.xy(i)) in self.seen else 0 for i in range(g.w * g.h))
        return {"w": g.w, "h": g.h, "res": g.res, "ox": g.ox, "oy": g.oy, "data": base64.b64encode(mask).decode(),
                "path": [[round(x, 2), round(y, 2)] for x, y in (path or [])[::2]],
                "goal": list(target[1]) if target else list(self.goal) if self.goal else None, "searched": self.coverage}

    def _follow(self, pose, path):
        """Aim at the farthest point of the path, up to LOOKAHEAD away, that the dog has a clear straight line to:
        around corners instead of across them."""
        i = min(range(len(path)), key=lambda k: math.dist(path[k], pose[:2]))   # closest point of the path
        ahead = [p for p in path[i:] if math.dist(p, pose[:2]) > 0.15] or path[-1:]
        aim = ahead[0]
        for p in ahead[1:]:
            if math.dist(p, pose[:2]) > LOOKAHEAD or (self.grid and not self.grid.clear(pose[:2], p)):
                break
            aim = p
        return go_to_cmd(pose, aim, 0.05)

    def _look(self, pose, g):
        """Mark the floor the camera sees now: rays across its view, stopped by obstacles."""
        self._mark_around(pose[:2], g, NEAR_SEEN)
        for k in range(-20, 21):
            a = pose[2] + VIEW_HALF * k / 20
            ca, sa = math.cos(a), math.sin(a)
            for n in range(1, int(VIEW_R / g.res) + 1):
                x, y = pose[0] + n * g.res * ca, pose[1] + n * g.res * sa
                i = g.cell(x, y)
                if i is None or g.code[i] == 4:
                    break
                self.seen.add(g.key(x, y))

    def _mark_around(self, xy, g, r, into=None):
        into, n = self.seen if into is None else into, int(r / g.res)
        for dx in range(-n, n + 1):
            for dy in range(-n, n + 1):
                if dx * dx + dy * dy <= n * n:
                    into.add(g.key(xy[0] + dx * g.res, xy[1] + dy * g.res))

    def _coverage(self, g, at):
        """Share of the floor the dog can reach from `at` that the camera has seen."""
        floor = []
        g.plan(at, lambda i: g.floor(i) and floor.append(i) and False)   # walks all of it, never stops early
        return round(sum(g.key(*g.xy(i)) in self.seen for i in floor) / max(len(floor), 1), 3)

    def _arrived(self, now, pose, box):
        """Report the person in box: remember where they are (the map laptop's mark in that direction, else ~1 m along
        it), stand still for REPORT_S, then search on."""
        if pose is not None:
            b = pose[2] + (0.5 - (box[0] + box[2]) / 2) * HFOV
            near = [(abs(wrap(math.atan2(m["y"] - pose[1], m["x"] - pose[0]) - b)), (m["x"], m["y"])) for m in self.marks
                    if math.dist((m["x"], m["y"]), pose[:2]) < 5.0]
            near = [xy for a, xy in near if a < math.radians(15)]
            self.reported.append(min(near, key=lambda xy: math.dist(xy, pose[:2])) if near
                                 else (pose[0] + math.cos(b), pose[1] + math.sin(b)))
        self.report_until, self.goal, self.path = now + REPORT_S, None, None
        return ZERO, "STOP_AND_REPORT"

    def _stuck(self, now, cmd, out, pose):
        """Seconds the pilot has wanted to walk without getting anywhere (pose moved < 0.15 m, or the guard held it)."""
        if cmd[0] <= 0.05:
            self.stuck_since = None
            return 0.0
        moved = pose is not None and self.ref is not None and math.dist(pose[:2], self.ref) > 0.15
        if self.stuck_since is None or moved or (pose is None and out[0] > 0):
            self.stuck_since, self.ref = now, (pose[:2] if pose is not None else None)
        return round(now - self.stuck_since, 1)


def make_grid(w, h, obstacles, res=0.1):
    """Test grid like lidar_map.py's: obstacle cells (col, row) -> codes 4, 3 (<= 0.16 m), 2 (<= 0.35 m), 1."""
    obs, code = set(obstacles), bytearray(w * h)
    for r in range(h):
        for c in range(w):
            d = min((math.hypot(c - oc, r - orow) * res for oc in range(c - 4, c + 5) for orow in range(r - 4, r + 5)
                     if (oc, orow) in obs), default=9.0)
            code[r * w + c] = 4 if d == 0 else 3 if d <= 0.16 else 2 if d <= 0.35 else 1
    return {"w": w, "h": h, "res": res, "ox": 0.0, "oy": 0.0, "data": base64.b64encode(bytes(code)).decode()}


def simulate(grid, start, people=(), seconds=900.0, dt=0.1, lidar=None, explore=None):
    """The pilot searching a map grid with a perfect robot: LiDAR = the grid's obstacles, a camera box for every
    person in view (line of sight). lidar: range (m) of a LiDAR that maps the room as the dog walks (the pilot starts
    with only what it sees from the start); None = the whole map from the start. explore: (x, y) of an "Explore a spot"
    order instead of the room search.
    -> dict: how it ended, time, coverage of the whole map, people reported, times inside an obstacle, where it ended."""
    g, p = Grid(grid), Pilot()
    if explore:
        p.reset(("explore", explore, EXPLORE_NEAR), 0.0)
    obst = [g.xy(i) for i in range(g.w * g.h) if g.code[i] == 4]
    pose, t, hits, decisions, marks = [start[0], start[1], 0.0], 0.0, 0, [], []
    known, view = bytearray(g.w * g.h), grid
    while t < seconds:
        if lidar and round(t / dt) % 10 == 0:   # once a second: map what the LiDAR sees from here, 1 degree rays
            for k in range(360):
                ca, sa = math.cos(math.radians(k)), math.sin(math.radians(k))
                for n in range(int(lidar / g.res) + 1):
                    i = g.cell(pose[0] + n * g.res * ca, pose[1] + n * g.res * sa)
                    if i is None:
                        break
                    known[i] = g.code[i]
                    if g.code[i] == 4:
                        break
            view = dict(grid, data=base64.b64encode(bytes(known)).decode())
        c, s = math.cos(pose[2]), math.sin(pose[2])
        body = [(px + 0.3 * math.cos(k), py + 0.3 * math.sin(k)) for px, py in people for k in range(0, 7)]
        pts = [((x - pose[0]) * c + (y - pose[1]) * s, (y - pose[1]) * c - (x - pose[0]) * s)
               for x, y in obst + body if abs(x - pose[0]) < 5 and abs(y - pose[1]) < 5]
        persons = []
        for px, py in people:
            d, b = math.dist((px, py), pose[:2]), wrap(math.atan2(py - pose[1], px - pose[0]) - pose[2])
            clear = all(g.code[g.cell(pose[0] + (px - pose[0]) * k / 20, pose[1] + (py - pose[1]) * k / 20)] != 4
                        for k in range(1, 20))
            if d < 4.0 and abs(b) < HFOV / 2 and clear:
                cx, bw, bh = 0.5 - b / HFOV, min(1.0, 0.7 / d), min(1.0, 0.6 / d)
                persons.append(((cx - bw / 2, 0.5, cx + bw / 2, 0.5 + bh), "lying"))
                if {"x": px, "y": py} not in marks:
                    marks.append({"x": px, "y": py})
        (vx, vy, wz), decision, _, done = p.step(t, persons, pts, tuple(pose), grid=view, start=start, marks=marks)
        if not decisions or decisions[-1] != decision:
            decisions.append(decision)
        pose = [pose[0] + (vx * c - vy * s) * dt, pose[1] + (vx * s + vy * c) * dt, wrap(pose[2] + wz * dt)]
        i = g.cell(*pose[:2])
        hits += i is not None and g.code[i] == 4
        t += dt
        if done:
            break
    p.coverage = p._coverage(g, start)
    sv = p.searched_view()
    assert sum(base64.b64decode(sv["data"])) > 0 and sv["w"] == g.w
    return {"end": decision, "t": round(t, 1), "coverage": p.coverage, "reported": len(p.reported), "gave_up": len(p.skip),
            "in_obstacle": hits, "home_dist": round(math.dist(pose[:2], start), 2), "at": [round(v, 2) for v in pose[:2]],
            "decisions": decisions}


def selftest():
    assert obstacle_ahead([[0.6, 0.0]], 0.3, 0) == 0.6 and obstacle_ahead([[0.6, 0.0]], -0.3, 0) == math.inf
    assert obstacle_ahead([[0.4, 0.3], [0.4, -0.25]], 0.3, 0) == math.inf, "beside the path (door frame): not in the way"
    assert guard(1, 0, 2, 0.45) == (0.0, 0.0, MAX_W), "walking stops before an obstacle, turning stays"
    assert guard(1, 0, 2, 2.0, scale=2.0) == (2 * MAX_V, 0.0, 2 * MAX_W) and guard(1, 0, 2, 0.45, scale=2.0)[0] == 0.0, "faster, same stop"
    assert abs(guard(0.3, 0, 0, (STOP_AT + SLOW_AT) / 2)[0] - 0.15) < 1e-9, "slows down between SLOW_AT and STOP_AT"
    assert guard(0.3, 0, 0, 0.9)[0] == 0.3, "full speed 0.9 m from an obstacle"
    ahead, beside, around = clearance([[0.4, 0.3], [2.0, 0.0]], 0.3, 0)
    assert (ahead, beside) == (2.0, True) and abs(around - 0.5) < 1e-9
    assert guard(0.3, 0, 0.5, ahead, beside, around) == (0.15, 0.0, 0.5), "chair beside the path: half speed"
    assert guard(0.0, 0, 0.5, math.inf, False, 0.4)[2] == TURN_SLOW, "something next to the body: slow turn"
    gm = Grid(make_grid(30, 30, [(20, 15), (15, 15)]))
    near = gm.obstacles_near((1.55, 1.55, 0.0), 1.5)
    assert len(near) == 1 and abs(near[0][0] - 0.5) < 1e-6 and abs(near[0][1]) < 1e-6, "map obstacle 0.5 m ahead; the one under the dog left out"
    assert approach_cmd([(0.0, 0.4, 0.2, 0.6)])[0][2] > 0, "person on the left -> turn left"
    assert approach_cmd([(0.45, 0.4, 0.55, 0.6)])[0][0] == MAX_V, "centred and far -> walk"
    assert go_to_cmd((0, 0, 0), (2, 0), 0.5) == (MAX_V, 0.0, 0.0) and go_to_cmd((0, 0, 0), (0.3, 0), 0.5) is None
    assert go_to_cmd((0, 0, 0), (0, 2), 0.5)[:2] == (0.0, 0.0), "target to the left: turn on the spot first"
    p = Pilot()
    # order without a map: straight line, reports done once there
    p.reset(("person", (2.0, 0.0), 1.0), 0.0)
    assert p.step(0.0, [], [], (0, 0, 0))[1:] == ("APPROACH_PERSON", 0.0, False)
    assert p.step(0.1, [], [], (1.1, 0, 0))[3] and p.reported == [(2.0, 0.0)]
    assert p.step(0.2, [], [], None)[1] == "NO_MAP_POSITION", "no pose: wait"
    p.reset(("explore", (5.0, 0.0), 0.3), 0.0)
    for t in range(0, 70):
        stuck = p.step(t / 10, [], [], (0, 0, 0))[2]
    assert 6.0 < stuck < 7.0, stuck
    p.step(12.1, [], [], (0, 0, 0))
    out = p.step(12.2, [], [], (0, 0, 0))
    assert out[0] == ZERO and out[1] == "NO_ROUTE" and out[3], "held far from the spot: give the order back"
    p.reset(("person", (2.0, 0.0), 1.0), 0.0)
    for t in range(0, 32):
        out = p.step(t / 10, [], [[0.45, 0.0]], (0.4, 0, 0))   # a chair 0.45 m ahead holds it 1.6 m from the person
    assert out[1] == "STOP_AND_REPORT" and out[3] and p.reported[-1] == (2.0, 0.0), out
    # a lying person ahead -> walk up; close for 0.6 s -> stand and report, then search on; not approached again
    p = Pilot()
    far, near, pts = [((0.45, 0.5, 0.55, 0.6), "lying")], [((0.1, 0.1, 0.9, 0.9), "lying")], [[1.5, 0.0]]
    assert p.step(0.0, far, pts, (0, 0, 0))[:2] == ((MAX_V, 0.0, 0.0), "APPROACH_PERSON")
    assert p.step(0.0, [((0.45, 0.5, 0.55, 0.6), "sitting")], pts, (0, 0, 0))[1] == "APPROACH_PERSON", "lost: wait"
    assert p.step(1.0, near, pts, (0, 0, 0))[1] == "APPROACH_PERSON"
    out = p.step(1.7, near, pts, (0, 0, 0))
    assert out[1] == "STOP_AND_REPORT" and not out[3], "report without pausing the AI"
    assert p.step(3.0, near, pts, (0, 0, 0))[1] == "STOP_AND_REPORT"
    assert p.step(5.0, near, pts, (0, 0, 0))[1] == "SEARCH", "reported -> search on"
    assert p.step(5.0, [((0.0, 0.4, 0.2, 0.6), "lying")], pts, (0, 0, 0))[1] == "APPROACH_PERSON", "another one, left"
    assert p.step(7.0, [], pts, (0, 0, 0), vla=(0.2, 0.0, 0.1))[0] == (0.2, 0.0, 0.1), "SmolVLA drives the search"
    for t in range(80, 115):   # SmolVLA stands 1 m from someone (its training task ends there): the pilot moves on
        out = p.step(t / 10, [], pts, (0, 0, 0), vla=ZERO)
    assert out[0] != ZERO and out[1] == "SEARCH", out
    # a missed /state poll (no pose, map or start for a step) is no new map: what was searched and who was reported stay
    p = Pilot()
    p.step(0.0, [], [], (1.5, 1.5, 0.0), grid=make_grid(30, 30, []), start=(1.5, 1.5))
    seen, p.reported = len(p.seen), [(2.5, 1.5)]
    out = p.step(0.1, [((0.4, 0.5, 0.6, 0.6), "lying")], [], None, vla=(0.2, 0.0, 0.0))
    assert out[:2] == (ZERO, "NO_MAP_POSITION") and len(p.seen) == seen and p.reported, "wait, keep the search's memory"
    # full search: 6 x 4 m room, a 2 x 0.8 m block of desks, a partition, two people lying -> both reported, all the
    # floor seen, then back to the entrance; never inside an obstacle
    w, h = 60, 40
    obstacles = [(c, r) for c in range(w) for r in range(h) if c in (0, w - 1) or r in (0, h - 1)]
    obstacles += [(c, r) for c in range(20, 40) for r in range(16, 24)]      # desks
    obstacles += [(45, r) for r in range(1, 26)]                             # partition: the far corner is behind it
    res = simulate(make_grid(w, h, obstacles), (0.6, 0.6), people=[(5.3, 3.3), (3.0, 3.4)])
    assert res["end"] == "SEARCH_COMPLETE" and res["home_dist"] <= 1.0, res
    assert res["coverage"] >= 0.95 and res["reported"] == 2 and res["in_obstacle"] == 0, res
    # "Explore a spot" above the desks: walk there, search the floor around it (the person lying there is reported, the one
    # behind the partition is not: outside AREA_R), then pause
    spot = simulate(make_grid(w, h, obstacles), (0.6, 0.6), people=[(3.0, 3.4), (5.3, 0.8)], explore=(1.5, 3.0))
    assert spot["end"] == "EXPLORED" and spot["reported"] == 1 and spot["in_obstacle"] == 0, spot
    assert math.dist(spot["at"], (1.5, 3.0)) <= AREA_R and spot["coverage"] < 0.9, spot
    # nothing mapped beforehand: two rooms joined by a door, desks hide the rest from the entrance, a 4 m LiDAR maps the
    # rooms as the dog walks. Searching only mapped floor ended after 3 s with 28 % seen; unmapped space as goals: all
    w, h = 80, 40
    obstacles = [(c, r) for c in range(w) for r in range(h) if c in (0, w - 1) or r in (0, h - 1)]
    obstacles += [(40, r) for r in range(h) if not 29 <= r <= 36]                   # wall, 0.8 m door at y 2.9..3.7
    obstacles += [(c, r) for c in range(12, 28) for r in range(14, 22)]            # desks
    obstacles += [(c, 22) for c in range(50, 79)]                                  # partition in the far room
    two = simulate(make_grid(w, h, obstacles), (1.0, 0.6), people=[(7.0, 1.0), (2.0, 3.0)], lidar=4.0)
    assert two["end"] == "SEARCH_COMPLETE" and two["coverage"] >= 0.95 and two["reported"] == 2, two
    assert two["in_obstacle"] == 0 and two["home_dist"] <= 1.0, two
    print("pilot selftest ok", {k: v for k, v in res.items() if k != "decisions"},
          "unmapped rooms:", {k: v for k, v in two.items() if k != "decisions"},
          "explore a spot:", {k: v for k, v in spot.items() if k != "decisions"})


if __name__ == "__main__":
    selftest()
