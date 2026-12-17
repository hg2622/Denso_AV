"""Running versions of the papers' evaluation metrics, updated every simulator step so a panel can show how a score forms.

NuPlanLive: the nuPlan closed-loop score as DTPP's test uses it (nuPlan devkit metric definitions and the weights of
closed_loop_*_weighted_average.yaml):
  multipliers (any 0 zeroes the score): no at-fault collision (1 / 0.5 if the car hit was stopped / 0), drivable-area compliance
  (all four ego corners inside the drivable area, 0.3 m tolerance), driving-direction compliance (distance driven against the
  lane direction in any 1 s window: <2 m -> 1, <6 m -> 0.5, else 0), making progress (progress ratio >= 0.2);
  weighted terms: progress along the expert route (5), time-to-collision within bound (5; TTC >= 0.95 s over a 3 s
  constant-velocity projection), speed-limit compliance (4; 1 - mean overspeed / 2.23 m/s), comfort (2; |lon acc| in
  [-4.05, 2.40], |lat acc| <= 4.89, |lon jerk| <= 4.13, |jerk| <= 8.37, |yaw rate| <= 0.95, |yaw acc| <= 1.93 m, s units).
  Live values are running estimates (the official engine runs on the full history afterwards; nuplan_drive.py prints both).
MindLive: the MIND paper's closed-loop metrics in their Argoverse 2 simulator: avgSpd (m/s, higher), maxAbsAcc (m/s^2, lower),
  rmsAcc (m/s^2, lower), plus a contact count (not in the paper, shown for reference).
"""
import math
import numpy as np
from shapely.geometry import Polygon as ShPoly

W = dict(progress=5.0, ttc=5.0, speed=4.0, comfort=2.0)


def box_poly(x, y, h, length, width):
    c, s = math.cos(h), math.sin(h); hl, hw = length / 2, width / 2
    return (np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]]) @ np.array([[c, s], [-s, c]]) + [x, y])


class NuPlanLive:
    def __init__(self, expert_xy, dt=0.1):
        self.dt = dt; self.ex = np.asarray(expert_xy, float); seg = np.linalg.norm(np.diff(self.ex, axis=0), axis=1); self.ex_s = np.concatenate([[0.0], np.cumsum(seg)])
        self.reset()

    def reset(self):
        self.t = 0.0; self.prev = None; self.prev_a = None; self.prev_yr = None; self.collision = 1.0; self.collided = set(); self.off_road_t = 0.0; self.drivable = 1.0
        self.wrong_way = []; self.direction = 1.0; self.min_ttc = 9.9; self.ttc_ok = 1.0; self.overspeed = []; self.comfort_ok = True; self.comfort_viol = ''
        self.progress = 0.0; self.s_max = 0.0; self.n = 0

    def _proj(self, x, y):
        p = np.array([x, y]); a = self.ex[:-1]; b = self.ex[1:]; ab = b - a; t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
        q = a + t[:, None] * ab; i = int(np.argmin(np.linalg.norm(q - p, axis=1))); return self.ex_s[i] + t[i] * np.linalg.norm(ab[i])

    def step(self, ego, others, in_drivable, speed_limit, lane_heading):
        """ego: dict(x, y, yaw, v, length, width); others: list of dict(x, y, yaw, v, length, width, token); in_drivable(x, y) -> bool;
        speed_limit: m/s or None; lane_heading: heading of the nearest lane (rad) or None."""
        dt = self.dt; self.n += 1; self.t += dt
        x, y, yaw, v = ego['x'], ego['y'], ego['yaw'], ego['v']
        # --- dynamics from finite differences (nuPlan smooths these; we use raw)
        if self.prev is not None:
            px, py, pyaw, pv = self.prev; a_lon = (v - pv) / dt; yr = (math.atan2(math.sin(yaw - pyaw), math.cos(yaw - pyaw))) / dt; a_lat = v * yr
            jerk = (a_lon - self.prev_a) / dt if self.prev_a is not None else 0.0; yacc = (yr - self.prev_yr) / dt if self.prev_yr is not None else 0.0
            viol = []
            if not (-4.05 <= a_lon <= 2.40): viol.append(f'lon acc {a_lon:.1f}')
            if abs(a_lat) > 4.89: viol.append(f'lat acc {a_lat:.1f}')
            if abs(jerk) > 8.37: viol.append(f'jerk {jerk:.1f}')
            if abs(yr) > 0.95: viol.append(f'yaw rate {yr:.2f}')
            if abs(yacc) > 1.93: viol.append(f'yaw acc {yacc:.1f}')
            if viol and self.comfort_ok: self.comfort_ok = False; self.comfort_viol = viol[0]
            self.prev_a, self.prev_yr = a_lon, yr
            # driving direction: displacement against the lane heading, 1 s window
            if lane_heading is not None:
                step_back = -((x - px) * math.cos(lane_heading) + (y - py) * math.sin(lane_heading)); self.wrong_way.append(max(0.0, step_back))
                win = sum(self.wrong_way[-int(1.0 / dt):]); self.direction = min(self.direction, 1.0 if win < 2.0 else (0.5 if win < 6.0 else 0.0))
        self.prev = (x, y, yaw, v)
        # --- collisions (at fault: the other car is ahead of the ego's centre line, i.e. ego ran into it; rear hits are not at fault)
        ep = ShPoly(box_poly(x, y, yaw, ego['length'], ego['width']))
        for o in others:
            if o['token'] in self.collided or abs(o['x'] - x) > 12 or abs(o['y'] - y) > 12: continue
            if ep.intersects(ShPoly(box_poly(o['x'], o['y'], o['yaw'], o['length'], o['width']))):
                self.collided.add(o['token']); rel = (o['x'] - x) * math.cos(yaw) + (o['y'] - y) * math.sin(yaw)
                if rel > 0 or v > 0.5: self.collision = min(self.collision, 0.5 if o['v'] < 0.1 else 0.0)
        # --- drivable area
        corners = box_poly(x, y, yaw, ego['length'] - 0.6, ego['width'] - 0.6)     # 0.3 m tolerance on each side
        if not all(in_drivable(float(cx), float(cy)) for cx, cy in corners): self.off_road_t += dt; self.drivable = 0.0
        # --- TTC: constant-velocity projection 3 s
        if v > 0.5:
            ttc = 9.9; others = [o for o in others if abs(o['x'] - x) < 45 and abs(o['y'] - y) < 45]
            for k in range(1, 31):
                tt = k * 0.1; ex_, ey_ = x + v * math.cos(yaw) * tt, y + v * math.sin(yaw) * tt; epk = None
                for o in others:
                    ox, oy = o['x'] + o['v'] * math.cos(o['yaw']) * tt, o['y'] + o['v'] * math.sin(o['yaw']) * tt
                    if abs(ox - ex_) > 10 or abs(oy - ey_) > 10: continue
                    if epk is None: epk = ShPoly(box_poly(ex_, ey_, yaw, ego['length'], ego['width']))
                    if epk.intersects(ShPoly(box_poly(ox, oy, o['yaw'], o['length'], o['width']))): ttc = tt; break
                if ttc < 9.9: break
            self.min_ttc = min(self.min_ttc, ttc)
            if ttc < 0.95: self.ttc_ok = 0.0
        # --- speed limit
        lim = speed_limit if speed_limit else 13.4; self.overspeed.append(max(0.0, v - lim))
        # --- progress along the expert route
        self.s_max = max(self.s_max, self._proj(x, y)); self.progress = min(1.0, self.s_max / max(1e-3, self.ex_s[-1]))

    def scores(self):
        speed = max(0.0, 1.0 - (np.mean(self.overspeed) if self.overspeed else 0.0) / 2.23)
        comfort = 1.0 if self.comfort_ok else 0.0; making = 1.0 if self.progress >= 0.2 or self.t < 2.0 else 0.0
        weighted = (W['progress'] * self.progress + W['ttc'] * self.ttc_ok + W['speed'] * speed + W['comfort'] * comfort) / sum(W.values())
        total = self.collision * self.drivable * self.direction * making * weighted
        return dict(score=total, collision=self.collision, drivable=self.drivable, direction=self.direction, making_progress=making,
                    progress=self.progress, ttc=self.ttc_ok, min_ttc=self.min_ttc, speed=speed, comfort=comfort, comfort_viol=self.comfort_viol, off_road_t=self.off_road_t)

    def rows(self):
        s = self.scores()
        return [('nuPlan closed-loop score', f'{s["score"]:.2f}', s['score']),
                ('x no at-fault collision', f'{s["collision"]:.1f}' + (f'  ({len(self.collided)} contact)' if self.collided else ''), s['collision']),
                ('x drivable area', f'{s["drivable"]:.0f}' + (f'  off-road {s["off_road_t"]:.1f}s' if s['off_road_t'] else ''), s['drivable']),
                ('x driving direction', f'{s["direction"]:.1f}', s['direction']),
                ('x making progress (>=20%)', f'{s["making_progress"]:.0f}', s['making_progress']),
                ('progress along expert  w5', f'{s["progress"]:.2f}', s['progress']),
                ('TTC >= 0.95 s          w5', f'{s["ttc"]:.0f}  (min {s["min_ttc"]:.1f}s)', s['ttc']),
                ('speed limit            w4', f'{s["speed"]:.2f}', s['speed']),
                ('comfort                w2', f'{s["comfort"]:.0f}' + (f'  {s["comfort_viol"]}' if s['comfort_viol'] else ''), s['comfort'])]


class MindLive:
    def __init__(self, dt=0.02): self.dt = dt; self.v = []; self.a = []; self.prev_v = None; self.contacts = 0; self.in_contact = False

    def step(self, v, contact, acc=None):
        """acc: the commanded acceleration of their kinematic model (ctrl[0], clipped to +-6 m/s^2) when available; otherwise finite difference."""
        self.v.append(v)
        if acc is not None: self.a.append(float(np.clip(acc, -6.0, 6.0)))
        elif self.prev_v is not None: self.a.append((v - self.prev_v) / self.dt)
        self.prev_v = v
        if contact and not self.in_contact: self.contacts += 1
        self.in_contact = contact

    def rows(self):
        avg = float(np.mean(self.v)) if self.v else 0.0; a = np.array(self.a) if self.a else np.zeros(1)
        mx = float(np.max(np.abs(a))); rms = float(np.sqrt(np.mean(a ** 2)))
        return [('MIND paper metrics (AV2 sim)', '', None), ('avgSpd  m/s   (higher better)', f'{avg:.2f}', min(1.0, avg / 10.0)),
                ('maxAbsAcc m/s2 (lower better)', f'{mx:.2f}', max(0.0, 1.0 - mx / 6.0)), ('rmsAcc  m/s2  (lower better)', f'{rms:.2f}', max(0.0, 1.0 - rms / 3.0)),
                ('contacts (not in paper)', f'{self.contacts}', 1.0 if self.contacts == 0 else 0.0)]
