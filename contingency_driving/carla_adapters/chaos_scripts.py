"""Scripted "traffic chaos" around an ego, simulator-agnostic. Shared by the nuPlan (DTPP) and MIND (Argoverse 2) runs.

Every scripted car lives in a lane frame built on a reference centreline (the human ego's logged path, extended): progress s
along it and lateral offset d (left positive). Each step the script updates (s, d, v) from its own rule and the ego's
current progress/speed, then converts to a world pose. Scripts (all distances in metres, speeds in m/s):
  lead_brake   : in the ego lane 30 m ahead at the ego's speed; at t=8 s brakes at 4 m/s^2 to a stop, waits 4 s, pulls away
                 (a jam forms ahead: the cut-in car stops behind it, the ego must stop behind the cut-in car).
  cut_in       : in the left lane 14 m ahead, 2 m/s faster; at t=2 s moves into the ego lane over 1.5 s and settles 1 m/s below the ego
                 (a hard but avoidable cut-in: ~9 m bumper gap when it starts moving over).
  tailgater    : 7 m behind, 1 m/s faster than the ego, closes to a 4 m bumper gap and sits there.
  Same-direction scripted cars keep 7 m (centre) behind a scripted car ahead in their lane, braking at most 6 m/s^2 to do so.
  swerver      : in the left lane 30 m ahead at the ego's speed, weaving +-1.6 m sideways with a 3 s period (half of it in the ego lane).
  oncoming_drift: two lanes left, driving the opposite way from 70 m ahead at 8 m/s, drifting one lane towards the ego lane.
"""
import math
import numpy as np

LANE_W = 3.5
CAR_L, CAR_W = 4.6, 1.9
EGO_L = 5.2          # the planners' egos (nuPlan Pacifica 5.18 m, MIND 4.5 m box): used for bumper gaps


class Centreline:
    def __init__(self, xy, extend=200.0):
        xy = np.asarray(xy, float); keep = np.concatenate([[True], np.linalg.norm(np.diff(xy, axis=0), axis=1) > 0.05]); xy = xy[keep]
        if len(xy) < 2: xy = np.vstack([xy, xy + [1.0, 0.0]])
        d_end = xy[-1] - xy[-2]; d_end /= np.linalg.norm(d_end); d0 = xy[1] - xy[0]; d0 /= np.linalg.norm(d0)
        self.xy = np.vstack([xy[0] - d0 * 60.0, xy, xy[-1] + d_end * extend])       # extend backwards and forwards
        seg = np.linalg.norm(np.diff(self.xy, axis=0), axis=1); self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.s0 = 60.0                                                               # s of the original start

    def project(self, x, y):
        p = np.array([x, y]); a = self.xy[:-1]; b = self.xy[1:]; ab = b - a; ap = p - a
        t = np.clip((ap * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1); q = a + t[:, None] * ab
        i = int(np.argmin(np.linalg.norm(q - p, axis=1))); return self.s[i] + t[i] * np.linalg.norm(ab[i])

    def pose(self, s, d):
        s = float(np.clip(s, 0, self.s[-1] - 1e-3)); i = int(np.searchsorted(self.s, s) - 1); i = max(0, min(i, len(self.s) - 2))
        a, b = self.xy[i], self.xy[i + 1]; u = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9); p = a + u * (b - a)
        h = math.atan2(b[1] - a[1], b[0] - a[0]); n = np.array([-math.sin(h), math.cos(h)]); q = p + n * d
        return float(q[0]), float(q[1]), h


class ChaosScripts:
    """Call step(t, ego_s, ego_v, dt) each simulator step; .states lists (x, y, heading, speed, vx, vy) per script car."""
    KINDS = ('lead_brake', 'cut_in', 'tailgater', 'swerver', 'oncoming_drift')

    def __init__(self, centreline: Centreline, kinds=None, lane_w=LANE_W):
        self.cl = centreline; self.kinds = list(kinds or self.KINDS); self.lw = lane_w; self.cars = None; self.t = 0.0; self.states = []

    def _init(self, ego_s, ego_v):
        v = max(ego_v, 3.0); self.cars = []
        for k in self.kinds:
            if k == 'lead_brake':      self.cars.append(dict(kind=k, s=ego_s + 30.0, d=0.0, v=v, dir=1))
            elif k == 'cut_in':        self.cars.append(dict(kind=k, s=ego_s + 14.0, d=self.lw, v=v + 2.0, dir=1))
            elif k == 'tailgater':     self.cars.append(dict(kind=k, s=ego_s - 7.0 - CAR_L, d=0.0, v=v + 1.0, dir=1))
            elif k == 'swerver':       self.cars.append(dict(kind=k, s=ego_s + 30.0, d=self.lw, v=v, dir=1))
            elif k == 'oncoming_drift': self.cars.append(dict(kind=k, s=ego_s + 70.0, d=2 * self.lw, v=8.0, dir=-1))

    def step(self, t, ego_s, ego_v, dt):
        if self.cars is None: self._init(ego_s, ego_v)
        self.t = t; out = []
        for c in self.cars:
            k = c['kind']
            if k == 'lead_brake':
                if t < 8.0: c['v'] = max(ego_v, 3.0)
                elif t < 13.0: c['v'] = max(0.0, c['v'] - 4.0 * dt)
                elif c['v'] < 8.0: c['v'] = min(8.0, c['v'] + 2.0 * dt)
            elif k == 'cut_in':
                if t >= 2.0: c['d'] = max(0.0, c['d'] - self.lw / 1.5 * dt); c['v'] = max(3.0, c['v'] + (max(ego_v - 1.0, 3.0) - c['v']) * min(1.0, 0.8 * dt))
            elif k == 'tailgater':
                gap = (ego_s - c['s']) - (EGO_L + CAR_L) / 2; c['v'] = max(0.0, ego_v + 1.0 if gap > 4.0 else ego_v + (gap - 4.0))
            elif k == 'swerver':
                c['v'] = max(ego_v, 3.0); c['d'] = self.lw - 1.6 * (1 - math.cos(2 * math.pi * t / 3.0)) / 2 * 2  # lw -> lw-3.2 (into the ego lane) and back
            elif k == 'oncoming_drift':
                c['d'] = max(self.lw * 0.7, 2 * self.lw - 0.6 * t)
            # same-direction scripted cars keep a 7 m centre gap to any scripted car ahead of them in the same lane (|dd| < 2 m)
            if c['dir'] > 0:
                ahead = [o for o in self.cars if o is not c and o['dir'] > 0 and abs(o['d'] - c['d']) < 2.0 and o['s'] > c['s']]
                if ahead:
                    lim = min(o['s'] for o in ahead) - 7.0
                    if c['s'] + c['v'] * dt > lim: c['v'] = max(0.0, (lim - c['s']) / dt, c['v'] - 6.0 * dt)
            c['s'] += c['dir'] * c['v'] * dt
            x, y, h = self.cl.pose(c['s'], c['d'])
            if c['dir'] < 0: h = h + math.pi
            out.append((x, y, h, c['v'], c['v'] * math.cos(h), c['v'] * math.sin(h), k))
        self.states = out; return out
