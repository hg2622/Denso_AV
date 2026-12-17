"""Easy traffic manager for the drive windows: N cars on a straight road (lanes = the human ego's logged centreline plus
lateral offsets), one of them on the keyboard, the rest IDM car-following with occasional lane changes and no collisions.

Lane frame: progress s along the centreline, lane index -> lateral offset d. TM cars: IDM against the nearest car ahead in
their lane (any car, the ego included), lane change every ~10-20 s when the adjacent lane has >= 22 m ahead and >= 14 m
behind, blended over 2.5 s. The keyboard car is a free kinematic bicycle in world coordinates; when you hop away it is
snapped back to the nearest lane and handed to the TM.
"""
import math
import random
import numpy as np
from chaos_scripts import Centreline, CAR_L, CAR_W
from drive_common import bicycle_step

IDM = dict(a_max=1.8, b=2.5, s0=3.0, T=1.4)


class TrafficCar:
    def __init__(self, idx, s, lane, v, v0):
        self.idx = idx; self.s = s; self.lane = lane; self.d_from = None; self.blend = 0.0; self.v = v; self.v0 = v0; self.next_lc = random.uniform(6.0, 16.0)
        self.kb = None   # world-frame (x, y, yaw, v, steer) while on the keyboard
        self.x = self.y = self.yaw = 0.0; self.acc = 0.0


class SimpleTM:
    def __init__(self, centreline: Centreline, lane_offsets, n, ego_s, ego_v, seed=0, wheelbase=3.0):
        random.seed(seed); self.cl = centreline; self.offs = list(lane_offsets); self.wb = wheelbase; self.cars = []
        base_lane = self.offs.index(0.0) if 0.0 in self.offs else 0
        spots = [(16.0, base_lane), (6.0, (base_lane + 1) % len(self.offs)), (-14.0, base_lane), (34.0, (base_lane + 1) % len(self.offs)), (-26.0, (base_lane - 1) % len(self.offs))]
        v = max(4.0, ego_v)
        for i in range(n):
            ds, lane = spots[i % len(spots)]; c = TrafficCar(i, ego_s + ds, lane, v, v0=v * random.uniform(0.9, 1.15)); self._place(c); self.cars.append(c)

    def _place(self, c):
        d = self.offs[c.lane] if c.d_from is None else self.offs[c.lane] + (c.d_from - self.offs[c.lane]) * max(0.0, 1.0 - c.blend)
        c.x, c.y, c.yaw = self.cl.pose(c.s, d)

    def _lane_of(self, x, y):
        s = self.cl.project(x, y); px, py, h = self.cl.pose(s, 0.0); d = -(x - px) * math.sin(h) + (y - py) * math.cos(h)
        return s, int(np.argmin([abs(d - o) for o in self.offs])), d

    def occupancy(self, ego_xyv):
        """(s, lane, v) of every car incl. the ego, for gap checks."""
        occ = []
        for c in self.cars:
            if c.kb is not None: s, lane, _ = self._lane_of(c.kb[0], c.kb[1]); occ.append((s, lane, c.kb[3], c))
            else: occ.append((c.s, c.lane, c.v, c))
        if ego_xyv is not None:
            s, lane, _ = self._lane_of(ego_xyv[0], ego_xyv[1]); occ.append((s, lane, ego_xyv[2], 'ego'))
        return occ

    @staticmethod
    def _ahead(occ, s, lane, me):
        best = None
        for (so, ln, vo, who) in occ:
            if who is me or ln != lane or so <= s: continue
            if best is None or so < best[0]: best = (so, vo)
        return best

    @staticmethod
    def _behind(occ, s, lane, me):
        best = None
        for (so, ln, vo, who) in occ:
            if who is me or ln != lane or so >= s: continue
            if best is None or so > best[0]: best = (so, vo)
        return best

    def step(self, dt, ego_xyv, kb_idx, keys):
        """Advance all cars one step. ego_xyv = (x, y, v) of the algorithm's ego (an obstacle for the TM). Returns the car states."""
        occ = self.occupancy(ego_xyv)
        for c in self.cars:
            if c.idx == kb_idx:
                if c.kb is None: c.kb = [c.x, c.y, c.yaw, c.v, 0.0]
                x, y, yaw, v, st = c.kb; acc = 3.0 * keys.throttle - 6.0 * keys.brake - (8.0 if keys.handbrake else 0.0) - 0.15 - 0.004 * v * v
                if v < 0.05 and acc < 0: acc = 0.0
                st = keys.steer * 0.45 / (1.0 + 0.08 * v); x, y, yaw, v = bicycle_step(x, y, yaw, v, acc, st, dt, self.wb); c.kb = [x, y, yaw, v, st]; c.x, c.y, c.yaw, c.v, c.acc = x, y, yaw, v, acc
                continue
            if c.kb is not None:      # released by the keyboard: snap into the nearest lane
                c.s, c.lane, d = self._lane_of(c.kb[0], c.kb[1]); c.d_from = d; c.blend = 0.0; c.v = c.kb[3]; c.kb = None
            # IDM against the car ahead in my lane
            lead = self._ahead(occ, c.s, c.lane, c); a = IDM['a_max'] * (1 - (c.v / max(c.v0, 0.1)) ** 4)
            if lead is not None:
                gap = lead[0] - c.s - CAR_L; dv = c.v - lead[1]; s_star = IDM['s0'] + max(0.0, c.v * IDM['T'] + c.v * dv / (2 * math.sqrt(IDM['a_max'] * IDM['b'])))
                a -= IDM['a_max'] * (s_star / max(gap, 0.5)) ** 2
            a = max(-6.0, min(IDM['a_max'], a)); c.acc = a; c.v = max(0.0, c.v + a * dt); c.s += c.v * dt
            # occasional lane change when the neighbour lane is free
            c.next_lc -= dt
            if c.next_lc <= 0 and c.d_from is None and len(self.offs) > 1:
                for ln in random.sample([c.lane - 1, c.lane + 1], 2):
                    if not (0 <= ln < len(self.offs)): continue
                    ah = self._ahead(occ, c.s, ln, c); bh = self._behind(occ, c.s, ln, c)
                    if (ah is None or ah[0] - c.s > 22.0) and (bh is None or c.s - bh[0] > 14.0):
                        c.d_from = self.offs[c.lane]; c.lane = ln; c.blend = 0.0; break
                c.next_lc = random.uniform(10.0, 20.0)
            if c.d_from is not None:
                c.blend += dt / 2.5
                if c.blend >= 1.0: c.d_from = None
            self._place(c)
        return [(c.x, c.y, c.yaw, c.v, c.v * math.cos(c.yaw), c.v * math.sin(c.yaw), c.idx) for c in self.cars]
