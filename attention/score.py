"""Context-weighted attention risk + 30-day style score (formula from the team's scoring method, attention1-3.png).

  risk(t)  = clip[0,1]( D(t) - S(t) + beta * max(0, z) )
  D(t)     = 0.1 + 0.3 c_ttc + 0.1 c_hw + 0.3 c_ped + 0.1 J + 0.1 W                      scene demand
  S(t)     = (1 - g) (1 - 0.5 r) (1 - p) (1 - 0.3 h)                                       attention supply
  c_x, g, r, p = clip[0,1]( (x - x_start) / (x_full - x_start) )                           ramps (table below)
  net      = k_minus * sum_events integral (risk - theta0)^+ dt  -  sum_days min(5, k_plus * M_d)    [points]
  score    = 100 - lambda * net * 100 / sum_d km_d                                         clipped to [0, 100]
An event is a continuous stretch with risk > theta0. M_d = minutes on day d with D >= 0.5 and no event.
In the simulator one session = one day; use km_floor so a short drive does not divide by ~0 km.
"""
import collections, math

RAMPS = {   # x_start -> x_full  (c_ttc, c_hw, c_ped ramp the "wrong" way: closeness rises as the value falls)
    'g': (0.5, 2.5), 'r': (0.30, 0.60), 'p': (0.10, 0.25),
    'ttc': (4.0, 1.5), 'hw': (2.0, 1.0), 'ped': (30.0, 10.0)}
BETA, THETA0, K_MINUS, K_PLUS, LAMBDA, CREDIT_CAP = 0.05, 0.2, 20.0, 0.5, 1.0, 5.0

def clip01(v): return 0.0 if v < 0 else (1.0 if v > 1 else v)
def ramp(name, x):
    a, b = RAMPS[name]
    if x is None or (isinstance(x, float) and math.isinf(x)): x = a if b < a else a      # missing (no lead car etc.) = no demand
    return clip01((x - a) / (b - a))

def demand(ttc, headway, ped_dist, junction, weather):
    c = dict(ttc=ramp('ttc', ttc), hw=ramp('hw', headway), ped=ramp('ped', ped_dist))
    D = 0.1 + 0.3 * c['ttc'] + 0.1 * c['hw'] + 0.3 * c['ped'] + 0.1 * float(junction) + 0.1 * float(weather)
    return clip01(D), c

def supply(glance_s, off_ratio_10s, perclos, hands_off):
    g, r, p = ramp('g', glance_s), ramp('r', off_ratio_10s), ramp('p', perclos)
    S = (1 - g) * (1 - 0.5 * r) * (1 - p) * (1 - 0.3 * float(hands_off))
    return clip01(S), dict(g=g, r=r, p=p)

class Baseline:
    """driver's own baseline of (r, p): running mean / std after a warm-up; z = largest deviation in sigmas, capped at 3."""
    def __init__(self, warmup_s=60.0):
        self.n = 0; self.mean = [0.0, 0.0]; self.m2 = [0.0, 0.0]; self.t = 0.0; self.warmup = warmup_s
    def update(self, dt, r, p):
        self.t += dt; self.n += 1
        for i, x in enumerate((r, p)):
            d = x - self.mean[i]; self.mean[i] += d / self.n; self.m2[i] += d * (x - self.mean[i])
        if self.t < self.warmup or self.n < 30: return 0.0
        z = 0.0
        for i, x in enumerate((r, p)):
            sd = math.sqrt(self.m2[i] / (self.n - 1)); sd = max(sd, 0.02)
            z = max(z, (x - self.mean[i]) / sd)
        return min(max(z, 0.0), 3.0)

class AttentionScore:
    def __init__(self, km_floor=5.0):
        self.km = 0.0; self.km_floor = km_floor; self.risk_int = 0.0; self.events = 0; self.in_event = False; self.event_t = 0.0
        self.credit_min = 0.0; self.credit_acc_s = 0.0; self.baseline = Baseline(); self.off_hist = collections.deque()
        self.D = self.S = self.risk = 0.0; self.c = {}; self.z = 0.0; self.score = 100.0; self.net = 0.0
    def update(self, dt, dist_m, eyes_on_road, glance_s, perclos, hands_off, ttc, headway, ped_dist, junction, weather, sim_t):
        self.km += dist_m / 1000.0
        self.off_hist.append((sim_t, 0.0 if eyes_on_road else 1.0))
        while self.off_hist and sim_t - self.off_hist[0][0] > 10.0: self.off_hist.popleft()
        r_raw = sum(v for _, v in self.off_hist) / max(len(self.off_hist), 1)
        self.D, self.c = demand(ttc, headway, ped_dist, junction, weather)
        self.S, s = supply(glance_s, r_raw, perclos, hands_off); self.c.update(s); self.c['r_raw'] = r_raw
        self.z = self.baseline.update(dt, r_raw, perclos)
        self.risk = clip01(self.D - self.S + BETA * max(0.0, self.z))
        excess = max(0.0, self.risk - THETA0)
        if excess > 0:
            if not self.in_event: self.events += 1; self.in_event = True; self.event_t = 0.0
            self.event_t += dt; self.risk_int += excess * dt; self.credit_acc_s = 0.0
        else:
            self.in_event = False
            if self.D >= 0.5: self.credit_acc_s += dt
            if self.credit_acc_s >= 60.0: self.credit_acc_s -= 60.0; self.credit_min += 1
        credit = min(CREDIT_CAP, K_PLUS * self.credit_min)
        self.net = K_MINUS * self.risk_int - credit
        self.score = min(100.0, max(0.0, 100.0 - LAMBDA * self.net * 100.0 / max(self.km, self.km_floor)))
        return self.risk
