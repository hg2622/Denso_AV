"""Drive inside MIND's Argoverse 2 closed-loop simulator with a live panel of the MIND paper's metrics: you (keyboard) or MIND at the wheel.

    ~/miniconda3/envs/mind/bin/python contingency_driving/carla_adapters/mind_drive.py --config configs/demo_4.json [--chaos all] [--duration 20]
    ~/miniconda3/envs/mind/bin/python contingency_driving/carla_adapters/mind_drive.py --config configs/demo_4.json --driver mind   (MIND drives; 3-6 s per plan, so the view advances in jumps)
Panel: avgSpd, maxAbsAcc, rmsAcc = the three closed-loop metrics of the MIND paper (Argoverse 2 simulator), running values.

What is theirs: the Simulator (Argoverse 2 scenario + HD map, replayed agents at 0.02 s), the AV's kinematic bicycle model
(kine_propagate with their VehicleParam limits: 15 m/s, 45 deg steer, 6 m/s^2). What is ours: KeyboardAgent, a CustomizedAgent
whose plan() returns your (acceleration, steering) instead of MIND's, the pygame top-down view, optional chaos cars.
Rates: physics and keyboard 50 Hz (their 0.02 s step), render 25 Hz. MIND itself needs 3 to 6 s per plan here, so it is not
run as a live advisor (the view would freeze); use mind_chaos.py / run_mind_native.py to watch MIND drive the same scene.
Beyond the scenario's 11 s the replayed agents freeze in place (their logs end); the map and the scripted cars keep working.
"""
import argparse, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); MIND = os.path.abspath(os.path.join(HERE, '..', 'MIND'))
sys.path.insert(0, HERE); sys.path.insert(0, MIND); os.chdir(MIND)
import numpy as np
for _n, _t in (('bool', bool), ('int', int), ('float', float), ('complex', complex), ('object', object)):
    if not hasattr(np, _n): setattr(np, _n, _t)
from shapely.geometry import Polygon as ShPoly
from simulator import Simulator
from agent import CustomizedAgent, NonReactiveAgent, MINDAgent
from drive_common import KeyState, TopDown
from live_metrics import MindLive
from av2.datasets.motion_forecasting.data_schema import ObjectType
from common.bbox import VehicleBBox
from simple_traffic import SimpleTM
from chaos_scripts import Centreline
from shapely.geometry import Point as ShPoint
from shapely.ops import unary_union

ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--duration', type=float, default=20.0)
ap.add_argument('--driver', default='keyboard', choices=['keyboard', 'mind']); ap.add_argument('--parallel', type=int, default=0, help='solve MIND\'s scenario trees in N worker processes (same algorithm, same trees; ~3x faster)'); ap.add_argument('--verify-parallel', action='store_true'); ap.add_argument('--traffic', type=int, default=0, help='straight-road mode: MIND drives the AV, N simple cars around it, you hold one (E hops), no replayed agents'); ap.add_argument('--chaos', default='', help='all | comma list'); ap.add_argument('--no_log_agents', action='store_true'); ap.add_argument('--ppm', type=float, default=9.0)
ap.add_argument('--selftest', type=float, default=0.0, help='headless: hold the throttle for N seconds and exit'); ap.add_argument('--snapshot', default='')
a = ap.parse_args()
if a.traffic: a.driver = 'mind'; a.no_log_agents = True
if a.selftest: os.environ['SDL_VIDEODRIVER'] = 'dummy'


class KeyboardAgent(CustomizedAgent):
    """MIND's CustomizedAgent with the planner replaced by the keyboard: plan() sets ctrl = (acc, steer) in their units."""
    keys = None
    def init_planner(self, cfg_dir): pass
    def update_observation(self, agents): pass
    def plan(self):
        k = self.keys; v = float(self.state[2])
        acc = 4.0 * k.throttle - 6.0 * k.brake - (8.0 if k.handbrake else 0.0) - 0.1 - 0.004 * v * v
        if v < 0.05 and acc < 0: acc = 0.0
        self.ctrl = np.array([acc, k.steer * 0.5 / (1.0 + 0.08 * v)], np.float64); return True, None


sim = Simulator(a.config); sim.init_sim(); keys = KeyState(); KeyboardAgent.keys = keys
# swap the MIND AV for the keyboard AV (same id, log history, bbox, colour, kinematic parameters)
av_old = next(x for x in sim.agents if isinstance(x, MINDAgent))
if a.driver == 'keyboard':
    av = KeyboardAgent()
    for f in ('id', 'type', 'clr', 'bbox', 'traj_info', 'traj_type', 'traj_cat', 'rec_step', 'max_step', 'lcl_smp', 'state', 'timestep', 'veh_param'): setattr(av, f, getattr(av_old, f))
    av.set_enable_timestep(0.5); sim.agents[sim.agents.index(av_old)] = av
else: av = av_old      # MIND drives (their agent, enable time from the config)
if a.driver == 'mind' and a.parallel:
    import mind_parallel; mind_parallel.install(av.planner, MIND, a.parallel); print(f'MIND trajectory trees on {a.parallel} worker processes', flush=True)
if a.chaos:
    import mind_chaos; from chaos_scripts import Centreline, ChaosScripts
    kinds = list(ChaosScripts.KINDS) if a.chaos == 'all' else a.chaos.split(',')
    if a.no_log_agents: sim.agents = [x for x in sim.agents if not isinstance(x, NonReactiveAgent) or isinstance(x, CustomizedAgent)]
    mind_chaos.COORD = mind_chaos.Coordinator(len(kinds), Centreline(np.asarray(av.traj_info[0], float)[:, :2]), av, ChaosScripts(Centreline(np.asarray(av.traj_info[0], float)[:, :2]), kinds), 0.5)
    chaos = [mind_chaos.ScriptedAgent(i, k) for i, k in enumerate(kinds)]; sim.agents += chaos
    for ag in chaos: ag.update_state(0.0)

tm = None; sel = [0]
if a.traffic:
    import mind_chaos
    sim.agents = [x for x in sim.agents if not isinstance(x, NonReactiveAgent) or isinstance(x, CustomizedAgent)]
    cl = Centreline(np.asarray(av.traj_info[0], float)[:, :2]); smx = sim.smp.map_data
    driv = unary_union([__import__('shapely.geometry', fromlist=['Polygon']).Polygon(np.asarray(d_.xyz)[:, :2]) for d_ in smx.vector_drivable_areas.values()])
    s_av = cl.project(float(av.state[0]), float(av.state[1]))
    offs = [o for o in (0.0, 3.5, -3.5) if driv.contains(ShPoint(*cl.pose(s_av + 10.0, o)[:2])) and driv.contains(ShPoint(*cl.pose(s_av + 40.0, o)[:2]))]
    tm = SimpleTM(cl, offs or [0.0], a.traffic, s_av, float(av.state[2]), seed=0, wheelbase=av.veh_param.wb)
    class TMAgent(NonReactiveAgent):
        def __init__(self, idx): super().__init__(); self.idx = idx; self.id = f'car_{idx}'; self.type = ObjectType.VEHICLE; self.bbox = VehicleBBox(); self.clr = ('orange', 'darkorange'); self.timestep = 0.0; self.state = np.zeros(4, np.float32)
        def is_valid(self): return True
        def step(self): pass
        def update_state(self, dt):
            if self.idx == 0:   # the first TM agent advances the whole traffic manager once per tick
                TMAgent.states = tm.step(dt, (float(av.state[0]), float(av.state[1]), float(av.state[2])), sel[0], keys)
            x, y, h, v = TMAgent.states[self.idx][:4]; self.state = np.array([x, y, v, h], np.float32); self.timestep += dt
    TMAgent.states = tm.step(0.0, (float(av.state[0]), float(av.state[1]), float(av.state[2])), -1, keys)
    tm_agents = [TMAgent(i) for i in range(a.traffic)]
    for ag in tm_agents: ag.update_state(0.0) if False else None; x, y, h, v = TMAgent.states[ag.idx][:4]; ag.state = np.array([x, y, v, h], np.float32)
    sim.agents += tm_agents
    print(f'traffic mode: {a.traffic} simple cars in lanes {offs}, you hold car 0, E hops; MIND drives the AV', flush=True)

# ---- map primitives from their ArgoverseStaticMap
sm = sim.smp.map_data
drivable = [np.asarray(d.xyz)[:, :2] for d in sm.vector_drivable_areas.values()]
bounds = []; centres = []
for lid, seg in sm.vector_lane_segments.items():
    bounds.append((np.asarray(seg.left_lane_boundary.xyz)[:, :2], 'DASH' in str(seg.left_mark_type) or 'NONE' in str(seg.left_mark_type)))
    bounds.append((np.asarray(seg.right_lane_boundary.xyz)[:, :2], 'DASH' in str(seg.right_mark_type) or 'NONE' in str(seg.right_mark_type)))
    centres.append(np.asarray(sm.get_lane_segment_centerline(lid))[:, :2])
view = TopDown('MIND simulator ' + ('keyboard drive' if a.driver == 'keyboard' else 'MIND drives') + '  + live metrics', ppm=a.ppm); DT = sim.sim_step; n_steps = int(a.duration / DT); live = MindLive(DT); plan_lat = []; last_tree = None
contacts = 0; in_contact = False; t_wall = time.time(); dist = 0.0; last = None
def footprint(st, bbox):
    c, s = math.cos(st[3]), math.sin(st[3]); hl, hw = bbox.l / 2, bbox.w / 2
    return ShPoly((np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]]) @ np.array([[c, s], [-s, c]]) + st[:2]).tolist())
for step in range(n_steps):
    if a.selftest: keys.throttle = 1.0 if step * DT < a.selftest * 0.7 else 0.0; keys.brake = 0.0 if step * DT < a.selftest * 0.7 else 1.0
    else: keys.poll(DT)
    if keys.quit or (a.selftest and step * DT >= a.selftest): break
    if tm is not None and keys.select is not None:
        if keys.select == 'next': sel[0] = (sel[0] + 1) % len(tm.cars)
        elif isinstance(keys.select, int) and keys.select < len(tm.cars): sel[0] = keys.select
    keys.select = None
    # ---- their run_sim body (observations, triggers, stepping), with the AV planned by the keyboard
    obs = [x.observe() for x in sim.agents if (isinstance(x, NonReactiveAgent) and x.is_valid()) or isinstance(x, CustomizedAgent)]
    for ag in sim.agents:
        if isinstance(ag, CustomizedAgent):
            ag.check_enable(sim.sim_time); rec, pl = ag.check_trigger(sim.sim_time)
            if rec: ag.step()
            if pl:
                ag.update_observation(obs)
                if ag.is_enable:
                    t0 = time.time()
                    if a.verify_parallel and a.parallel and not getattr(ag, '_verified', False) and ag.is_enable:
                        ag.planner.update_state_ctrl(ag.lcl_smp.ego_agent.state, ag.ctrl); d_ctrl, d_tree, ts_, tp_ = mind_parallel.verify(ag.planner, ag.lcl_smp); ag._verified = True
                        print(f'parallel check: max |ctrl diff| {d_ctrl:.2e}, max |tree state diff| {d_tree:.2e}; serial {ts_:.1f} s vs parallel {tp_:.1f} s', flush=True)
                    try: ok, res = ag.plan()
                    except AssertionError: ok, res = False, None
                    if a.driver == 'mind': plan_lat.append(time.time() - t0)
                    if ok and res is not None: last_tree = res
        elif isinstance(ag, NonReactiveAgent): ag.step()
        ag.update_state(DT)
    sim.sim_time += DT
    if step % 2: continue        # render at 25 Hz
    st = av.state; cx, cy, yaw, v = float(st[0]), float(st[1]), float(st[3]), float(st[2])
    if tm is not None: kc = tm.cars[sel[0]]; view.set_view(kc.x, kc.y, kc.yaw, keys.zoom)
    else: view.set_view(cx, cy, yaw, keys.zoom)
    view.screen.fill(view.BG)
    for p in drivable:
        if np.min(np.hypot(p[:, 0] - cx, p[:, 1] - cy)) < 160: view.poly(p, view.ROAD)
    for b, dashed in bounds:
        if np.min(np.hypot(b[:, 0] - cx, b[:, 1] - cy)) < 120: view.line(b, view.LANE_MARK, 1, dashed=dashed)
    for c in centres:
        if np.min(np.hypot(c[:, 0] - cx, c[:, 1] - cy)) < 120: view.line(c, (105, 105, 110), 1, dashed=True)
    egop = footprint(st, av.bbox); hit = False
    chaos_xy = np.array([ag.state[:2] for ag in sim.agents if str(ag.id).startswith('chaos')]).reshape(-1, 2)
    for ag in sim.agents:
        if ag is av or not ((isinstance(ag, NonReactiveAgent) and ag.is_valid()) or isinstance(ag, CustomizedAgent)): continue
        s2 = ag.state; is_chaos = str(ag.id).startswith('chaos'); col = (255, 127, 14) if is_chaos else (31, 119, 180)
        if tm is not None and str(ag.id).startswith('car_'):
            col = (40, 40, 40) if ag.idx == sel[0] else (255, 140, 0); view.box(float(s2[0]), float(s2[1]), float(s2[3]), ag.bbox.l, ag.bbox.w, col)
            px = view.to_px(np.array([[float(s2[0]), float(s2[1])]]))[0]; view.screen.blit(view.font.render(str(ag.idx), True, (255, 255, 255)), (px[0] - 5, px[1] - 9))
            if egop.intersects(footprint(s2, ag.bbox)): hit = True
            continue
        if not is_chaos and len(chaos_xy) and np.min(np.hypot(chaos_xy[:, 0] - s2[0], chaos_xy[:, 1] - s2[1])) < 9.0: continue   # replayed car sitting inside a scripted one: hidden (as in nuplan_chaos.py)
        view.box(float(s2[0]), float(s2[1]), float(s2[3]), ag.bbox.l, ag.bbox.w, col)
        if abs(s2[0] - cx) < 15 and abs(s2[1] - cy) < 15 and egop.intersects(footprint(s2, ag.bbox)): hit = True
    if hit and not in_contact: contacts += 1
    in_contact = hit; live.step(v, hit, float(av.ctrl[0]) if (av.ctrl is not None and getattr(av, 'is_enable', False)) else None)
    if last_tree is not None:       # MIND: scenario tree = other cars' futures per branch (orange, opacity = branch probability); ego trajectory tree = one line per leaf (blue, same opacity)
        try:
            probs = []
            for tree in last_tree[0]:
                for leaf in tree.get_leaf_nodes():
                    node = leaf; full = {}; pr = float(np.asarray(leaf.data[0]).ravel()[0]); probs.append(pr)
                    while True:
                        prob, trajs, covs, tgt = node.data
                        for kk, tr in enumerate(trajs[1:]): full[kk] = tr if kk not in full else np.concatenate((tr, full[kk]), 0)
                        if node.parent_key is None: break
                        node = tree.get_node(node.parent_key)
                    for tr in full.values():
                        if len(tr) > 1: view.line(tr, (255, 150, 30), 3 if pr > 0.5 else 2, alpha=40 + 215 * pr); view.dots(tr, (255, 150, 30), every=10, alpha=40 + 215 * pr)   # 1 s ticks, 6 s end point
            for tree in last_tree[1]:
                leaves = list(tree.leaves)
                for li, leaf_key in enumerate(leaves):
                    pr = probs[li] if li < len(probs) and len(probs) == len(leaves) else 1.0 / max(1, len(leaves))
                    tl_ = np.array([n.data[0][:2] for n in tree.retrieve_nodes_to_root(leaf_key)])[::-1]; view.line(tl_, (90, 170, 255), 4 if pr > 0.5 else 2, alpha=60 + 195 * pr); view.dots(tl_, (90, 170, 255), every=5, alpha=60 + 195 * pr)
        except Exception as e: pass
    view.box(cx, cy, yaw, av.bbox.l, av.bbox.w, (220, 60, 60) if not hit else (255, 0, 0))
    if last is not None: dist += math.hypot(cx - last[0], cy - last[1])
    last = (cx, cy)
    who = 'YOU drive' if a.driver == 'keyboard' else 'MIND drives'
    if tm is not None: who = f'MIND drives AV (red)   YOU drive car {sel[0]} (black), E = next   others: simple traffic'
    view.hud([f'MIND simulator  {who}  t = {sim.sim_time:5.1f} s   {v * 3.6:4.0f} km/h   acc {float(av.ctrl[0]) if av.ctrl is not None else 0:+.1f}   contacts {contacts}' + (f'   MIND {np.mean(plan_lat[-5:]):.1f} s/plan' if plan_lat else '') + ('   (replayed agents frozen after 11 s)' if sim.sim_time > 11 else ''),
              'W/S A/D Space  +/- zoom  E hops  ESC quit   blue = MIND ego trajectory tree (opacity = branch probability)   orange = other cars as predicted per branch, dots = 1 s ticks, big dot = 6 s end (fainter = less likely)   blue boxes = replayed agents'])
    view.end_overlay(); view.panel(live.rows(), w=400)
    if a.snapshot and abs(sim.sim_time - a.selftest * 0.5) < DT: import pygame; pygame.image.save(view.screen, a.snapshot)
    view.flip(25)
print(f'=== {a.driver} drove {sim.sim_time:.1f} s, {dist:.0f} m, {contacts} contacts; wall {time.time() - t_wall:.1f} s = {sim.sim_time / max(1e-6, time.time() - t_wall):.2f}x real time', flush=True)
print('MIND paper metrics for this run: ' + ', '.join(f'{lab.split()[0]} {val}' for lab, val, _ in live.rows()[1:]), flush=True)
