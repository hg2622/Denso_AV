"""MIND driving the ego LIVE in CARLA (physics on, Traffic-Manager cars react), recorded from a top-down camera.

    bash carla_server.sh   (terminal 1)
    ~/miniconda3/envs/mind/bin/python contingency_driving/carla_adapters/mind_live.py --town Town05 --duration 25
        --record selected_runs/contingency/mind_live_town05.mp4

Theirs, unchanged: MINDAgent / MINDPlanner (SIMPL scene predictor + checkpoint, AIME scenario tree, iLQR trajectory
tree, kinematic bicycle model). Ours: observations come from CARLA every 0.1 s (their planning rate), the lane graph and
target lane from OpenDRIVE (mind_core.py), and the ego is a CARLA vehicle: the control MIND returns (acceleration,
steering) is integrated with their kinematic model for 0.1 s and the car is commanded the velocity that reaches that
pose. Drawn in the world: scenario tree = predicted futures of the other cars (cyan, one polyline per branch), the ego
trajectory tree (blue, one polyline per leaf), the target lane (green). MIND is slow (3 to 6 s per plan on this machine);
CARLA waits for it (synchronous mode), so 25 s of driving takes 15 to 25 min to record.
"""
import argparse, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); MIND = os.path.abspath(os.path.join(HERE, '..', 'MIND'))
_CWD = os.getcwd(); sys.path.insert(0, HERE); sys.path.insert(0, MIND)
import numpy as np
for _n, _t in (('bool', bool), ('int', int), ('float', float), ('complex', complex), ('object', object)):   # Theano 1.0.5 on new NumPy
    if not hasattr(np, _n): setattr(np, _n, _t)
from av2.datasets.motion_forecasting.data_schema import ObjectType
from carla_map import load_or_build, chain_from, chain_points, nearest_segment
from live_common import LiveWorld
from mind_core import MindMap

ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=2000); ap.add_argument('--town', default='Town05'); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--npcs', type=int, default=18); ap.add_argument('--duration', type=float, default=25.0); ap.add_argument('--warmup', type=float, default=5.0)
ap.add_argument('--target-speed', type=float, default=11.0, help='m/s'); ap.add_argument('--radius', type=float, default=120.0); ap.add_argument('--weather', default='clear_noon')
ap.add_argument('--config', default='planners/mind/configs/demo_1.json'); ap.add_argument('--record', default='selected_runs/contingency/mind_live_town05.mp4'); ap.add_argument('--cam-height', type=float, default=52.0)
a = ap.parse_args(); a.record = os.path.join(_CWD, a.record) if not os.path.isabs(a.record) else a.record; os.makedirs(os.path.dirname(a.record), exist_ok=True)

polys = load_or_build(a.town); W = LiveWorld(polys, port=a.port, town=a.town, seed=a.seed, weather=a.weather, npcs=a.npcs, record=a.record, cam_height=a.cam_height); DT = W.dt
os.chdir(MIND)   # their config/checkpoint paths are relative to the MIND root
import planners.mind.scenario_tree as st_mod  # noqa: E402
from common.semantic_map import SemanticMap  # noqa: E402
from common.bbox import VehicleBBox  # noqa: E402
from common.kinematics import kine_propagate  # noqa: E402
from agent import MINDAgent, AgentColor, AgentObservation  # noqa: E402
M = MindMap(polys, a.radius); st_mod.update_lane_graph_from_argo = M.update_lane_graph

# ---- target lane = the straightest chain ahead of the spawn; semantic map around it
pose, _, _ = W.ego_state(); seg0 = nearest_segment(polys, pose[0], pose[1], heading=float(pose[2]))
ego_chain = chain_from(polys, seg0, 500.0); chain_pts = chain_points(polys, ego_chain); smp = M.semantic_map(SemanticMap, ego_chain, chain_pts)
f32 = lambda *v: np.array(v, np.float32)
ag = MINDAgent(); st0 = f32(pose[0], pose[1], 0.0, pose[2])
ag.init('AV', [ObjectType.VEHICLE], 'av', [st0[None, :2], st0[None, 3], st0[None, 2], np.ones(1, bool)], smp, AgentColor().ego_disable(), use_traj=False, semantic_lane_id=0, target_velocity=a.target_speed)
ag.set_enable_timestep(0.0); ag.init_planner(a.config); ag.update_target_lane(smp, 0); ag.check_enable(0.0); ag.ctrl = np.zeros(2, np.float32)
print(f'MIND ready; target lane {len(chain_pts)} pts, {len(smp.semantic_lanes)} semantic lanes', flush=True)

def observe(t):
    """CARLA -> their AgentObservation list (ego id 'AV'); also sets the ego agent's state."""
    obs = []
    for v in [W.ego] + [o for (o, _, _, _) in W.others(1, max_dist=a.radius)]:
        h = W.hist_array(v, 1)[-1]
        if np.isnan(h[0]): continue
        o = AgentObservation(); o.id = 'AV' if v.id == W.ego.id else str(v.id); o.type = ObjectType.VEHICLE; o.clr = AgentColor().exo(); o.bbox = VehicleBBox()
        o.state = f32(h[0], h[1], math.hypot(h[3], h[4]), h[2]); o.timestep = t; obs.append(o)
        if v.id == W.ego.id: ag.state = o.state.copy(); ag.timestep = t
    return obs

# ---- warm-up: roll along the lane while MIND's observation tracks fill (it needs 5 s of history at 10 Hz)
for i in range(int(a.warmup / DT)):
    ag.update_observation(observe(W.sim_t)); W.follow_chain(chain_pts, min(a.target_speed * 0.9, 1.0 + 4.0 * i * DT)); W.tick()
    W.write_frame([f'MIND live in CARLA ({a.town})   t = {W.sim_t:5.1f} s   warm-up (filling the 5 s observation history)'])
print('warm-up done, MIND takes over', flush=True)

def draw(res):
    scen_trees, traj_trees = res
    for tree in scen_trees:                       # predicted futures of the other cars, per branch (leaf -> root, as their draw_scen_trees)
        for leaf in tree.get_leaf_nodes():
            node = leaf; full = {}
            while True:
                prob, trajs, covs, tgt = node.data
                for k, tr in enumerate(trajs[1:]): full[k] = tr if k not in full else np.concatenate((tr, full[k]), 0)
                if node.parent_key is None: break
                node = tree.get_node(node.parent_key)
            for tr in full.values():
                if len(tr) > 1: W.draw_polyline(tr, (0, 42, 58), z=0.42, thickness=0.15, step=3); W.draw_point(tr[-1, 0], tr[-1, 1], (0, 42, 58), z=0.5, size=0.13)
    for tree in traj_trees:                       # the ego trajectory tree: one polyline per leaf (shared trunk)
        for leaf_key in tree.leaves:
            nodes = tree.retrieve_nodes_to_root(leaf_key); tr = np.array([n.data[0][:2] for n in nodes])[::-1]
            W.draw_polyline(tr, (6, 14, 62), z=0.5, thickness=0.28, step=1); W.draw_point(tr[-1, 0], tr[-1, 1], (6, 14, 62), z=0.55, size=0.14)

# ---- closed loop
lat = []; n_plans = 0; n_fail = 0; t_wall = time.time(); res = None; vp = ag.veh_param
try:
    for i in range(int(a.duration / DT)):
        t = W.sim_t; ag.update_observation(observe(t))
        t0 = time.time()
        try: ok, out = ag.plan()
        except AssertionError: ok, out = False, None     # their "No end node" case: keep the last control for this tick
        lat.append(time.time() - t0); n_plans += 1
        if ok: res = out
        else: n_fail += 1; print(f'plan skipped at t={t:.1f}s (no scenario-tree end node), keeping last control', flush=True)
        # integrate MIND's control with their kinematic bicycle for one planning step, then track that pose
        s = ag.state.astype(np.float64).copy()
        for _ in range(5): s = kine_propagate(s, ag.ctrl, DT / 5, vp.wb, vp.max_spd, vp.max_str)
        W.drive_to(float(s[0]), float(s[1]), float(s[3]), float(s[2]))
        if res is not None: draw(res)
        near = chain_pts[np.linalg.norm(chain_pts - ag.state[:2], axis=1) < 70]
        if len(near) > 1: W.draw_polyline(near, (0, 24, 0), z=0.3, thickness=0.09, step=2)
        W.tick(); _, v_meas, _ = W.ego_state()
        n_sc = sum(len(tr.get_leaf_nodes()) for tr in res[0]) if res else 0
        W.write_frame([f'MIND live in CARLA ({a.town})   t = {W.sim_t:5.1f} s   ego {v_meas * 3.6:4.0f} km/h   {n_sc} scenario branches   plan {np.mean(lat[-5:]):.1f} s   acc {ag.ctrl[0]:+.1f} steer {math.degrees(ag.ctrl[1]):+.0f} deg   ego collisions {len(W.collisions)}',
                       'cyan: scenario tree = other cars predicted, one line per branch   blue: ego trajectory tree, one line per leaf   green: target lane'])
        if (i + 1) % 20 == 0: print(f'  t={W.sim_t:.1f}s  ego {v_meas * 3.6:.0f} km/h  plan {np.mean(lat):.2f}s  skipped {n_fail}  collisions {len(W.collisions)}  wall {time.time() - t_wall:.0f}s', flush=True)
except KeyboardInterrupt: pass
finally:
    print(f'=== {W.sim_t:.0f} s simulated in {time.time() - t_wall:.0f} s wall; {n_plans} plans, mean {np.mean(lat) if lat else 0:.2f} s, {n_fail} skipped; ego collisions {len(W.collisions)} {[c[1] for c in W.collisions][:5]}; video {a.record}', flush=True)
    W.close()
