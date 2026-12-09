"""MIND (HKUST, multi-modal integrated prediction and decision-making) driving the ego through a CARLA log.

What is theirs, unchanged: the scenario-tree generator with adaptive branching (AIME), the SIMPL-based scene predictor and
its checkpoint, the iLQR trajectory-tree (contingency) optimiser, the nonreactive replay agents, the kinematic ego model
and the renderer (scenario-tree bands, trajectory-tree bands, agents).
What this file supplies from CARLA instead of Argoverse 2: the lane graph the network reads (from OpenDRIVE, same 15 m /
10-node segmentation and the same per-node attributes), the semantic lanes used as target lanes, the agents (a logged
CARLA run replayed at MIND's 0.02 s step) and the map drawing. Frames: CARLA -> right-handed (x, -y, -yaw).

    ~/miniconda3/envs/mind/bin/python contingency_driving/carla_adapters/mind_carla.py --log selected_runs/rift/rift5.npz --town Town05
        --start 5 --duration 25 --out selected_runs/contingency/mind_rift5.mp4
"""
import argparse, copy, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); MIND = os.path.abspath(os.path.join(HERE, '..', 'MIND'))
_CWD = os.getcwd(); sys.path.insert(0, HERE); sys.path.insert(0, MIND); os.chdir(MIND)   # their configs are relative to the MIND root
import numpy as np, cv2
# MIND's iLQR layer uses Theano 1.0.5, which looks up removed NumPy aliases (getattr(np, 'bool') ...): restore them first
for _n, _t in (('bool', bool), ('int', int), ('float', float), ('complex', complex), ('object', object)):
    if not hasattr(np, _n): setattr(np, _n, _t)
from shapely.geometry import LineString
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from av2.datasets.motion_forecasting.data_schema import ObjectType, TrackCategory
from carla_map import load_or_build, chain_from, chain_points, nearest_segment, cross_class
from carla_log import load_log
import planners.mind.scenario_tree as st_mod
from planners.mind import utils as mind_utils
from common.semantic_map import SemanticMap, LocalSemanticMap
from common.visualization import draw_agent, draw_scen_trees, draw_traj_trees, draw_traj, reset_ax
from agent import NonReactiveAgent, MINDAgent, AgentColor

ap = argparse.ArgumentParser(); ap.add_argument('--log', required=True); ap.add_argument('--town', default='Town05'); ap.add_argument('--out', required=True)
ap.add_argument('--start', type=float, default=5.0, help='log time [s] at which MIND takes over the ego'); ap.add_argument('--duration', type=float, default=25.0)
ap.add_argument('--target-speed', type=float, default=-1, help='m/s; -1 = ego mean logged speed'); ap.add_argument('--view', type=float, default=28)
ap.add_argument('--radius', type=float, default=120, help='lanes within this distance of the ego feed the network')
ap.add_argument('--config', default='planners/mind/configs/demo_1.json'); ap.add_argument('--render-every', type=int, default=5, help='render one frame every N sim steps (0.02 s)')
a = ap.parse_args(); a.log = os.path.join(_CWD, a.log) if not os.path.isabs(a.log) else a.log; a.out = os.path.join(_CWD, a.out) if not os.path.isabs(a.out) else a.out
os.makedirs(os.path.dirname(a.out), exist_ok=True)

# ------------------------------------------------------------------ CARLA map -> MIND lane graph + semantic lanes
polys = load_or_build(a.town)
def seg_record(p):
    return dict(cl=p['center'][:, :2].astype(np.float64), lane_type=0, intersect=int(p['is_int']), cross_left=cross_class(p['left_type']),
                cross_right=cross_class(p['right_type']), left=int(p['left_nb'] is not None), right=int(p['right_nb'] is not None))
records = [seg_record(p) for p in polys]; seg_centers = np.array([r['cl'].mean(0) for r in records])

def update_lane_graph_from_carla(map_data, orig, rot):
    """Same output as MIND's update_lane_graph_from_argo, from CARLA segments within --radius of the ego."""
    node_ctrs, node_vecs, lane_type, intersect, cross_left, cross_right, left, right, lane_ctrs, lane_vecs = ([] for _ in range(10))
    NUM_SEG_POINTS, SEG_LENGTH = 10, 15.0
    near = np.where(np.linalg.norm(seg_centers - np.asarray(orig)[None], axis=1) < a.radius)[0]
    for i in near:
        r = map_data[i]; cl_ls = LineString(r['cl']); num_segs = max(int(math.floor(cl_ls.length / SEG_LENGTH)), 1); ds = cl_ls.length / num_segs
        for s_i in range(num_segs):
            pts = np.array([cl_ls.interpolate(s).coords[0] for s in np.linspace(s_i * ds, (s_i + 1) * ds, NUM_SEG_POINTS + 1)])
            ctrln = (pts - orig).dot(rot); anch_pos = ctrln.mean(0); dv = ctrln[-1] - ctrln[0]
            if np.linalg.norm(dv) < 1e-3: continue
            anch_vec = dv / np.linalg.norm(dv); anch_rot = np.array([[anch_vec[0], -anch_vec[1]], [anch_vec[1], anch_vec[0]]])
            lane_ctrs.append(anch_pos); lane_vecs.append(anch_vec); ctrln = (ctrln - anch_pos).dot(anch_rot)
            node_ctrs.append(((ctrln[:-1] + ctrln[1:]) / 2).astype(np.float32)); node_vecs.append((ctrln[1:] - ctrln[:-1]).astype(np.float32))
            lt = np.zeros(3); lt[r['lane_type']] = 1; lane_type.append(np.repeat(lt[None], NUM_SEG_POINTS, 0))
            intersect.append(np.full(NUM_SEG_POINTS, r['intersect'], np.float32))
            cl = np.zeros(3); cl[r['cross_left']] = 1; cross_left.append(np.repeat(cl[None], NUM_SEG_POINTS, 0))
            cr = np.zeros(3); cr[r['cross_right']] = 1; cross_right.append(np.repeat(cr[None], NUM_SEG_POINTS, 0))
            left.append(np.full(NUM_SEG_POINTS, r['left'], np.float32)); right.append(np.full(NUM_SEG_POINTS, r['right'], np.float32))
    g = dict(node_ctrs=np.stack(node_ctrs).astype(np.float32), node_vecs=np.stack(node_vecs).astype(np.float32), lane_ctrs=np.array(lane_ctrs, np.float32), lane_vecs=np.array(lane_vecs, np.float32),
             lane_type=np.stack(lane_type).astype(np.int16), intersect=np.stack(intersect).astype(np.int16), cross_left=np.stack(cross_left).astype(np.int16), cross_right=np.stack(cross_right).astype(np.int16),
             left=np.stack(left).astype(np.int16), right=np.stack(right).astype(np.int16))
    g['num_nodes'] = g['node_ctrs'].shape[0] * g['node_ctrs'].shape[1]; g['num_lanes'] = g['lane_ctrs'].shape[0]; return g
st_mod.update_lane_graph_from_argo = update_lane_graph_from_carla   # the scenario tree calls this name on lcl_smp.map_data

def lane_info_arrays(seq):
    """MIND's per-point info list for a semantic lane: [intersect(N), lane_type(N,3), cross_left(N,3), cross_right(N,3), left(N), right(N)]."""
    n_pts = []; recs = []
    for k, s in enumerate(seq):
        n = len(polys[s]['center']) - (0 if k == 0 else 1); n_pts.append(n); recs.append(records[s])
    def rep(fn): return np.concatenate([np.repeat(np.asarray(fn(r), np.float32)[None], n, 0) for r, n in zip(recs, n_pts)], 0)
    onehot = lambda i: np.eye(3, dtype=np.float32)[i]
    return [rep(lambda r: r['intersect']).reshape(-1), rep(lambda r: onehot(r['lane_type'])), rep(lambda r: onehot(r['cross_left'])), rep(lambda r: onehot(r['cross_right'])),
            rep(lambda r: r['left']).reshape(-1), rep(lambda r: r['right']).reshape(-1)]

# ------------------------------------------------------------------ the log -> agents
L = load_log(a.log); log, role, ext, ids, ego_j, T = L['log'], L['role'], L['ext'], L['ids'], L['ego_j'], L['T']
k0 = int(a.start / 0.1); k1 = min(T, k0 + int(a.duration / 0.1)); hist0 = max(0, k0 - 50)
ego_future = log[k0:k1, ego_j, :2]; ego_future = ego_future[~np.isnan(ego_future[:, 0])]
ego_seg = nearest_segment(polys, *log[k0, ego_j, :2], heading=float(log[k0, ego_j, 2]))
assert ego_seg is not None, 'ego is not on a driving lane at --start'
ego_chain = chain_from(polys, ego_seg, 300.0, prefer_path=ego_future)
smp = SemanticMap(); smp.map_data = records
smp.semantic_lanes = {0: chain_points(polys, ego_chain)}; smp.semantic_lanes_infos = {0: lane_info_arrays(ego_chain)}
# every other lane chain near the ego's route, for closest-lane queries (their loader only needs semantic_lanes to exist)
near_route = np.where(np.min(np.linalg.norm(seg_centers[:, None, :] - ego_future[None, ::10, :], axis=-1), axis=1) < 60)[0]
for n, s in enumerate(near_route, start=1):
    if s in ego_chain: continue
    ch = chain_from(polys, int(s), 150.0); smp.semantic_lanes[n] = chain_points(polys, ch); smp.semantic_lanes_infos[n] = lane_info_arrays(ch)
pts_all = np.concatenate(list(smp.semantic_lanes.values())); smp.limits = [[pts_all[:, 0].min(), pts_all[:, 0].max()], [pts_all[:, 1].min(), pts_all[:, 1].max()]]
assert len(smp.semantic_lanes[0]) > 12, 'target lane too short'

def resample_002(arr_pos, arr_ang, arr_vel, flags):
    """0.1 s -> 0.02 s like MIND's loader (linear position/velocity, angle-wrapped)."""
    pos, ang, vel, fl = [], [], [], []
    for t in range(len(arr_pos)):
        if t == len(arr_pos) - 1: pos.append(arr_pos[t]); ang.append(arr_ang[t]); vel.append(arr_vel[t]); fl.append(flags[t]); continue
        for i in range(5):
            r = i / 5; pos.append(arr_pos[t] * (1 - r) + arr_pos[t + 1] * r)
            d = arr_ang[t + 1] - arr_ang[t]; d = math.atan2(math.sin(d), math.cos(d)); ang.append(math.atan2(math.sin(arr_ang[t] + d * r), math.cos(arr_ang[t] + d * r)))
            vel.append(arr_vel[t] * (1 - r) + arr_vel[t + 1] * r); fl.append(flags[t] * (1 - r) + flags[t + 1] * r > 0.5)
    return np.array(pos, np.float32), np.array(ang, np.float32), np.array(vel, np.float32), np.array(fl, bool)

agents = []
for j in range(L['N']):
    seg = log[hist0:k1, j]; ok = ~np.isnan(seg[:, 0])
    if ok.sum() < 5: continue
    pos = seg[:, :2].copy(); ang = seg[:, 2].copy(); vel = np.hypot(seg[:, 3], seg[:, 4])
    # nearest-neighbour fill of gaps (their loader does the same)
    idx = np.where(ok)[0]; fill = idx[np.clip(np.searchsorted(idx, np.arange(len(seg))), 0, len(idx) - 1)]
    pos, ang, vel = pos[fill], ang[fill], np.where(ok, vel, 0.0)
    p2, a2, v2, f2 = resample_002(pos, ang, vel, ok.astype(float))
    types = [ObjectType.VEHICLE] * len(p2)
    if j == ego_j:
        ag = MINDAgent(); v_tgt = float(np.nanmean(vel[ok])) if a.target_speed < 0 else a.target_speed
        ag.init('AV', types, 'av', [p2, a2, v2, f2], smp, AgentColor().ego_disable(), semantic_lane_id=0, target_velocity=max(2.0, v_tgt))
        ag.set_enable_timestep((k0 - hist0) * 0.1); ag.init_planner(a.config); ag.update_target_lane(smp, 0); agents.append(ag)
    else:
        ag = NonReactiveAgent(); ag.init(str(int(ids[j])), types, 'exo', [p2, a2, v2, f2], smp, AgentColor().exo()); agents.append(ag)
print(f'{len(agents)} agents ({sum(isinstance(x, MINDAgent) for x in agents)} MIND ego), target lane {len(smp.semantic_lanes[0])} pts, MIND takes over at log t={a.start:.0f}s, runs {a.duration:.0f}s', flush=True)

# ------------------------------------------------------------------ their simulation loop (simulator.run_sim), verbatim logic
sim_step, sim_time, frames = 0.02, 0.0, []; n_steps = int((k1 - hist0) * 0.1 / sim_step) - 1; t_wall = time.time(); plan_lat = []; plan_fail = 0
mind_ego = next(x for x in agents if isinstance(x, MINDAgent)); held = 0
def ego_ahead_of(x, ego):
    nr = min(x.rec_step + 1, x.max_step); p = x.traj_info[0][nr]; ang = float(x.traj_info[1][nr]); v = float(x.traj_info[2][nr])
    if not x.traj_info[3][nr]: return False
    c_, s_ = math.cos(ang), math.sin(ang); dx = (ego[0] - p[0]) * c_ + (ego[1] - p[1]) * s_; dy = -(ego[0] - p[0]) * s_ + (ego[1] - p[1]) * c_
    return 0 < dx < 5.0 + 1.0 * v and abs(dy) < 2.0
for step in range(n_steps):
    hold_now = set(); frame = {}; obs = [x.observe() for x in agents if (isinstance(x, NonReactiveAgent) and x.is_valid()) or isinstance(x, MINDAgent)]
    frame['agents'] = [x.observe_no_noise() for x in agents if (isinstance(x, NonReactiveAgent) and x.is_valid()) or isinstance(x, MINDAgent)]
    for x in agents:
        if isinstance(x, MINDAgent):
            x.check_enable(sim_time); rec, pl = x.check_trigger(sim_time)
            if rec: x.step()
            if pl:
                x.update_observation(obs)
                if x.is_enable:
                    t0 = time.time()
                    try: ok, res = x.plan()
                    except AssertionError as e:   # their scenario tree can end with no end node (every branch pruned/terminated);
                        ok, res = False, None     # their simulator stops there; we keep the last control for this 0.1 s and replan
                    plan_lat.append(time.time() - t0)
                    if not ok:
                        plan_fail += 1; print(f'plan skipped at sim {sim_time:.1f}s (no scenario-tree end node), keeping last control', flush=True)
                        if os.environ.get('MIND_DEBUG_FAIL'):
                            g = x.planner.scen_tree_gen; st = x.lcl_smp.ego_agent.state; tl = np.asarray(x.lcl_smp.target_lane)
                            d = np.linalg.norm(tl - st[:2], axis=1); print('ego state', st, 'tgt lane pts', len(tl), 'closest idx', int(d.argmin()), 'dist', float(d.min()))
                            for l in g.tree.get_leaf_nodes(): print('  leaf', l.key, 'depth', l.depth, 'branch', l.data.branch_flag, 'end', l.data.end_flag, 'term', l.data.terminate_flag, 'prob', None if l.data.data is None else float(l.data.data['SCEN_PROB']), 'cur_t/end_t', None if l.data.data is None else (l.data.data['CUR_T'], l.data.data['END_T']))
                            print('n nodes', len(g.tree.nodes) if hasattr(g.tree, 'nodes') else '?'); sys.exit(3)
                    else: frame['scen_tree'], frame['traj_tree'] = res[0], res[1]
        else:
            # time-shifted replay (same rule as dtpp_carla.py): the log is non-reactive, so a logged car whose next pose would
            # have the planner's ego right ahead in its own lane holds its progress on its logged path instead of ramming it
            if mind_ego.is_enable and ego_ahead_of(x, mind_ego.state): hold_now.add(id(x)); held += 1
            else: x.step()
        x.update_state(sim_step)
        if id(x) in hold_now: x.state[2] = 0.0
    frame['held'] = len(hold_now); frames.append(frame); sim_time += sim_step
    if step % 250 == 0 and plan_lat: print(f'  sim {sim_time:5.1f}s  ego {agents[[isinstance(x, MINDAgent) for x in agents].index(True)].state[2]*3.6:4.0f} km/h  plan {np.mean(plan_lat[-20:]):.2f}s  wall {time.time()-t_wall:.0f}s', flush=True)
print(f'simulated {sim_time:.1f}s in {time.time()-t_wall:.0f}s wall; mean plan {np.mean(plan_lat):.2f}s over {len(plan_lat)} plans; {plan_fail} plans skipped; followers held {held * sim_step:.1f} car-seconds', flush=True)

# ------------------------------------------------------------------ render with their drawing code + a CARLA map
def draw_map_carla(ax, center, R):
    for p in polys:
        c = p['center']
        if abs(c[0, 0] - center[0]) > R + 40 or abs(c[0, 1] - center[1]) > R + 40: continue
        ax.plot(c[:, 0], c[:, 1], 0 * c[:, 0] - 0.1, color='lightgrey', lw=0.6, ls=(0, (5, 10)))
        for b, name in ((p['left'], p['left_type']), (p['right'], p['right_type'])):
            clr = 'gold' if 'YELLOW' in name else 'white'; style = (0, (5, 10)) if 'DASH' in name and 'SOLID' not in name else 'solid'
            ax.plot(b[:, 0], b[:, 1], 0 * b[:, 0] - 0.1, color=clr, lw=1.0, ls=style)
ego_ag = agents[[isinstance(x, MINDAgent) for x in agents].index(True)]
Wn, Hn = 1000, 1000; writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), 50.0 / a.render_every, (Wn, Hn))
fig = plt.figure(figsize=(10, 10), dpi=100); ax = fig.add_subplot(111, projection='3d'); n_out = 0
for fi in range(0, len(frames), a.render_every):
    sc = tr = None
    for b in range(fi, -1, -1):
        if 'scen_tree' in frames[b]: sc, tr = frames[b]['scen_tree'], frames[b]['traj_tree']; break
    reset_ax(ax); ego_now = next((g for g in frames[fi]['agents'] if g.id == 'AV'), None); center = ego_now.state[:2] if ego_now is not None else np.zeros(2); R = a.view
    ax.set_xlim(center[0] - R, center[0] + R); ax.set_ylim(center[1] - R, center[1] + R); ax.set_zlim(0, 2 * R); ax.view_init(elev=90, azim=180 + math.degrees(ego_now.state[3]) if ego_now is not None else 0)
    draw_map_carla(ax, center, R); tl = smp.semantic_lanes[0]; ax.plot(tl[:, 0], tl[:, 1], 0 * tl[:, 0] + 0.05, color='mediumseagreen', lw=2, alpha=0.5)
    if sc is not None: draw_scen_trees(ax, sc)
    if tr is not None: draw_traj_trees(ax, tr)
    for g in frames[fi]['agents']: draw_agent(ax, g, vis_bbox=False)
    hist = {g.id: [g.state[:2]] for g in frames[fi]['agents']}
    for b in range(1, 100):
        if fi - b < 0: break
        for g in frames[fi - b]['agents']:
            if g.id in hist: hist[g.id].append(g.state[:2])
    for h in hist.values():
        h = h[::-1]
        if np.linalg.norm(h[0] - h[-1]) > 0.1: draw_traj(ax, np.array(h))
    t_sim = fi * sim_step; enabled = t_sim >= (k0 - hist0) * 0.1
    fig.suptitle(f'MIND on a CARLA log ({a.town})   t = {t_sim:5.1f} s   ego {ego_now.state[2]*3.6 if ego_now is not None else 0:4.0f} km/h   '
                 + ('MIND drives the ego' if enabled else 'ego replays the log (MIND warming up)') + (f'   {frames[fi]["held"]} follower(s) yielding' if frames[fi].get('held') else ''), fontsize=12, y=0.97)
    fig.text(0.5, 0.03, 'light blue bands: scenario tree = predicted futures of the other cars with their uncertainty, branching where the interaction modality splits.  '
             'Darker band: the ego trajectory tree (one branch per scenario). Green line: target lane. Purple: last 2 s of each car.', ha='center', fontsize=8.5, wrap=True)
    fig.canvas.draw(); fr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]; writer.write(np.ascontiguousarray(cv2.resize(fr, (Wn, Hn))[:, :, ::-1])); n_out += 1
writer.release(); print(f'=== {n_out} frames -> {a.out}', flush=True)
