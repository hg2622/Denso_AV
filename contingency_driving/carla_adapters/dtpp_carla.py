"""DTPP (NTU / NVIDIA, ICRA'24: differentiable joint conditional prediction + cost evaluation for tree policy planning)
driving the ego through a CARLA log.

Theirs, unchanged: the released encoder/decoder (base_model.pth), the two-stage trajectory tree (3 s then 8 s, spline
speed profiles along candidate paths), the learned scorer that ranks branches with ego-conditioned predictions of the
10 nearest agents, and the branch selection rule.
Ours: every input the nuPlan devkit used to provide, built from CARLA instead: the vector map (lanes 40x50x7 with a
traffic-light one-hot, route lanes 10x50x3, crosswalks 5x30x3), the agent histories (20 x 21 steps x 11), the ego history
(21 x 7), and the candidate lane paths (OpenDRIVE successor search instead of nuPlan roadblocks). The ego follows its
own best trajectory (perfect tracking, as in nuPlan's open-loop controller); the other cars replay the log.

    ~/miniconda3/envs/dtpp/bin/python contingency_driving/carla_adapters/dtpp_carla.py --log selected_runs/rift/rift5.npz --town Town05
        --start 5 --duration 25 --out selected_runs/contingency/dtpp_rift5.mp4
"""
import argparse, math, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); DTPP = os.path.abspath(os.path.join(HERE, '..', 'DTPP'))
sys.path.insert(0, os.path.join(HERE, 'dtpp_shim')); sys.path.insert(1, DTPP); sys.path.insert(0, HERE)
import numpy as np, torch, cv2
from scipy.signal import savgol_filter
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import CAP_STYLE
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.patches import Polygon as MplPoly
from common_utils import LENGTH, WIDTH, MAX_LEN, REAR_LENGTH, CAR_LENGTH
from scenario_tree_prediction import Encoder, Decoder
from spline_planner import SplinePlanner
from path_planner import calc_spline_course
from bezier_path import calc_4points_bezier_path
from carla_map import load_or_build, chain_from, nearest_segment
from carla_log import load_log

ap = argparse.ArgumentParser(); ap.add_argument('--log', required=True); ap.add_argument('--town', default='Town05'); ap.add_argument('--out', required=True)
ap.add_argument('--start', type=float, default=5.0); ap.add_argument('--duration', type=float, default=25.0); ap.add_argument('--view', type=float, default=40)
ap.add_argument('--target-speed', type=float, default=13.0); ap.add_argument('--device', default='cuda'); ap.add_argument('--closed-loop', type=int, default=1, help='1: ego follows its plan; 0: ego replays the log'); ap.add_argument('--debug', type=int, default=0)
a = ap.parse_args(); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); random.seed(0); torch.manual_seed(0)
dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')

# ------------------------------------------------------------------ model
ck = torch.load(os.path.join(DTPP, 'base_model.pth'), map_location='cpu', weights_only=False)
encoder = Encoder(); encoder.load_state_dict(ck['encoder']); encoder.to(dev).eval()
decoder = Decoder(); decoder.load_state_dict(ck['decoder']); decoder.to(dev).eval()
HORIZON, FIRST, N_EXPAND, N_MAX = 8, 3, 5, 30
spline = SplinePlanner(FIRST, HORIZON)

# ------------------------------------------------------------------ data
polys = load_or_build(a.town); L = load_log(a.log); log, role, ext, ego_j, T = L['log'], L['role'], L['ext'], L['ego_j'], L['T']
k0 = int(a.start / 0.1); k1 = min(T, k0 + int(a.duration / 0.1))
ego_future = log[k0:k1, ego_j, :2]; ego_future = ego_future[~np.isnan(ego_future[:, 0])]
seg_centers = np.array([p['center'][:, :2].mean(0) for p in polys])
# route = the chain the logged ego actually followed; its segments become ROUTE_LANES and seed the candidate paths
route_chain = chain_from(polys, nearest_segment(polys, *log[k0, ego_j, :2], heading=float(log[k0, ego_j, 2])), 400.0, prefer_path=ego_future)

def resample(poly, n):
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-6: return np.repeat(poly[:1], n, 0)
    t = np.linspace(0, s[-1], n); return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], 1)

def to_local(pts, pose):
    c, s_ = math.cos(-pose[2]), math.sin(-pose[2]); d = pts - pose[:2]; return np.stack([d[:, 0] * c - d[:, 1] * s_, d[:, 0] * s_ + d[:, 1] * c], -1)

def heading_of(pts):
    h = np.arctan2(np.diff(pts[:, 1]), np.diff(pts[:, 0])); return np.concatenate([h, h[-1:]])

def build_features(k, ego_pose, ego_hist, others):
    """ego_pose: rear-axle (x, y, heading) now. ego_hist: (21, 5) rear-axle x, y, heading, vx_body, vy_body at 0.1 s ending now.
    others: list of (hist (21, 5) x, y, heading, vx, vy world, half_len, half_wid, type) with NaN where unseen."""
    ego = np.zeros((21, 7), np.float32)
    loc = to_local(ego_hist[:, :2], ego_pose); ego[:, 0:2] = loc; ego[:, 2] = (ego_hist[:, 2] - ego_pose[2] + np.pi) % (2 * np.pi) - np.pi
    ego[:, 3] = ego_hist[:, 3]; ego[:, 4] = ego_hist[:, 4]; ego[1:, 5] = np.diff(ego_hist[:, 3]) / 0.1; ego[1:, 6] = np.diff(ego_hist[:, 4]) / 0.1
    nb = np.zeros((20, 21, 11), np.float32); cands = []
    for h, hl, hw, typ in others:
        if np.isnan(h[-1, 0]): continue
        loc = to_local(np.nan_to_num(h[:, :2]), ego_pose)
        if loc[-1, 0] < -6.0: continue
        cands.append((np.hypot(*loc[-1]), h, hl, hw, typ))
    cands.sort(key=lambda c: c[0])
    for i, (_, h, hl, hw, typ) in enumerate(cands[:20]):
        ok = ~np.isnan(h[:, 0]); hh = np.nan_to_num(h); loc = to_local(hh[:, :2], ego_pose)
        c, s_ = math.cos(ego_pose[2]), math.sin(ego_pose[2]); vx = hh[:, 3] * c + hh[:, 4] * s_; vy = hh[:, 4] * c - hh[:, 3] * s_
        head = (hh[:, 2] - ego_pose[2] + np.pi) % (2 * np.pi) - np.pi; yaw_rate = np.concatenate([[0], np.diff(np.unwrap(hh[:, 2])) / 0.1])
        feat = np.stack([loc[:, 0], loc[:, 1], head, vx, vy, yaw_rate, np.full(21, 2 * hl), np.full(21, 2 * hw)], 1) * ok[:, None]
        nb[i, :, :8] = feat; nb[i, :, 8:] = [1, 0, 0] if typ == 'vehicle' else ([0, 1, 0] if typ == 'pedestrian' else [0, 0, 1])
    # lanes within 80 m, 50 points each, heading + traffic light one-hot (unknown), nearest 40
    near = np.argsort(np.linalg.norm(seg_centers - ego_pose[None, :2], axis=1)); lanes = np.zeros((40, 50, 7), np.float32); n = 0
    for i in near:
        if n >= 40: break
        if np.linalg.norm(seg_centers[i] - ego_pose[:2]) > 80: break
        pts = to_local(resample(polys[i]['center'][:, :2], 50), ego_pose); lanes[n, :, :2] = pts; lanes[n, :, 2] = heading_of(pts); lanes[n, :, 6] = 1.0; n += 1
    route = np.zeros((10, 50, 3), np.float32); n = 0
    for i in route_chain:
        if n >= 10: break
        if np.linalg.norm(seg_centers[i] - ego_pose[:2]) > 80: continue
        pts = to_local(resample(polys[i]['center'][:, :2], 50), ego_pose); route[n, :, :2] = pts; route[n, :, 2] = heading_of(pts); n += 1
    cw = np.zeros((5, 30, 3), np.float32)
    t = lambda x: torch.as_tensor(x).float().unsqueeze(0).to(dev)
    return dict(ego_agent_past=t(ego), neighbor_agents_past=t(nb), map_lanes=t(lanes), map_crosswalks=t(cw), route_lanes=t(route))

# ------------------------------------------------------------------ their tree planner, with CARLA paths (TreePlanner.plan logic kept intact)
class TrajTree:
    def __init__(self, traj, parent, depth):
        self.traj = traj; self.state = traj[-1, :5]; self.children = []; self.parent = parent; self.depth = depth
        self.total_traj = torch.cat((parent.total_traj, traj), 0) if parent is not None else traj
    def expand_children(self, paths, horizon, speed_limit, planner):
        trajs = planner.gen_trajectories(self.state, horizon, paths, speed_limit, self.parent is None)
        self.children += [TrajTree(tr, self, self.depth + 1) for tr in trajs]
    @staticmethod
    def get_children(obj):
        if isinstance(obj, list): return [c for o in obj for c in o.children]
        return obj.children

def candidate_paths(ego_pose, obstacles):
    """CARLA replacement for get_candidate_edges + get_candidate_paths + generate_paths + post_process."""
    start = nearest_segment(polys, *ego_pose[:2], heading=float(ego_pose[2])); starts = [start]
    for nb_key in ('left_nb', 'right_nb'):
        j = polys[start][nb_key]
        if j is not None and np.min(np.linalg.norm(polys[j]['center'][:, :2] - ego_pose[:2], axis=1)) < 4.0: starts.append(j)
    routes = []
    def dfs(seq, length):
        last = polys[seq[-1]]; succ = [s for s in last['succ'] if s not in seq]
        if length >= MAX_LEN or not succ: routes.append(seq); return
        for s in succ: dfs(seq + [s], length + float(np.linalg.norm(np.diff(polys[s]['center'][:, :2], axis=0), axis=1).sum()))
    for s0 in starts: dfs([s0], 0.0)
    cands = []
    for seq in routes:
        pl = np.concatenate([polys[seq[0]]['center'][:, :2]] + [polys[s]['center'][1:, :2] for s in seq[1:]])
        pl = resample(pl, max(3, int(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum() / 0.25)))   # 0.25 m spacing, as nuPlan baselines
        d = np.linalg.norm(pl - ego_pose[:2], axis=1); pl = pl[d.argmin():]
        if len(pl) < 3: continue
        cands.append((len(pl) * 0.25, float(d.min()), np.column_stack([pl, heading_of(pl)])))
    max_len = max(v[0] for v in cands); acc = MAX_LEN / 2 if max_len > MAX_LEN / 2 else max_len
    cands = [v for v in cands if v[0] >= acc]
    new_paths, dists = [], []
    for (plen, dist, pp) in cands:
        n = len(pp); idx = np.array([5, 10, 15, 20]) * 4 if n > 81 else (np.array([5, 10, 15]) * 4 if n > 61 else (np.array([5, 10]) * 4 if n > 41 else ([20] if n > 21 else [1])))
        for j, st_ in enumerate(pp[idx].tolist()):
            first = calc_4points_bezier_path(ego_pose[0], ego_pose[1], ego_pose[2], st_[0], st_[1], st_[2], 3, idx[j])[0]
            new_paths.append(np.concatenate([first, pp[idx[j] + 1:, :2]], 0)); dists.append(dist)
    scored = {}
    for path, dist in zip(new_paths, dists):
        dx, dy = np.gradient(path[:100, 0]), np.gradient(path[:100, 1]); curv = np.max(np.abs(dx * np.gradient(dy) - np.gradient(dx) * dy) / (dx ** 2 + dy ** 2 + 1e-9) ** 1.5)
        hit = int(any(LineString(path[0:100:10]).buffer(WIDTH / 2, cap_style=CAP_STYLE.square).intersects(o) for o in obstacles)) if len(path) > 20 else 0
        scored[10 * hit + 1 * dist + 0.1 * curv] = path
    out = []
    for cost in sorted(scored)[:3]:
        p = to_local(scored[cost], ego_pose); i = np.arange(0, len(p), 10); rx, ry, ryaw, rk = calc_spline_course(p[i, 0], p[i, 1])
        out.append(np.stack([rx, ry, ryaw, rk], 1)[:MAX_LEN * 10])
    return out

@torch.no_grad()
def predict(enc_out, trajs, agent_states, timesteps):
    ego_trajs = torch.zeros((N_MAX, HORIZON * 10, 6), device=dev)
    for i, tr in enumerate(trajs): ego_trajs[i, :len(tr)] = tr[..., :6].float()
    agent_trajs, scores, _, _ = decoder(enc_out, ego_trajs.unsqueeze(0), agent_states, timesteps); return agent_trajs, scores

def plan(feats, ego_v, ego_a, paths):
    state = torch.tensor([[0, 0, 0, ego_v, ego_a, 0, 0]], dtype=torch.float32, device=dev); tree = TrajTree(state, None, 0)
    with torch.no_grad(): enc_out = encoder(feats)
    agent_states = feats['neighbor_agents_past']; speed_limit = a.target_speed
    tree.expand_children(paths, FIRST, speed_limit, spline); leaves = TrajTree.get_children(tree)
    trajs = [lf.total_traj[1:] for lf in leaves]; _, scores = predict(enc_out, trajs, agent_states, FIRST * 10)
    idx = torch.topk(scores, min(N_EXPAND, len(leaves)))[1][0]; parent_scores = {}; pruned = []
    for i in idx:
        if i.item() < len(leaves): pruned.append(leaves[i]); parent_scores[leaves[i]] = scores[0, i].item()
    for lf in pruned: lf.expand_children(paths, HORIZON - FIRST, speed_limit, spline)
    leaves = TrajTree.get_children(pruned)
    if len(leaves) > N_MAX: leaves = random.sample(leaves, N_MAX)
    trajs = [lf.total_traj[1:] for lf in leaves]; agent_trajs, scores = predict(enc_out, trajs, agent_states, HORIZON * 10)
    child_scores = {}
    for i, lf in enumerate(leaves): child_scores.setdefault(lf.parent, []).append(scores[0, i].item())
    best_parent, best_child, best = None, None, -np.inf
    for p in parent_scores:
        if p not in child_scores: continue
        s = parent_scores[p] + max(child_scores[p])
        if s > best: best, best_parent, best_child = s, p, int(np.argmax(child_scores[p]))
    best_leaf = best_parent.children[best_child]; bi = leaves.index(best_leaf) if best_leaf in leaves else int(torch.argmax(scores[0, :len(leaves)]))
    return dict(best=best_leaf.total_traj[1:].cpu().numpy(), leaves=[lf.total_traj[1:, :3].cpu().numpy() for lf in leaves], scores=scores[0, :len(leaves)].cpu().numpy(),
                first_stage=[lf.total_traj[1:, :3].cpu().numpy() for lf in pruned], agents_pred=agent_trajs[0, bi].cpu().numpy(), best_score=best)

# ------------------------------------------------------------------ closed loop on the log
rear = lambda p: np.array([p[0] - math.cos(p[2]) * (CAR_LENGTH / 2 - REAR_LENGTH), p[1] - math.sin(p[2]) * (CAR_LENGTH / 2 - REAR_LENGTH), p[2]])   # centre -> rear axle
ego_states = []     # rear-axle (x, y, heading, v_body_x, v_body_y) history at 0.1 s, seeded from the log
for k in range(k0 - 20, k0 + 1):
    p = log[k, ego_j]; r = rear(p[:3]); vb = (p[3] * math.cos(p[2]) + p[4] * math.sin(p[2]), p[4] * math.cos(p[2]) - p[3] * math.sin(p[2])); ego_states.append([r[0], r[1], r[2], vb[0], vb[1], (vb[0] - ego_states[-1][3]) / 0.1 if ego_states else 0.0])
lane_lines = [(p['center'][:, :2], p['left'][:, :2], p['right'][:, :2]) for p in polys]
Wn, Hn = 1100, 1100; writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (Wn, Hn)); fig = plt.figure(figsize=(11, 11), dpi=100)
lat = []; n = 0; collisions = 0; t_wall = time.time()
def box_poly(x, y, h, hl, hw):
    c, s_ = math.cos(h), math.sin(h); return np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]]) @ np.array([[c, s_], [-s_, c]]) + [x, y]
# Time-shifted replay: the log is non-reactive, so when the planner's ego drives slower than the logged ego, the cars that
# were behind it in the log would drive straight through it. A logged car whose NEXT logged pose has the ego right ahead
# of it in its own lane (within one second of headway) holds its progress along its logged path instead (an IDM-style
# yield); everything else replays the log unchanged. `played` is what the cars actually did in this run.
played = np.full_like(log, np.nan); played[:k0 + 1] = log[:k0 + 1]; ri = np.full(L['N'], k0, int); held = 0
def advance_replay(k, ego_c):
    global held
    for j in range(L['N']):
        if j == ego_j: continue
        nr = min(ri[j] + 1, T - 1); p = log[nr, j]
        if np.isnan(p[0]) or np.isnan(played[k, j, 0]): ri[j] = nr; played[k + 1, j] = p; continue
        c_, s2 = math.cos(p[2]), math.sin(p[2]); dx = (ego_c[0] - p[0]) * c_ + (ego_c[1] - p[1]) * s2; dy = -(ego_c[0] - p[0]) * s2 + (ego_c[1] - p[1]) * c_
        if 0 < dx < CAR_LENGTH + 1.0 * math.hypot(p[3], p[4]) and abs(dy) < 2.0:
            q = played[k, j].copy(); q[3:5] = 0.0; played[k + 1, j] = q; held += 1
        else: ri[j] = nr; played[k + 1, j] = p
for k in range(k0, k1):
    es = np.array(ego_states[-21:])[:, :5]; ego_pose = es[-1, :3]; acc = ego_states[-1][5]
    others = [(played[k - 20:k + 1, j], ext[j, 0], ext[j, 1], 'vehicle') for j in range(L['N']) if j != ego_j]
    obstacles = [Polygon(box_poly(*played[k, j, :3], ext[j, 0], ext[j, 1])) for j in range(L['N']) if j != ego_j and not np.isnan(played[k, j, 0]) and np.hypot(played[k, j, 3], played[k, j, 4]) < 0.1]
    feats = build_features(k, ego_pose, es, others)
    t0 = time.time(); paths = candidate_paths(ego_pose, obstacles)
    res = plan(feats, float(es[-1, 3]), float(acc), paths); lat.append(time.time() - t0)
    if a.debug:
        nbp = feats['neighbor_agents_past'][0, :10, -1].cpu().numpy(); nbv = nbp[np.abs(nbp).sum(1) > 0]
        ahead = nbv[(nbv[:, 0] > 0) & (np.abs(nbv[:, 1]) < 2.0)]
        lead = ahead[np.argmin(ahead[:, 0])] if len(ahead) else None
        agp = torch.as_tensor(res['agents_pred'][None]).to(dev); bt = torch.as_tensor(res['best'][None]).float().to(dev)
        cf = decoder.scorer.calculate_collision(bt, agp, feats['neighbor_agents_past'][:, :10, -1], 80).item()
        # actual future of the lead in the ego frame vs the chosen branch
        msg = f"t={k*0.1:.1f} v={es[-1,3]*3.6:.0f}km/h best_end_v~{np.hypot(*np.diff(res['best'][-2:, :2], axis=0)[0])/0.1*3.6:.0f}km/h  score {res['best_score']:.2f} coll_feat {cf:.3f}  n_nb {len(nbv)}"
        if lead is not None:
            li = int(np.where((nbp == lead).all(1))[0][0]); pr = res['agents_pred'][li][:, :2]
            msg += f" | lead at x={lead[0]:.1f} y={lead[1]:.1f} vx={lead[3]*3.6:.0f}km/h  pred lead x@3s={pr[29,0]:.1f} x@8s={pr[79,0]:.1f}  ego x@3s={res['best'][29,0]:.1f} x@8s={res['best'][79,0]:.1f}"
        print(msg, flush=True)
    # advance the ego along its plan (0.1 s), perfect tracking
    c, s_ = math.cos(ego_pose[2]), math.sin(ego_pose[2]); nxt = res['best'][0]
    if a.closed_loop:
        wx, wy, wh = ego_pose[0] + nxt[0] * c - nxt[1] * s_, ego_pose[1] + nxt[0] * s_ + nxt[1] * c, ego_pose[2] + nxt[2]
        # speed/acceleration come from the plan's own profile (columns v, a), as nuPlan's tracker follows the planned
        # velocity; a finite difference of the first 0.1 s cannot see the C2-continuous speed profile change
        ego_states.append([wx, wy, wh, float(nxt[3]), 0.0, float(nxt[4])])
    else:
        p = log[k + 1, ego_j]; r = rear(p[:3]); v = math.hypot(p[3], p[4]); ego_states.append([r[0], r[1], r[2], v, 0.0, (v - ego_states[-1][3]) / 0.1])
    ego_c = np.array([ego_states[-1][0] + math.cos(ego_states[-1][2]) * (CAR_LENGTH / 2 - REAR_LENGTH), ego_states[-1][1] + math.sin(ego_states[-1][2]) * (CAR_LENGTH / 2 - REAR_LENGTH)])
    ego_poly = Polygon(box_poly(ego_c[0], ego_c[1], ego_states[-1][2], CAR_LENGTH / 2, WIDTH / 2)); advance_replay(k, ego_c)
    collisions += int(any(Polygon(box_poly(*played[k + 1, j, :3], ext[j, 0], ext[j, 1])).intersects(ego_poly) for j in range(L['N']) if j != ego_j and not np.isnan(played[k + 1, j, 0])))
    # ---- render (ego frame -> world)
    fig.clf(); ax = fig.add_axes([0, 0, 1, 1]); ax.set_facecolor('#f4f4f2'); V = a.view; ex, ey = ego_pose[:2]
    for cl, l, r in lane_lines:
        if abs(cl[0, 0] - ex) > V + 40 or abs(cl[0, 1] - ey) > V + 40: continue
        ax.plot(cl[:, 0], cl[:, 1], color='#d0d0d0', lw=0.6); ax.plot(l[:, 0], l[:, 1], color='#b8b8b8', lw=0.5); ax.plot(r[:, 0], r[:, 1], color='#b8b8b8', lw=0.5)
    for i in route_chain:
        cl = polys[i]['center'][:, :2]; ax.plot(cl[:, 0], cl[:, 1], color='#2ca02c', lw=2.5, alpha=0.25)
    W = lambda pts: np.stack([ex + pts[:, 0] * c - pts[:, 1] * s_, ey + pts[:, 0] * s_ + pts[:, 1] * c], 1)
    for p in paths: w = W(p[:, :2]); ax.plot(w[:, 0], w[:, 1], color='#999', lw=0.8, ls='--')
    sc = res['scores']; lo, hi = float(sc.min()), float(sc.max()); cmap = plt.get_cmap('viridis')
    for tr, s in zip(res['leaves'], sc): w = W(tr[:, :2]); ax.plot(w[:, 0], w[:, 1], color=cmap((s - lo) / max(1e-6, hi - lo)), lw=1.2, alpha=0.8)
    for tr in res['first_stage']: w = W(tr[:, :2]); ax.plot(w[:, 0], w[:, 1], color='k', lw=1.0, alpha=0.5)
    w = W(res['best'][:, :2]); ax.plot(w[:, 0], w[:, 1], color='#d62728', lw=3.0, zorder=6)
    for tr, s in zip(res['leaves'], sc): w = W(tr[-1:, :2]); ax.plot(w[:, 0], w[:, 1], 'o', color=cmap((s - lo) / max(1e-6, hi - lo)), ms=5, mec='k', mew=0.4, zorder=6)
    nb = feats['neighbor_agents_past'][0, :, -1].cpu().numpy()
    for i in range(min(10, len(res['agents_pred']))):
        if abs(nb[i]).sum() == 0: continue
        # DTPP regresses each 0.1 s step independently, so its raw predictions carry ~0.3 m step noise; smoothed for display only
        pr = res['agents_pred'][i][:, :2]; pr = savgol_filter(pr, 15, 2, axis=0) if len(pr) >= 15 else pr
        w = W(pr); ax.plot(w[:, 0], w[:, 1], color='#ff7f0e', lw=1.8, ls='--', zorder=5); ax.plot(w[-1, 0], w[-1, 1], 's', color='#ff7f0e', ms=5, mec='k', mew=0.4, zorder=6)
    ax.add_patch(MplPoly(box_poly(ego_c[0], ego_c[1], ego_states[-1][2], CAR_LENGTH / 2, WIDTH / 2), closed=True, fc='#d62728', ec='k', lw=0.8, zorder=7))
    for j in range(L['N']):
        if j == ego_j or np.isnan(played[k, j, 0]): continue
        ax.add_patch(MplPoly(box_poly(*played[k, j, :3], ext[j, 0], ext[j, 1]), closed=True, fc='#ff7f0e' if role[min(ri[j], T - 1), j] == 2 else '#1f77b4', ec='k', lw=0.6, zorder=6))
        g = log[ri[j] + 1:ri[j] + 81, j, :2]; g = g[~np.isnan(g[:, 0])]
        if len(g) and np.hypot(*(played[k, j, :2] - ego_pose[:2])) < 90: ax.plot(g[:, 0], g[:, 1], color='#2ca02c', lw=1.2, alpha=0.8)
    ax.set_xlim(ex - V, ex + V); ax.set_ylim(ey - V, ey + V); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.01, 0.985, f'DTPP on a CARLA log ({a.town})   t = {k * 0.1:5.1f} s   ego {es[-1, 3] * 3.6:4.0f} km/h   {len(res["leaves"])} branches scored   plan {np.mean(lat[-10:]):.2f} s   ego collisions {collisions}   followers yielding {held}', transform=ax.transAxes, va='top', fontsize=10.5, bbox=dict(fc='white', ec='none', alpha=0.85))
    ax.text(0.01, 0.955, 'grey dashed = candidate lane paths   thin coloured = trajectory tree, colour = learned score (yellow high)   black = first-stage branches kept   red thick = chosen   orange dashed = predictions of the 10 nearest cars CONDITIONED on the chosen branch (display-smoothed)   green = their logged path   dots = 8 s endpoints   orange cars = RIFT policy   (log replay; a car whose logged path runs into the ego from behind waits)', transform=ax.transAxes, va='top', fontsize=8.6, bbox=dict(fc='white', ec='none', alpha=0.85))
    fig.canvas.draw(); fr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]; writer.write(np.ascontiguousarray(cv2.resize(fr, (Wn, Hn))[:, :, ::-1])); n += 1
    if n % 50 == 0: print(f'  t={k * 0.1:.1f}s  plan {np.mean(lat):.2f}s  ego {es[-1, 3] * 3.6:.0f} km/h  collisions {collisions}  wall {time.time() - t_wall:.0f}s', flush=True)
writer.release(); print(f'=== {n} frames -> {a.out}; mean plan {np.mean(lat):.2f}s; ego collisions {collisions}; follower hold steps {held}', flush=True)
