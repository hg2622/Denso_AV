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

# ------------------------------------------------------------------ model (shared with dtpp_live.py)
from dtpp_core import DTPP, HORIZON, FIRST, N_EXPAND, N_MAX  # noqa: E402

# ------------------------------------------------------------------ data
polys = load_or_build(a.town); L = load_log(a.log); log, role, ext, ego_j, T = L['log'], L['role'], L['ext'], L['ego_j'], L['T']
k0 = int(a.start / 0.1); k1 = min(T, k0 + int(a.duration / 0.1))
ego_future = log[k0:k1, ego_j, :2]; ego_future = ego_future[~np.isnan(ego_future[:, 0])]
seg_centers = np.array([p['center'][:, :2].mean(0) for p in polys])
# route = the chain the logged ego actually followed; its segments become ROUTE_LANES and seed the candidate paths
route_chain = chain_from(polys, nearest_segment(polys, *log[k0, ego_j, :2], heading=float(log[k0, ego_j, 2])), 400.0, prefer_path=ego_future)

core = DTPP(polys, device=a.device, target_speed=a.target_speed); dev = core.dev; decoder = core.decoder
def build_features(k, ego_pose, ego_hist, others): return core.build_features(ego_pose, ego_hist, others, route_chain)
def candidate_paths(ego_pose, obstacles): return core.candidate_paths(ego_pose, obstacles)
def plan(feats, ego_v, ego_a, paths): return core.plan(feats, ego_v, ego_a, paths)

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
