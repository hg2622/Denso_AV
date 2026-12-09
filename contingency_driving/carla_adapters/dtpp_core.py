"""DTPP planner core on a CARLA lane graph, shared by dtpp_carla.py (log replay) and dtpp_live.py (live CARLA).

Theirs, unchanged: the released encoder/decoder (base_model.pth), the spline trajectory generator, the two-stage tree
(3 s branches, then 8 s), the learned scorer with ego-conditioned predictions, and the selection rule (TreePlanner.plan).
Ours: nuPlan's inputs rebuilt from CARLA: vector map (lanes 40x50x7, route lanes 10x50x3, crosswalks 5x30x3), agent
histories (20x21x11), ego history (21x7), and the candidate lane paths (OpenDRIVE successor search in place of the
nuPlan roadblock search, same Bezier + spline refinement and the same path cost).
"""
import math
import os
import random
import sys

import numpy as np
import torch
from shapely.geometry import LineString
from shapely.geometry.base import CAP_STYLE

HERE = os.path.dirname(os.path.abspath(__file__)); DTPP_DIR = os.path.abspath(os.path.join(HERE, '..', 'DTPP'))
if os.path.join(HERE, 'dtpp_shim') not in sys.path: sys.path.insert(0, os.path.join(HERE, 'dtpp_shim'))
if DTPP_DIR not in sys.path: sys.path.insert(1, DTPP_DIR)
from common_utils import WIDTH, MAX_LEN  # noqa: E402  (Pacifica constants their model files import)
from scenario_tree_prediction import Encoder, Decoder  # noqa: E402
from spline_planner import SplinePlanner  # noqa: E402
from path_planner import calc_spline_course  # noqa: E402
from bezier_path import calc_4points_bezier_path  # noqa: E402
from carla_map import nearest_segment  # noqa: E402

HORIZON, FIRST, N_EXPAND, N_MAX = 8, 3, 5, 30


def resample(poly, n):
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-6: return np.repeat(poly[:1], n, 0)
    t = np.linspace(0, s[-1], n); return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], 1)


def to_local(pts, pose):
    c, s_ = math.cos(-pose[2]), math.sin(-pose[2]); d = pts - pose[:2]; return np.stack([d[:, 0] * c - d[:, 1] * s_, d[:, 0] * s_ + d[:, 1] * c], -1)


def heading_of(pts):
    h = np.arctan2(np.diff(pts[:, 1]), np.diff(pts[:, 0])); return np.concatenate([h, h[-1:]])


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


class DTPP:
    def __init__(self, polys, device='cuda', target_speed=13.0, seed=0):
        self.polys = polys; self.seg_centers = np.array([p['center'][:, :2].mean(0) for p in polys]); self.target_speed = target_speed
        self.dev = torch.device(device if torch.cuda.is_available() else 'cpu'); random.seed(seed); torch.manual_seed(seed)
        ck = torch.load(os.path.join(DTPP_DIR, "base_model.pth"), map_location='cpu', weights_only=False)
        self.encoder = Encoder(); self.encoder.load_state_dict(ck['encoder']); self.encoder.to(self.dev).eval()
        self.decoder = Decoder(); self.decoder.load_state_dict(ck['decoder']); self.decoder.to(self.dev).eval()
        self.spline = SplinePlanner(FIRST, HORIZON)

    # ------------------------------------------------------------ features (nuPlan observation_adapter equivalents)
    def build_features(self, ego_pose, ego_hist, others, route_chain):
        """ego_pose: rear-axle (x, y, heading) now. ego_hist: (21, 5) rear-axle x, y, heading, vx_body, vy_body at 0.1 s ending now.
        others: list of (hist (21, 5) x, y, heading, vx, vy world, half_len, half_wid, type) with NaN where unseen."""
        polys, dev = self.polys, self.dev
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
        near = np.argsort(np.linalg.norm(self.seg_centers - ego_pose[None, :2], axis=1)); lanes = np.zeros((40, 50, 7), np.float32); n = 0
        for i in near:
            if n >= 40: break
            if np.linalg.norm(self.seg_centers[i] - ego_pose[:2]) > 80: break
            pts = to_local(resample(polys[i]['center'][:, :2], 50), ego_pose); lanes[n, :, :2] = pts; lanes[n, :, 2] = heading_of(pts); lanes[n, :, 6] = 1.0; n += 1
        route = np.zeros((10, 50, 3), np.float32); n = 0
        for i in route_chain:
            if n >= 10: break
            if np.linalg.norm(self.seg_centers[i] - ego_pose[:2]) > 80: continue
            pts = to_local(resample(polys[i]['center'][:, :2], 50), ego_pose); route[n, :, :2] = pts; route[n, :, 2] = heading_of(pts); n += 1
        cw = np.zeros((5, 30, 3), np.float32)
        t = lambda x: torch.as_tensor(x).float().unsqueeze(0).to(dev)
        return dict(ego_agent_past=t(ego), neighbor_agents_past=t(nb), map_lanes=t(lanes), map_crosswalks=t(cw), route_lanes=t(route))

    # ------------------------------------------------------------ candidate paths (their get_candidate_edges/paths + generate_paths + post_process)
    def candidate_paths(self, ego_pose, obstacles):
        polys = self.polys
        start = nearest_segment(polys, *ego_pose[:2], heading=float(ego_pose[2]))
        if start is None: start = nearest_segment(polys, *ego_pose[:2])     # no lane within 60 deg of the heading (e.g. inside a junction): nearest lane
        starts = [start]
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

    # ------------------------------------------------------------ tree policy planning (TreePlanner.plan logic kept intact)
    @torch.no_grad()
    def predict(self, enc_out, trajs, agent_states, timesteps):
        ego_trajs = torch.zeros((N_MAX, HORIZON * 10, 6), device=self.dev)
        for i, tr in enumerate(trajs): ego_trajs[i, :len(tr)] = tr[..., :6].float()
        agent_trajs, scores, _, _ = self.decoder(enc_out, ego_trajs.unsqueeze(0), agent_states, timesteps); return agent_trajs, scores

    def plan(self, feats, ego_v, ego_a, paths):
        state = torch.tensor([[0, 0, 0, ego_v, ego_a, 0, 0]], dtype=torch.float32, device=self.dev); tree = TrajTree(state, None, 0)
        with torch.no_grad(): enc_out = self.encoder(feats)
        agent_states = feats['neighbor_agents_past']; speed_limit = self.target_speed
        tree.expand_children(paths, FIRST, speed_limit, self.spline); leaves = TrajTree.get_children(tree)
        trajs = [lf.total_traj[1:] for lf in leaves]; _, scores = self.predict(enc_out, trajs, agent_states, FIRST * 10)
        idx = torch.topk(scores, min(N_EXPAND, len(leaves)))[1][0]; parent_scores = {}; pruned = []
        for i in idx:
            if i.item() < len(leaves): pruned.append(leaves[i]); parent_scores[leaves[i]] = scores[0, i].item()
        for lf in pruned: lf.expand_children(paths, HORIZON - FIRST, speed_limit, self.spline)
        leaves = TrajTree.get_children(pruned)
        if len(leaves) > N_MAX: leaves = random.sample(leaves, N_MAX)
        trajs = [lf.total_traj[1:] for lf in leaves]; agent_trajs, scores = self.predict(enc_out, trajs, agent_states, HORIZON * 10)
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
