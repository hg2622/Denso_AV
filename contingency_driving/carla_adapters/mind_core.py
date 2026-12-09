"""MIND map inputs from a CARLA lane graph (carla_map.py segments), shared by mind_carla.py (log replay) and mind_live.py.

MIND's scenario tree calls planners.mind.utils.update_lane_graph_from_argo(map_data, orig, rot) on lcl_smp.map_data; here
map_data is our list of segment records and the function is replaced by MindMap.update_lane_graph, which cuts the same
15 m / 10-node lane segments with the same per-node attributes (lane type one-hot, intersection flag, crossable-left/right
one-hots from the marking types, has-left/right-neighbour flags). Semantic lanes are chains of segments (chain_points).
"""
import math
import numpy as np
from shapely.geometry import LineString

from carla_map import cross_class, chain_from, chain_points


class MindMap:
    def __init__(self, polys, radius=120.0):
        self.polys, self.radius = polys, radius
        self.records = [self.seg_record(p) for p in polys]
        self.seg_centers = np.array([r['cl'].mean(0) for r in self.records])

    @staticmethod
    def seg_record(p):
        return dict(cl=p['center'][:, :2].astype(np.float64), lane_type=0, intersect=int(p['is_int']), cross_left=cross_class(p['left_type']),
                    cross_right=cross_class(p['right_type']), left=int(p['left_nb'] is not None), right=int(p['right_nb'] is not None))

    def update_lane_graph(self, map_data, orig, rot):
        """Same output as MIND's update_lane_graph_from_argo, from CARLA segments within self.radius of the ego."""
        node_ctrs, node_vecs, lane_type, intersect, cross_left, cross_right, left, right, lane_ctrs, lane_vecs = ([] for _ in range(10))
        NUM_SEG_POINTS, SEG_LENGTH = 10, 15.0
        near = np.where(np.linalg.norm(self.seg_centers - np.asarray(orig)[None], axis=1) < self.radius)[0]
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

    def lane_info_arrays(self, seq):
        """MIND's per-point info list for a semantic lane: [intersect(N), lane_type(N,3), cross_left(N,3), cross_right(N,3), left(N), right(N)]."""
        n_pts = []; recs = []
        for k, s in enumerate(seq):
            n = len(self.polys[s]['center']) - (0 if k == 0 else 1); n_pts.append(n); recs.append(self.records[s])
        def rep(fn): return np.concatenate([np.repeat(np.asarray(fn(r), np.float32)[None], n, 0) for r, n in zip(recs, n_pts)], 0)
        onehot = lambda i: np.eye(3, dtype=np.float32)[i]
        return [rep(lambda r: r['intersect']).reshape(-1), rep(lambda r: onehot(r['lane_type'])), rep(lambda r: onehot(r['cross_left'])), rep(lambda r: onehot(r['cross_right'])),
                rep(lambda r: r['left']).reshape(-1), rep(lambda r: r['right']).reshape(-1)]

    def semantic_map(self, SemanticMap, ego_chain, near_pts, near_dist=60.0):
        """Their SemanticMap with lane 0 = the ego's chain and one chain per other segment within near_dist of near_pts."""
        smp = SemanticMap(); smp.map_data = self.records
        smp.semantic_lanes = {0: chain_points(self.polys, ego_chain)}; smp.semantic_lanes_infos = {0: self.lane_info_arrays(ego_chain)}
        near = np.where(np.min(np.linalg.norm(self.seg_centers[:, None, :] - near_pts[None, ::5, :], axis=-1), axis=1) < near_dist)[0]
        for n, s in enumerate(near, start=1):
            if s in ego_chain: continue
            ch = chain_from(self.polys, int(s), 150.0); smp.semantic_lanes[n] = chain_points(self.polys, ch); smp.semantic_lanes_infos[n] = self.lane_info_arrays(ch)
        pts_all = np.concatenate(list(smp.semantic_lanes.values())); smp.limits = [[pts_all[:, 0].min(), pts_all[:, 0].max()], [pts_all[:, 1].min(), pts_all[:, 1].max()]]
        return smp
