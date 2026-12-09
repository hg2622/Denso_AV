"""CARLA OpenDRIVE -> lane-segment graph in the Argoverse-style right-handed frame (x, -y), shared by the contingency
planners' adapters. No torch, no planner imports; a built graph is cached to a pickle so a CARLA server is only needed
the first time a town is used.

Each segment (<= chunk_len m of one driving lane) is a dict:
  center (N,3) x,y,z   left (N,3)   right (N,3)   left_type / right_type  Argoverse mark-type names
  ptype 'VEHICLE'      is_int bool  pred/succ lists of segment indices   left_nb / right_nb segment index or None
"""
import math
import os
import pickle
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, '/home/all/carla_ws/carla/PythonAPI/carla')


def to_av(x, y, yaw_deg):
    """CARLA (left-handed, yaw deg) -> right-handed frame (heading rad)."""
    return x, -y, -math.radians(yaw_deg)


def marking_name(marking) -> str:
    import carla
    t, c = marking.type, marking.color
    yellow = c == carla.LaneMarkingColor.Yellow
    M = carla.LaneMarkingType
    if t == M.Broken: return 'DASHED_YELLOW' if yellow else 'DASHED_WHITE'
    if t == M.Solid: return 'SOLID_YELLOW' if yellow else 'SOLID_WHITE'
    if t == M.SolidSolid: return 'DOUBLE_SOLID_YELLOW' if yellow else 'DOUBLE_SOLID_WHITE'
    if t == M.BrokenBroken: return 'DOUBLE_DASH_YELLOW' if yellow else 'DOUBLE_DASH_WHITE'
    if t == M.BrokenSolid: return 'DASH_SOLID_YELLOW' if yellow else 'DASH_SOLID_WHITE'
    if t == M.SolidBroken: return 'SOLID_DASH_YELLOW' if yellow else 'SOLID_DASH_WHITE'
    if t == M.NONE: return 'NONE'
    return 'UNKNOWN'


CROSSABLE = {'DASH_SOLID_YELLOW', 'DASH_SOLID_WHITE', 'DASHED_WHITE', 'DASHED_YELLOW', 'DOUBLE_DASH_YELLOW', 'DOUBLE_DASH_WHITE'}
NOT_CROSSABLE = {'DOUBLE_SOLID_YELLOW', 'DOUBLE_SOLID_WHITE', 'SOLID_YELLOW', 'SOLID_WHITE', 'SOLID_DASH_WHITE', 'SOLID_DASH_YELLOW', 'SOLID_BLUE'}


def cross_class(name: str) -> int:
    """0 crossable, 1 not crossable, 2 unknown (MIND's encoding)."""
    return 0 if name in CROSSABLE else (1 if name in NOT_CROSSABLE else 2)


def build_graph(cmap, step: float = 2.0, chunk_len: float = 30.0) -> List[Dict]:
    import carla
    wps = cmap.generate_waypoints(step); lanes: Dict = {}
    for wp in wps:
        if wp.lane_type != carla.LaneType.Driving: continue
        lanes.setdefault((wp.road_id, wp.section_id, wp.lane_id), []).append(wp)
    polys: List[Dict] = []; key_to_chunks: Dict = {}
    for key, group in lanes.items():
        group.sort(key=lambda w: w.s if w.lane_id < 0 else -w.s)
        n_per = max(2, int(chunk_len / step))
        chunks = [group[i:i + n_per + 1] for i in range(0, max(1, len(group) - 1), n_per)]
        ids = []
        for c in chunks:
            if len(c) < 2: continue
            pts = np.array([to_av(w.transform.location.x, w.transform.location.y, w.transform.rotation.yaw) for w in c])
            z = np.array([w.transform.location.z for w in c]); center = np.stack([pts[:, 0], pts[:, 1], z], -1)
            h = pts[:, 2]; nx, ny = -np.sin(h), np.cos(h); hw = np.array([w.lane_width / 2 for w in c])
            left = center.copy(); left[:, 0] += nx * hw; left[:, 1] += ny * hw
            right = center.copy(); right[:, 0] -= nx * hw; right[:, 1] -= ny * hw
            polys.append(dict(center=center, left=left, right=right, left_type=marking_name(c[0].left_lane_marking), right_type=marking_name(c[0].right_lane_marking),
                              ptype='VEHICLE', is_int=bool(c[len(c) // 2].is_junction), pred=[], succ=[], left_nb=None, right_nb=None, key=key,
                              speed_limit=float(c[0].lane_width * 0 + 13.9), _wps=c)); ids.append(len(polys) - 1)
        key_to_chunks[key] = ids
    for key, ids in key_to_chunks.items():
        if not ids: continue
        for a, b in zip(ids[:-1], ids[1:]): polys[b]['pred'].append(a); polys[a]['succ'].append(b)
        last = polys[ids[-1]]['_wps'][-1]
        for nxt in last.next(step):
            nk = (nxt.road_id, nxt.section_id, nxt.lane_id)
            if key_to_chunks.get(nk) and nk != key:
                j = key_to_chunks[nk][0]; polys[ids[-1]]['succ'].append(j); polys[j]['pred'].append(ids[-1])
        for i in ids:
            mid = polys[i]['_wps'][len(polys[i]['_wps']) // 2]
            for side, nb in (('left_nb', mid.get_left_lane()), ('right_nb', mid.get_right_lane())):
                if nb is None or nb.lane_type != carla.LaneType.Driving or nb.lane_id * mid.lane_id < 0: continue
                nk = (nb.road_id, nb.section_id, nb.lane_id)
                if not key_to_chunks.get(nk): continue
                nl = to_av(nb.transform.location.x, nb.transform.location.y, 0)
                polys[i][side] = min(key_to_chunks[nk], key=lambda j: np.min(np.hypot(polys[j]['center'][:, 0] - nl[0], polys[j]['center'][:, 1] - nl[1])))
    for p in polys: p.pop('_wps', None)
    return polys


def load_or_build(town: str, cache_dir: str = '/home/all/carla_ws/contingency_driving/carla_adapters/map_cache', port: int = 2000) -> List[Dict]:
    os.makedirs(cache_dir, exist_ok=True); f = os.path.join(cache_dir, f'{town}.pkl')
    if os.path.exists(f):
        with open(f, 'rb') as fh: return pickle.load(fh)
    import carla
    xodr = f'/home/all/carla_ws/carla/CarlaUE4/Content/Carla/Maps/OpenDrive/{town}.xodr'
    if os.path.exists(xodr):            # offline: the client library parses OpenDRIVE itself, no server needed
        with open(xodr) as fh: cmap = carla.Map(town, fh.read())
    else:
        client = carla.Client('localhost', port); client.set_timeout(180.0); w = client.get_world()
        if town not in w.get_map().name: w = client.load_world(town)
        cmap = w.get_map()
    polys = build_graph(cmap)
    with open(f, 'wb') as fh: pickle.dump(polys, fh)
    return polys


def chain_from(polys: List[Dict], start: int, max_len: float = 250.0, prefer_path: np.ndarray = None) -> List[int]:
    """Follow successors from `start` for up to max_len metres. At a split, take the successor whose centre is closest to
    `prefer_path` (e.g. the ego's logged future) if given, else the straightest continuation."""
    seq = [start]; length = 0.0; cur = start
    while length < max_len:
        succ = [s for s in polys[cur]['succ'] if s not in seq]
        if not succ: break
        if len(succ) > 1:
            if prefer_path is not None and len(prefer_path):
                succ.sort(key=lambda s: np.min(np.linalg.norm(prefer_path[:, None, :] - polys[s]['center'][None, :, :2], axis=-1)))
            else:
                d0 = polys[cur]['center'][-1, :2] - polys[cur]['center'][-2, :2]
                succ.sort(key=lambda s: -np.dot(d0, polys[s]['center'][1, :2] - polys[s]['center'][0, :2]))
        cur = succ[0]; seq.append(cur); c = polys[cur]['center']; length += float(np.linalg.norm(np.diff(c[:, :2], axis=0), axis=1).sum())
    return seq


def chain_points(polys: List[Dict], seq: List[int]) -> np.ndarray:
    pts = [polys[seq[0]]['center'][:, :2]]
    for s in seq[1:]: pts.append(polys[s]['center'][1:, :2])
    pts = np.concatenate(pts, 0)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-2]); return pts[keep].astype(np.float32)


def nearest_segment(polys: List[Dict], x: float, y: float, heading: float = None, max_ang: float = math.radians(60)) -> int:
    best, bd = None, 1e9
    for i, p in enumerate(polys):
        c = p['center'][:, :2]; d = np.hypot(c[:, 0] - x, c[:, 1] - y); j = int(np.argmin(d))
        if heading is not None:
            k = min(j, len(c) - 2); v = c[k + 1] - c[k]; ang = math.atan2(v[1], v[0])
            if abs((ang - heading + math.pi) % (2 * math.pi) - math.pi) > max_ang: continue
        if d[j] < bd: bd, best = d[j], i
    return best
