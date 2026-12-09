"""DTPP driving the ego LIVE in CARLA (physics on, Traffic-Manager cars react), recorded from a top-down camera.

    bash carla_server.sh   (terminal 1)
    ~/miniconda3/envs/dtpp/bin/python contingency_driving/carla_adapters/dtpp_live.py --town Town05 --duration 40
        --record selected_runs/contingency/dtpp_live_town05.mp4

Each 0.1 s tick: the last 2.1 s of every car (from CARLA) -> DTPP features; OpenDRIVE candidate paths; their two-stage
tree + learned scorer (dtpp_core.py) -> best 8 s branch; the ego is commanded the velocity that reaches the branch's
pose 0.1 s ahead at the branch's own speed. Drawn in the world: candidate paths (grey), every scored branch (dark->bright
by learned score), the chosen branch (red), the 10 nearest cars' futures predicted CONDITIONED on the chosen branch
(orange, raw model output), each with its 8 s endpoint.
"""
import argparse, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from shapely.geometry import Polygon
from carla_map import load_or_build, chain_from, nearest_segment, chain_points
from live_common import LiveWorld
from dtpp_core import DTPP
from common_utils import WIDTH, REAR_LENGTH, CAR_LENGTH

ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=2000); ap.add_argument('--town', default='Town05'); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--npcs', type=int, default=14); ap.add_argument('--duration', type=float, default=40.0); ap.add_argument('--warmup', type=float, default=5.0); ap.add_argument('--debug', type=int, default=0)
ap.add_argument('--target-speed', type=float, default=13.0); ap.add_argument('--weather', default='clear_noon'); ap.add_argument('--record', default='selected_runs/contingency/dtpp_live_town05.mp4')
ap.add_argument('--cam-height', type=float, default=52.0); ap.add_argument('--replan', type=int, default=1, help='ticks between plans')
a = ap.parse_args(); os.makedirs(os.path.dirname(os.path.abspath(a.record)), exist_ok=True)

polys = load_or_build(a.town); W = LiveWorld(polys, port=a.port, town=a.town, seed=a.seed, weather=a.weather, npcs=a.npcs, record=a.record, cam_height=a.cam_height)
core = DTPP(polys, target_speed=a.target_speed, seed=a.seed); DT = W.dt
OFF = CAR_LENGTH / 2 - REAR_LENGTH     # DTPP plans from the rear axle of a Pacifica; the CARLA car is tracked at its centre
def rear(p): return np.array([p[0] - math.cos(p[2]) * OFF, p[1] - math.sin(p[2]) * OFF, p[2]])
def box_poly(x, y, h, hl, hw):
    c, s_ = math.cos(h), math.sin(h); return np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]]) @ np.array([[c, s_], [-s_, c]]) + [x, y]
def viridis_dark(u):   # emissive-safe viridis-like ramp (dark purple -> dim yellow); debug primitives bloom, so values stay < 40
    u = float(min(1.0, max(0.0, u))); return (int(14 + 44 * u), int(5 + 40 * u), int(34 * (1 - u)))

# ---- warm-up: drive along the lane so the history buffers (21 steps) are full and the car is rolling
pose, _, _ = W.ego_state(); seg0 = nearest_segment(polys, pose[0], pose[1], heading=float(pose[2]))
chain = chain_from(polys, seg0, 500.0); chain_pts = chain_points(polys, chain)
n_warm = int(a.warmup / DT)
for i in range(n_warm):
    W.follow_chain(chain_pts, min(a.target_speed * 0.9, 1.0 + 4.0 * i * DT)); W.tick(); W.write_frame([f'DTPP live in CARLA ({a.town})   t = {W.sim_t:5.1f} s   warm-up'])
print('warm-up done, DTPP takes over', flush=True)

# ---- closed loop
lat = []; n_plans = 0; t_wall = time.time(); n_total = int(a.duration / DT); res = None; last_fail = ''
try:
    for i in range(n_total):
        eh = W.hist_array(W.ego, 21)                                   # centre x, y, heading, vx, vy (world, right-handed)
        ok = ~np.isnan(eh[:, 0]); eh = np.where(ok[:, None], eh, eh[ok][0][None])
        es = np.zeros((21, 5)); r = np.array([rear(p) for p in eh[:, :3]]); es[:, :3] = r
        es[:, 3] = eh[:, 3] * np.cos(eh[:, 2]) + eh[:, 4] * np.sin(eh[:, 2]); es[:, 4] = eh[:, 4] * np.cos(eh[:, 2]) - eh[:, 3] * np.sin(eh[:, 2])
        ego_pose = es[-1, :3]; v_now = float(es[-1, 3])
        # acceleration = the one the previous plan commanded for this instant (nuPlan's closed loop reports the tracker's,
        # not a finite difference): the spline profiles start from (v, a), and a measured a stays ~0 because one 0.1 s step
        # of a C2-continuous profile carries almost no speed change, which would pin the car at its current speed
        acc = float(res['best'][0, 4]) if res is not None else float((es[-1, 3] - es[-2, 3]) / DT)
        if i % a.replan == 0:
            seg = nearest_segment(polys, ego_pose[0], ego_pose[1], heading=float(ego_pose[2]))
            if seg is None: seg = nearest_segment(polys, ego_pose[0], ego_pose[1])
            route_chain = chain_from(polys, seg, 400.0)
            oth = W.others(21); others = [(h, hl, hw, 'vehicle') for (_, h, hl, hw) in oth]
            obstacles = [Polygon(box_poly(h[-1, 0], h[-1, 1], h[-1, 2], hl, hw)) for (_, h, hl, hw) in oth if not np.isnan(h[-1, 0]) and math.hypot(h[-1, 3], h[-1, 4]) < 0.1]
            feats = core.build_features(ego_pose, es, others, route_chain)
            t0 = time.time()
            try:
                paths = core.candidate_paths(ego_pose, obstacles); res = core.plan(feats, v_now, acc, paths); last_fail = ''
            except Exception as e:   # e.g. no candidate path at a lane end: keep the previous plan for this tick
                last_fail = f'{type(e).__name__}'; print(f'plan failed at t={W.sim_t:.1f}s: {e}', flush=True)
            lat.append(time.time() - t0); n_plans += 1
            if a.debug and res is not None and n_plans % 5 == 0:
                print(f't={W.sim_t:.1f} v={v_now*3.6:.0f}km/h a={acc:.2f} paths={len(paths)} first_v={res["best"][0,3]*3.6:.0f} end_v={res["best"][-1,3]*3.6:.0f}km/h score={res["best_score"]:.1f} n_nb={int((abs(feats["neighbor_agents_past"][0,:,-1]).sum(-1)>0).sum())}', flush=True)
            # ---- draw (ego-frame plan -> world)
            c, s_ = math.cos(ego_pose[2]), math.sin(ego_pose[2])
            def to_world(pts): return np.stack([ego_pose[0] + pts[:, 0] * c - pts[:, 1] * s_, ego_pose[1] + pts[:, 0] * s_ + pts[:, 1] * c], 1)
            if res is not None:
                for p in paths: W.draw_polyline(to_world(p[:, :2]), (6, 6, 6), z=0.35, thickness=0.08, step=8, life=DT * a.replan * 1.5)
                sc = res['scores']; lo, hi = float(sc.min()), float(sc.max())
                for tr, s in zip(res['leaves'], sc):
                    w = to_world(tr[:, :2]); W.draw_polyline(w, viridis_dark((s - lo) / max(1e-6, hi - lo)), z=0.42, thickness=0.14, step=4, life=DT * a.replan * 1.5)
                    W.draw_point(w[-1, 0], w[-1, 1], viridis_dark((s - lo) / max(1e-6, hi - lo)), z=0.5, size=0.13, life=DT * a.replan * 1.5)
                wb = to_world(res['best'][:, :2]); W.draw_polyline(wb, (60, 3, 3), z=0.5, thickness=0.26, step=2, life=DT * a.replan * 1.5)
                nb = feats['neighbor_agents_past'][0, :, -1].cpu().numpy()
                for k in range(min(10, len(res['agents_pred']))):
                    if abs(nb[k]).sum() == 0: continue
                    w = to_world(res['agents_pred'][k][:, :2]); W.draw_polyline(w, (55, 24, 0), z=0.45, thickness=0.14, step=4, life=DT * a.replan * 1.5)
                    W.draw_point(w[-1, 0], w[-1, 1], (55, 24, 0), z=0.55, size=0.13, life=DT * a.replan * 1.5)
        # ---- actuate: pose + speed of the chosen branch 0.1 s ahead (rear axle -> centre)
        if res is not None:
            k = min(len(res['best']) - 1, (i % a.replan))
            nx, ny, nyaw, nv = (float(q) for q in res['best'][k, :4])
            c, s_ = math.cos(ego_pose[2]), math.sin(ego_pose[2]); wx, wy, wyaw = ego_pose[0] + nx * c - ny * s_, ego_pose[1] + nx * s_ + ny * c, ego_pose[2] + nyaw
            W.drive_to(wx + math.cos(wyaw) * OFF, wy + math.sin(wyaw) * OFF, wyaw, nv)
        W.tick()
        _, v_meas, _ = W.ego_state()
        W.write_frame([f'DTPP live in CARLA ({a.town})   t = {W.sim_t:5.1f} s   ego {v_meas * 3.6:4.0f} km/h   {len(res["leaves"]) if res else 0} branches scored   plan {np.mean(lat[-10:]) if lat else 0:.2f} s   ego collisions {len(W.collisions)}' + (f'   ({last_fail})' if last_fail else ''),
                       'grey: candidate paths  purple->yellow: tree by learned score  red: chosen  orange: 10 nearest cars predicted GIVEN the chosen branch'])
        if (i + 1) % 50 == 0: print(f'  t={W.sim_t:.1f}s  ego {v_meas * 3.6:.0f} km/h  plan {np.mean(lat):.2f}s  collisions {len(W.collisions)}  wall {time.time() - t_wall:.0f}s', flush=True)
except KeyboardInterrupt: pass
finally:
    print(f'=== {W.sim_t:.0f} s simulated in {time.time() - t_wall:.0f} s wall; {n_plans} plans, mean {np.mean(lat) if lat else 0:.2f} s; ego collisions {len(W.collisions)} {[c[1] for c in W.collisions][:5]}; video {a.record}', flush=True)
    W.close()
