"""Render nuPlan simulation logs (what nuBoard replays) to mp4: map lanes, ego, tracked agents, the planner's trajectory.

    ~/miniconda3/envs/nuplan/bin/python contingency_driving/carla_adapters/nuplan_render.py --logs 'DTPP/testing_log/closed_loop_reactive_agents/DTPP_planner/*/simulation/*/*/*/*.msgpack.xz'
        --out selected_runs/contingency/native --title 'DTPP in nuPlan (closed loop, reactive IDM agents)'
"""
import argparse, glob, math, os, pathlib, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'DTPP')))   # the logs pickle the DTPP Planner object
import numpy as np, cv2
from shapely.geometry import Polygon as ShPoly
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType

ap = argparse.ArgumentParser(); ap.add_argument('--logs', required=True); ap.add_argument('--out', required=True); ap.add_argument('--title', default='DTPP in nuPlan')
ap.add_argument('--view', type=float, default=60); ap.add_argument('--max', type=int, default=0); ap.add_argument('--prefix', default='dtpp_nuplan')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
files = sorted(glob.glob(a.logs)); files = files[:a.max] if a.max else files; print(f'{len(files)} logs', flush=True)
COL = {TrackedObjectType.VEHICLE: '#1f77b4', TrackedObjectType.PEDESTRIAN: '#9467bd', TrackedObjectType.BICYCLE: '#17becf'}

def corners(box): return np.array([[p.x, p.y] for p in box.all_corners()])

for f in files:
    log = SimulationLog.load_data(pathlib.Path(f)); hist = log.simulation_history.data; sc = log.scenario; m = sc.map_api
    name = f'{sc.scenario_type}_{sc.token[:8]}'; out = os.path.join(a.out, f'{a.prefix}_{name}.mp4')
    Wn = Hn = 900; wr = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (Wn, Hn)); fig = plt.figure(figsize=(9, 9), dpi=100)
    expert = [s.rear_axle for s in sc.get_expert_ego_trajectory()]; ex = np.array([[s.x, s.y] for s in expert])
    cache = {}; hits = []   # (t, who) for every frame in which the ego box overlaps another box
    for i, smp in enumerate(hist):
        ego = smp.ego_state; cx, cy = ego.center.x, ego.center.y; V = a.view
        key = (round(cx / 30), round(cy / 30))
        if key not in cache:
            objs = m.get_proximal_map_objects(Point2D(cx, cy), V * 1.8, [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR, SemanticMapLayer.CROSSWALK])
            cache[key] = ([np.array(o.polygon.exterior.coords) for o in objs[SemanticMapLayer.LANE] + objs[SemanticMapLayer.LANE_CONNECTOR]],
                          [np.array([[p.x, p.y] for p in o.baseline_path.discrete_path]) for o in objs[SemanticMapLayer.LANE] + objs[SemanticMapLayer.LANE_CONNECTOR]],
                          [np.array(o.polygon.exterior.coords) for o in objs[SemanticMapLayer.CROSSWALK]])
        lanes, bases, cws = cache[key]
        # ego-up view: rotate everything about the ego so its heading points up the frame
        th = math.pi / 2 - ego.center.heading; c_, s_ = math.cos(th), math.sin(th)
        def R(pts): pts = np.asarray(pts, float) - [cx, cy]; return np.stack([pts[:, 0] * c_ - pts[:, 1] * s_, pts[:, 0] * s_ + pts[:, 1] * c_], 1)
        fig.clf(); ax = fig.add_axes([0, 0, 1, 1]); ax.set_facecolor('#f2f2ef')
        for p in lanes: ax.add_patch(MplPoly(R(p), closed=True, fc='#dcdcdc', ec='#c8c8c8', lw=0.5))
        for b in bases: b = R(b); ax.plot(b[:, 0], b[:, 1], color='#b5b5b5', lw=0.6, ls='--')
        for p in cws: ax.add_patch(MplPoly(R(p), closed=True, fc='#efe2b8', ec='none', alpha=0.8))
        j = int(np.argmin(np.linalg.norm(ex - [cx, cy], axis=1))); exf = R(ex[j:]); ax.plot(exf[:, 0], exf[:, 1], color='#2ca02c', lw=1.8, alpha=0.6)
        for tl in smp.traffic_light_status:
            try:
                lc = m.get_map_object(str(tl.lane_connector_id), SemanticMapLayer.LANE_CONNECTOR); b = R([[p.x, p.y] for p in lc.baseline_path.discrete_path])
                ax.plot(b[:, 0], b[:, 1], color={'RED': '#d62728', 'GREEN': '#2ca02c', 'YELLOW': '#ff7f0e'}.get(tl.status.name, '#999'), lw=2.0, alpha=0.6)
            except Exception: pass
        ego_poly = ShPoly(corners(ego.car_footprint.oriented_box)); t_rel = smp.iteration.time_s - hist[0].iteration.time_s
        for o in smp.observation.tracked_objects:
            if ego_poly.intersects(ShPoly(corners(o.box))): hits.append((t_rel, str(o.track_token)))
            ax.add_patch(MplPoly(R(corners(o.box)), closed=True, fc='#ff7f0e' if str(o.track_token).startswith('chaos') else COL.get(o.tracked_object_type, '#8c8c8c'), ec='k', lw=0.6, zorder=5))
        try:
            tr = smp.trajectory.get_sampled_trajectory(); t = R([[s.center.x, s.center.y] for s in tr]); ax.plot(t[:, 0], t[:, 1], color='#d62728', lw=2.5, zorder=6)
        except Exception: pass
        ax.add_patch(MplPoly(R(corners(ego.car_footprint.oriented_box)), closed=True, fc='#d62728', ec='k', lw=0.8, zorder=7))
        ax.set_xlim(-V, V); ax.set_ylim(-V * 0.6, V * 1.4); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        v = math.hypot(ego.dynamic_car_state.rear_axle_velocity_2d.x, ego.dynamic_car_state.rear_axle_velocity_2d.y)
        ax.text(0.01, 0.985, f'{a.title}   {sc.scenario_type}   t = {smp.iteration.time_s - hist[0].iteration.time_s:4.1f} s   ego {v * 3.6:3.0f} km/h', transform=ax.transAxes, va='top', fontsize=10.5, bbox=dict(fc='white', ec='none', alpha=0.85))
        now = [w for (tt, w) in hits if abs(tt - t_rel) < 1e-6]
        if now: ax.text(0.5, 0.5, 'CONTACT: ' + ', '.join(sorted(set(now))), transform=ax.transAxes, ha='center', fontsize=16, color='#d62728', fontweight='bold', bbox=dict(fc='white', ec='#d62728'))
        ax.text(0.01, 0.955, 'red = ego + DTPP planned trajectory   blue = replayed nuPlan vehicles   orange = scripted chaos cars   green = the human driver\'s logged path from here on   coloured connectors = traffic lights', transform=ax.transAxes, va='top', fontsize=8.5, bbox=dict(fc='white', ec='none', alpha=0.85))
        fig.canvas.draw(); fr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]; wr.write(np.ascontiguousarray(cv2.resize(fr, (Wn, Hn))[:, :, ::-1]))
    wr.release(); plt.close(fig)
    first = {}
    for tt, w in hits: first.setdefault(w, tt)
    print(f'  {len(hist)} frames -> {out}' + (f'   contacts: ' + ', '.join(f'{w} @ {tt:.1f}s' for w, tt in first.items()) if first else '   no contact'), flush=True)
