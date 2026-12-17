"""Extra DTPP-driven cars inside nuPlan's simulation, each with its own DTPP planner instance and route, plus hooks that
expose what DTPP computed (candidate paths, scored tree, chosen branch, conditional predictions) for drawing.

A DTPPCar is a kinematic vehicle that nuPlan sees as a tracked agent (through MultiCarObservation). Every --npc-replan ticks
it builds a nuPlan PlannerInput from ITS OWN point of view (its 2.1 s state history + what it observed: the log agents, the
real ego and the other cars) and calls DTPP's unmodified Planner; it then follows the returned trajectory (state at +0.1 s,
with the velocity/acceleration nuPlan derives from the plan). The keyboard can take any car over (nuplan_drive.py --npcs-dtpp).
"""
import contextlib, io, math, time
from collections import deque
import numpy as np
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint, Point2D
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.abstract_observation import AbstractObservation
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from drive_common import bicycle_step

VP = get_pacifica_parameters(); DT = 0.1; HIST = 21
CAR_COL = [(220, 60, 60), (255, 140, 0), (60, 170, 90), (170, 90, 200), (0, 160, 190)]


def hook_tree_planner(planner, rec):
    """Record DTPP's internals on its TreePlanner: candidate paths (ego frame), second-stage leaves + scores + conditional
    predictions, the chosen branch, and the rear-axle pose the plan was made from."""
    tp = planner._trajectory_planner; horizon = tp.horizon * 10
    op, og, opl = tp.predict, tp.generate_paths, tp.plan
    def predict(enc, trajs, agent_states, timesteps):
        out = op(enc, trajs, agent_states, timesteps)
        if timesteps == horizon:
            rec['leaves'] = [t[:, :2].detach().cpu().numpy() for t in trajs]; rec['scores'] = out[1][0, :len(trajs)].detach().cpu().numpy(); rec['agents'] = out[0][0, :len(trajs)].detach().cpu().numpy()
        return out
    def generate_paths(routes):
        out = og(routes); rec['paths'] = [np.asarray(p)[:, :2].copy() for p in out]; return out
    def plan(iteration, ego_state, *args, **kw):
        best = opl(iteration, ego_state, *args, **kw); rec['best'] = np.asarray(best)[:, :2]; rec['pose'] = (ego_state.rear_axle.x, ego_state.rear_axle.y, ego_state.rear_axle.heading); return best
    tp.predict, tp.generate_paths, tp.plan = predict, generate_paths, plan


def viz_world(rec):
    """rec (ego frame) -> dict of world-frame polylines for drawing."""
    if 'pose' not in rec or 'leaves' not in rec: return None
    x0, y0, h = rec['pose']; c, s = math.cos(h), math.sin(h)
    W = lambda p: np.stack([x0 + p[:, 0] * c - p[:, 1] * s, y0 + p[:, 0] * s + p[:, 1] * c], 1)
    leaves = rec['leaves']; best = rec.get('best'); bi = None
    if best is not None:
        for i, l in enumerate(leaves):
            n = min(len(l), len(best))
            if n and np.allclose(l[:n], best[:n], atol=1e-3): bi = i; break
    preds = []   # (branch rank, [world polylines]) for the chosen branch and the next best ones: DTPP's futures of the other cars are CONDITIONED on the ego branch
    if 'agents' in rec and len(leaves):
        from scipy.signal import savgol_filter
        order = list(np.argsort(-rec['scores'])); ranks = ([bi] if bi is not None else []) + [i for i in order if i != bi][:3]
        for r, i in enumerate(ranks):
            lines = []
            for tr in rec['agents'][i]:
                if np.abs(tr[:, :2]).sum() > 1e-3:
                    p = tr[:, :2]; p = savgol_filter(p, 15, 2, axis=0) if len(p) >= 15 else p
                    lines.append(W(p))
            preds.append((r, lines))
    return dict(paths=[W(p) for p in rec.get('paths', [])], leaves=[W(l) for l in leaves], scores=rec['scores'], best=W(best) if best is not None else None, preds=preds, best_idx=bi)


def lane_polyline(lane, ahead=90.0, back=40.0):
    """Baseline of a lane extended through its straightest successors / predecessors (world xy, and the index of the lane's own start)."""
    def pts(l): return np.array([[p.x, p.y] for p in l.baseline_path.discrete_path])
    def straightest(edges, p_prev):
        best, bd = None, 1e9
        for e in edges:
            q = pts(e)
            if len(q) < 2: continue
            d = abs(math.atan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0]) - p_prev); d = abs(math.atan2(math.sin(d), math.cos(d)))
            if d < bd: best, bd = e, d
        return best
    fwd = [pts(lane)]; l = lane; length = 0.0
    while length < ahead:
        p = fwd[-1]; hprev = math.atan2(p[-1, 1] - p[-2, 1], p[-1, 0] - p[-2, 0]); nxt = straightest(l.outgoing_edges, hprev)
        if nxt is None: break
        q = pts(nxt); fwd.append(q[1:]); length += np.linalg.norm(np.diff(q, axis=0), axis=1).sum(); l = nxt
    bwd = []; l = lane; length = 0.0
    while length < back:
        p = (bwd[-1] if bwd else pts(lane)); hprev = math.atan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0]); prv = straightest(l.incoming_edges, hprev)
        if prv is None: break
        q = pts(prv); bwd.append(q[:-1]); length += np.linalg.norm(np.diff(q, axis=0), axis=1).sum(); l = prv
    poly = np.concatenate(list(reversed(bwd)) + fwd, 0) if bwd else np.concatenate(fwd, 0)
    return poly


def pose_along(poly, s_from_xy, dist):
    """Pose `dist` metres along polyline from the point nearest s_from_xy (negative = behind)."""
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1); s = np.concatenate([[0.0], np.cumsum(seg)])
    i0 = int(np.argmin(np.linalg.norm(poly - s_from_xy, axis=1))); target = float(np.clip(s[i0] + dist, 0.0, s[-1] - 0.5))
    i = int(np.searchsorted(s, target)) - 1; i = max(0, min(i, len(poly) - 2)); u = (target - s[i]) / max(s[i + 1] - s[i], 1e-9)
    p = poly[i] + u * (poly[i + 1] - poly[i]); h = math.atan2(poly[i + 1, 1] - poly[i, 1], poly[i + 1, 0] - poly[i, 0]); return float(p[0]), float(p[1]), h


def route_from_lane(map_api, lane, n_blocks=10):
    """Roadblock ids ahead of a lane, taking the straightest outgoing block each time (DTPP needs a route like nuPlan's)."""
    rb = map_api.get_map_object(lane.get_roadblock_id(), SemanticMapLayer.ROADBLOCK) or map_api.get_map_object(lane.get_roadblock_id(), SemanticMapLayer.ROADBLOCK_CONNECTOR)
    ids = [rb.id]; cur = rb; h = lane.baseline_path.discrete_path[-1].heading
    for _ in range(n_blocks):
        best, bd = None, 1e9
        for e in cur.outgoing_edges:
            for ln in e.interior_edges:
                bp = ln.baseline_path.discrete_path; d = abs(math.atan2(math.sin(bp[-1].heading - h), math.cos(bp[-1].heading - h)))
                if d < bd: best, bd, hb = e, d, bp[-1].heading
        if best is None: break
        ids.append(best.id); cur = best; h = hb
    goal_lane = cur.interior_edges[0]; g = goal_lane.baseline_path.discrete_path[-1]
    return ids, StateSE2(g.x, g.y, g.heading)


def spawn_cars(map_api, ego, n, model_path, t0_us):
    """Place n cars in lanes around the ego: ahead in the ego lane, in an adjacent lane, and behind; each gets a DTPP planner + route."""
    lanes = map_api.get_proximal_map_objects(Point2D(ego.center.x, ego.center.y), 30.0, [SemanticMapLayer.LANE])[SemanticMapLayer.LANE]
    def aligned(l):
        bp = l.baseline_path.discrete_path; j = int(np.argmin([(p.x - ego.center.x) ** 2 + (p.y - ego.center.y) ** 2 for p in bp])); d = bp[j].heading - ego.center.heading
        return abs(math.atan2(math.sin(d), math.cos(d))) < math.radians(40), float(math.hypot(bp[j].x - ego.center.x, bp[j].y - ego.center.y))
    cands = sorted([(dist, l) for l in lanes for ok, dist in [aligned(l)] if ok], key=lambda t: t[0])
    assert cands, 'no aligned lane near the ego'
    ego_lane = cands[0][1]; adj = [l for d, l in cands[1:] if 2.0 < d < 6.0]
    plan_spots = [(ego_lane, 22.0), (adj[0] if adj else ego_lane, 8.0 if adj else 44.0), (ego_lane, -16.0), (adj[0] if adj else ego_lane, -12.0 if adj else -30.0), (ego_lane, 60.0)]
    v0 = max(3.0, float(np.hypot(ego.dynamic_car_state.rear_axle_velocity_2d.x, ego.dynamic_car_state.rear_axle_velocity_2d.y)))
    cars = []
    for i, (lane, dist) in enumerate(plan_spots[:n]):
        poly = lane_polyline(lane); x, y, h = pose_along(poly, np.array([ego.center.x, ego.center.y]), dist)
        rx, ry = x - math.cos(h) * VP.rear_axle_to_center, y - math.sin(h) * VP.rear_axle_to_center     # rear axle pose
        st = EgoState.build_from_rear_axle(StateSE2(rx, ry, h), StateVector2D(v0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(int(t0_us)), VP)
        # the lane under the spawn point may be a successor of `lane`
        here = map_api.get_all_map_objects(Point2D(x, y), SemanticMapLayer.LANE); lane_here = here[0] if here else lane
        route, goal = route_from_lane(map_api, lane_here)
        cars.append(DTPPCar(i + 1, st, route, goal, map_api, model_path))
    return cars


class DTPPCar:
    def __init__(self, idx, state0, route_ids, goal, map_api, model_path):
        from planner import Planner      # DTPP's nuPlan planner (unmodified)
        self.idx = idx; self.token = f'dtpp_car_{idx}'; self.planner = Planner(model_path=model_path, device='cuda')
        self.planner.initialize(PlannerInitialization(route_roadblock_ids=route_ids, mission_goal=goal, map_api=map_api))
        self.rec = {}; hook_tree_planner(self.planner, self.rec)
        self.states = deque([state0], maxlen=HIST); self.obs = deque(maxlen=HIST); self.traj = None; self.lat = []; self.steer = 0.0; self.failed = 0
    @property
    def state(self): return self.states[-1]
    def agent(self):
        s = self.state; v = s.dynamic_car_state.rear_axle_velocity_2d.x; h = s.rear_axle.heading
        return Agent(TrackedObjectType.VEHICLE, s.car_footprint.oriented_box, StateVector2D(v * math.cos(h), v * math.sin(h)), SceneObjectMetadata(s.time_point.time_us, self.token, 9100 + self.idx, self.token))
    def observe(self, others):
        """others: list of Agent/TrackedObject (everything except this car) at the current time."""
        self.obs.append(DetectionsTracks(TrackedObjects(list(others))))
        while len(self.obs) < len(self.states): self.obs.appendleft(self.obs[0])
    def plan(self, iteration, traffic_lights):
        n = min(len(self.states), len(self.obs)); buf = SimulationHistoryBuffer.initialize_from_list(HIST, list(self.states)[-n:], list(self.obs)[-n:], DT)
        t0 = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()): self.traj = self.planner.compute_trajectory(PlannerInput(iteration=iteration, history=buf, traffic_light_data=list(traffic_lights)))
        except Exception as e: self.failed += 1; self.traj = None; print(f'car {self.idx}: DTPP failed: {type(e).__name__}: {str(e)[:80]}', flush=True)
        self.lat.append(time.time() - t0)
    def advance(self, keys=None):
        s = self.state; t_next = TimePoint(s.time_point.time_us + int(DT * 1e6))
        if keys is not None:   # keyboard took this car over: same pedal/steer model as the ego's KeyboardPlanner
            v = s.dynamic_car_state.rear_axle_velocity_2d.x; acc = 3.0 * keys.throttle - 6.0 * keys.brake - (8.0 if keys.handbrake else 0.0) - 0.15 - 0.004 * v * v
            if v < 0.05 and acc < 0: acc = 0.0
            self.steer = keys.steer * 0.45 / (1.0 + 0.08 * v); x, y, yaw, v2 = bicycle_step(s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading, v, acc, self.steer, DT, VP.wheel_base)
            nxt = EgoState.build_from_rear_axle(StateSE2(x, y, yaw), StateVector2D(v2, 0.0), StateVector2D(acc, 0.0), self.steer, t_next, VP)
        elif self.traj is not None:
            try: nxt = self.traj.get_state_at_time(t_next)
            except Exception:   # beyond the trajectory: coast
                v = s.dynamic_car_state.rear_axle_velocity_2d.x; x, y, yaw, v2 = bicycle_step(s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading, v, 0.0, 0.0, DT, VP.wheel_base)
                nxt = EgoState.build_from_rear_axle(StateSE2(x, y, yaw), StateVector2D(v2, 0.0), StateVector2D(0.0, 0.0), 0.0, t_next, VP)
        else:   # no plan yet: hold speed along the heading
            v = s.dynamic_car_state.rear_axle_velocity_2d.x; x, y, yaw, v2 = bicycle_step(s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading, v, 0.0, 0.0, DT, VP.wheel_base)
            nxt = EgoState.build_from_rear_axle(StateSE2(x, y, yaw), StateVector2D(v2, 0.0), StateVector2D(0.0, 0.0), 0.0, t_next, VP)
        self.states.append(nxt)


class MultiCarObservation(AbstractObservation):
    """Log replay (non-reactive) + the DTPP cars. Each step: every car observes the scene from its own point of view, the cars
    whose turn it is replan (staggered: one car per tick by default), all cars advance; the keyboard-selected car follows the keys."""
    def __init__(self, scenario, cars, keys, selection, replan_every=1, keep_log_agents=True, clear_radius=9.0):
        self.scenario = scenario; self.cars = cars; self.keys = keys; self.sel = selection; self.every = replan_every; self.keep = keep_log_agents; self.clear = clear_radius; self.it = 0; self.n = 0
    def reset(self): self.it = 0
    def observation_type(self): return DetectionsTracks
    def initialize(self): pass
    def _log_agents(self, it):
        base = list(self.scenario.get_tracked_objects_at_iteration(it).tracked_objects) if self.keep else []
        if base and self.cars:
            cxy = np.array([[c.state.center.x, c.state.center.y] for c in self.cars])
            base = [o for o in base if np.min(np.linalg.norm(cxy - [o.center.x, o.center.y], axis=1)) > self.clear]
        return base
    def get_observation(self):
        return DetectionsTracks(TrackedObjects(self._log_agents(self.it) + [c.agent() for c in self.cars]))
    def update_observation(self, iteration, next_iteration, history):
        ego, _ = history.current_state; base = self._log_agents(self.it)
        v = ego.dynamic_car_state.rear_axle_velocity_2d.x; h = ego.rear_axle.heading
        ego_agent = Agent(TrackedObjectType.VEHICLE, ego.car_footprint.oriented_box, StateVector2D(v * math.cos(h), v * math.sin(h)), SceneObjectMetadata(ego.time_point.time_us, 'ego', 9000, 'ego'))
        tl = list(self.scenario.get_traffic_light_status_at_iteration(self.it))
        car_agents = {c.idx: c.agent() for c in self.cars}
        for c in self.cars:
            c.observe(base + [ego_agent] + [a for i, a in car_agents.items() if i != c.idx])
            if c.idx != self.sel[0] and len(c.states) >= 3 and (self.n % self.every) == (c.idx % self.every): c.plan(iteration, tl)   # DTPP needs >= 3 history samples
        for c in self.cars: c.advance(self.keys if c.idx == self.sel[0] else None)
        self.n += 1; self.it = next_iteration.index


class TrafficObservation(AbstractObservation):
    """simple_traffic.SimpleTM cars as nuPlan agents (no log traffic): one on the keyboard (selection[0]), the rest IDM + lane changes."""
    def __init__(self, scenario, tm, keys, selection):
        self.scenario = scenario; self.tm = tm; self.keys = keys; self.sel = selection; self.it = 0; self.states = tm.step(0.0, None, -1, keys)
    def reset(self): self.it = 0
    def observation_type(self): return DetectionsTracks
    def initialize(self): pass
    def _agents(self, t_us):
        out = []
        for (x, y, h, v, vx, vy, idx) in self.states:
            out.append(Agent(TrackedObjectType.VEHICLE, OrientedBox(StateSE2(x, y, h), 4.6, 1.9, 1.6), StateVector2D(vx, vy), SceneObjectMetadata(t_us, f'car_{idx}', 9200 + idx, f'car_{idx}')))
        return out
    def get_observation(self): return DetectionsTracks(TrackedObjects(self._agents(self.scenario.get_time_point(self.it).time_us)))
    def update_observation(self, iteration, next_iteration, history):
        ego, _ = history.current_state; v = ego.dynamic_car_state.rear_axle_velocity_2d.x
        self.states = self.tm.step(DT, (ego.center.x, ego.center.y, v), self.sel[0], self.keys); self.it = next_iteration.index
