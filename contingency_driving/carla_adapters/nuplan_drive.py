"""Drive inside nuPlan's closed-loop simulation with a LIVE score panel: you (keyboard) or DTPP at the wheel.

    ~/miniconda3/envs/nuplan/bin/python contingency_driving/carla_adapters/nuplan_drive.py --driver keyboard --agents idm --advisor dtpp [--chaos all]
    ~/miniconda3/envs/nuplan/bin/python contingency_driving/carla_adapters/nuplan_drive.py --driver dtpp --agents idm          (watch DTPP earn its score)

nuPlan's: scenario (real log + HD map + traffic lights), other agents (log replay / reactive IDM), ego controller (perfect
tracking for the keyboard; the LQR + kinematic-bicycle two-stage controller for DTPP, as in their test.py), the simulation
runner with nuPlan's METRIC ENGINE, so the official closed-loop score is computed at the end exactly as in the paper.
Ours: KeyboardPlanner (a 1.2 s bicycle roll-out of your pedals/steer, handed to nuPlan like any planner), the pygame view,
the live panel (live_metrics.NuPlanLive: running versions of the same metrics and the same weights), chaos cars, the advisor.
Rates: 10 Hz simulation/keyboard (nuPlan's 0.1 s step); real time with the keyboard; DTPP at the wheel or as advisor costs
~0.3 s per plan -> ~0.6x real time. ESC: the ego brakes and the rest of the scenario fast-forwards so the official table prints.
"""
import argparse, contextlib, datetime, glob, io, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); DTPP = os.path.abspath(os.path.join(HERE, '..', 'DTPP')); NUP = os.path.abspath(os.path.join(HERE, '..', 'nuplan', 'hf', 'nuplan_data'))
sys.path.insert(0, HERE); sys.path.insert(0, DTPP); os.chdir(DTPP)
os.environ.setdefault('NUPLAN_DATA_ROOT', NUP); os.environ.setdefault('NUPLAN_MAPS_ROOT', os.path.join(NUP, 'maps')); os.environ.setdefault('NUPLAN_EXP_ROOT', os.path.join(DTPP, 'testing_log'))
import numpy as np
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint, Point2D
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.controller.perfect_tracking import PerfectTrackingController
from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from nuplan.planning.simulation.observation.tracks_observation import TracksObservation
from nuplan.planning.simulation.observation.idm_agents import IDMAgents
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import StepSimulationTimeController
from nuplan.planning.simulation.simulation import Simulation
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.simulation.callback.metric_callback import MetricCallback
from nuplan.planning.simulation.main_callback.metric_aggregator_callback import MetricAggregatorCallback
from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback
from nuplan.planning.simulation.main_callback.multi_main_callback import MultiMainCallback
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioMapping
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from common_utils import get_scenario_map, get_filter_parameters, build_metrics_engine, build_metrics_aggregators  # DTPP's
from drive_common import KeyState, TopDown, bicycle_step
from live_metrics import NuPlanLive
from nuplan_multicar import spawn_cars, MultiCarObservation, TrafficObservation, hook_tree_planner, viz_world, CAR_COL
from simple_traffic import SimpleTM
from chaos_scripts import Centreline

ap = argparse.ArgumentParser()
ap.add_argument('--driver', default='keyboard', choices=['keyboard', 'dtpp']); ap.add_argument('--controller', default='', choices=['', 'perfect', 'lqr'], help='default: perfect for keyboard, lqr for dtpp (their test)')
ap.add_argument('--split', default='mini', help='mini (one Las Vegas log) | test (logs pulled from the test archive, with turns)'); ap.add_argument('--types', default='high_magnitude_speed'); ap.add_argument('--index', type=int, default=0, help='which of the matching scenarios')
ap.add_argument('--turn-min-deg', type=float, default=0.0, help='keep only scenarios whose human path turns at least this much (e.g. 60 with --types traversing_intersection)')
ap.add_argument('--duration', type=float, default=30.0, help='seconds of log to drive (the scenario is cut to this length; the paper uses 15)')
ap.add_argument('--agents', default='idm', choices=['replay', 'idm']); ap.add_argument('--chaos', default='', help='scripted chaos cars (all | comma list)'); ap.add_argument('--no_log_agents', action='store_true')
ap.add_argument('--advisor', default='none', choices=['none', 'dtpp']); ap.add_argument('--advisor-every', type=int, default=3)
ap.add_argument('--fps', type=float, default=10.0); ap.add_argument('--ppm', type=float, default=7.0)
ap.add_argument('--npcs-dtpp', type=int, default=0, help='spawn N extra cars around the ego, each driven by its own DTPP; keys 0-N hop the keyboard onto a car, DTPP drives the rest and their trees are drawn')
ap.add_argument('--npc-replan', type=int, default=1, help='each DTPP car replans every K ticks (staggered)'); ap.add_argument('--selftest-select', type=int, default=0)
ap.add_argument('--ego-replan', type=int, default=1, help='call DTPP every K ticks and keep its last 8 s trajectory in between (K=2-3 brings the traffic mode near real time)'); ap.add_argument('--traffic', type=int, default=0, help='straight-road mode: the algorithm drives the ego, N simple cars (0..N-1) around it, you hold one (E hops), the others follow lanes with IDM + lane changes; no log traffic')
ap.add_argument('--selftest', type=float, default=0.0, help='headless: hold the throttle for N seconds, then brake and fast-forward (no window)'); ap.add_argument('--snapshot', default='')
a = ap.parse_args()
if a.selftest: os.environ['SDL_VIDEODRIVER'] = 'dummy'
if a.traffic: a.driver = 'dtpp'
DT = 0.1; VP = get_pacifica_parameters(); controller = a.controller or ('lqr' if (a.driver == 'dtpp' or a.npcs_dtpp) else 'perfect')

# ---- scenario (duration overridden)
smap = get_scenario_map()
for k in smap: smap[k] = [float(a.duration), -3.0]
builder = NuPlanScenarioBuilder(os.path.join(NUP, 'nuplan-v1.1', 'splits', a.split), os.path.join(NUP, 'maps'), None, None, 'nuplan-maps-v1.0', scenario_mapping=ScenarioMapping(scenario_map=smap, subsample_ratio_override=0.5))
params = list(get_filter_parameters(None, None)); params[0] = a.types.split(',')
scenarios = builder.get_scenarios(ScenarioFilter(*params), SingleMachineParallelExecutor(use_process_pool=False))
assert scenarios, f'no scenario of that type in split {a.split}'
def turn_deg(sc):
    hs = np.unwrap([st.center.heading for st in sc.get_expert_ego_trajectory()]); return float(np.degrees(hs[-1] - hs[0]))
if a.turn_min_deg > 0:
    turns = [(sc, turn_deg(sc)) for sc in scenarios]; scenarios = [sc for sc, d in turns if abs(d) >= a.turn_min_deg]
    print(f'{len(scenarios)} of {len(turns)} scenarios turn >= {a.turn_min_deg:.0f} deg: ' + ', '.join(f'#{i} {d:+.0f}' for i, (sc, d) in enumerate([t for t in turns if abs(t[1]) >= a.turn_min_deg][:12])), flush=True)
    assert scenarios, 'no turning scenario'
scenario = scenarios[min(a.index, len(scenarios) - 1)]; print(f'human path heading change in this scenario: {turn_deg(scenario):+.0f} deg', flush=True)
print(f'{len(scenarios)} scenarios of {a.types}; #{a.index}: {scenario.scenario_type} {scenario.token} ({scenario.get_number_of_iterations()} steps of {DT} s); driver {a.driver}, controller {controller}', flush=True)


class KeyboardPlanner(AbstractPlanner):
    def __init__(self, keys): self.keys = keys; self.steer_angle = 0.0
    def name(self): return 'keyboard'
    def observation_type(self): return DetectionsTracks
    def initialize(self, initialization): pass
    def compute_planner_trajectory(self, current_input):
        ego, _ = current_input.history.current_state; k = self.keys
        x, y, yaw = ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading; v = ego.dynamic_car_state.rear_axle_velocity_2d.x
        acc = 3.0 * k.throttle - 6.0 * k.brake - (8.0 if k.handbrake else 0.0) - 0.15 - 0.004 * v * v
        if v < 0.05 and acc < 0: acc = 0.0
        self.steer_angle = k.steer * 0.45 / (1.0 + 0.08 * v)
        t0 = ego.time_point.time_us; states = [ego]
        for i in range(1, 13):
            x, y, yaw, v = bicycle_step(x, y, yaw, v, acc, self.steer_angle, DT, VP.wheel_base)
            states.append(EgoState.build_from_rear_axle(StateSE2(x, y, yaw), StateVector2D(v, 0.0), StateVector2D(acc, 0.0), self.steer_angle, TimePoint(int(t0 + i * DT * 1e6)), VP))
        return InterpolatedTrajectory(states)


class LivePlanner(AbstractPlanner):
    """Wraps the real planner (keyboard or DTPP): on every nuPlan planning call it polls the keys, renders the view and updates
    the live metrics, so nuPlan's own SimulationRunner (with its metric callbacks) drives the loop."""
    def __init__(self, inner, advisor, keys, view, live, cars=None, sel=None, ego_dtpp=None):
        self.inner, self.advisor, self.keys, self.view, self.live = inner, advisor, keys, view, live; self.step = 0; self.adv_pts = None; self.adv_lat = []; self.lat = []
        self.finishing = False; self.cache = {}; self.t_wall = time.time(); self.dist = 0.0; self.last = None
        self.cars = cars or []; self.sel = sel if sel is not None else [0]; self.ego_dtpp = ego_dtpp; self.ego_rec = {}; self.tm = None; self.metric_lat = []
    def name(self): return 'live_' + self.inner.name()
    def observation_type(self): return DetectionsTracks
    def initialize(self, initialization):
        self.inner.initialize(initialization)
        if self.advisor is not None: self.advisor.initialize(initialization)
        if self.ego_dtpp is not None and self.ego_dtpp not in (self.inner, self.advisor): self.ego_dtpp.initialize(initialization)
        if self.ego_dtpp is not None: hook_tree_planner(self.ego_dtpp, self.ego_rec)   # after initialize(): that is where DTPP builds its TreePlanner
    def map_cells(self, cx, cy):
        key = (round(cx / 40), round(cy / 40))
        if key not in self.cache:
            objs = m.get_proximal_map_objects(Point2D(cx, cy), 140.0, [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR, SemanticMapLayer.CROSSWALK])
            lanes = objs[SemanticMapLayer.LANE] + objs[SemanticMapLayer.LANE_CONNECTOR]
            self.cache[key] = ([np.array(o.polygon.exterior.coords) for o in lanes], [np.array([[p.x, p.y] for p in o.baseline_path.discrete_path]) for o in lanes], [np.array(o.polygon.exterior.coords) for o in objs[SemanticMapLayer.CROSSWALK]])
        return self.cache[key]
    def compute_planner_trajectory(self, pin):
        ego, det = pin.history.current_state; k = self.keys
        if a.selftest:
            on = self.step * DT < a.selftest * 0.7; k.throttle, k.brake, k.steer = (1.0, 0.0, 0.0) if on else (0.0, 1.0, 0.0)
            if self.step * DT >= a.selftest: self.finishing = True
        elif not self.finishing: k.poll(DT)
        if k.quit and not self.finishing: self.finishing = True; print('ESC: braking and fast-forwarding to the end for the official metrics', flush=True)
        if self.finishing: k.throttle, k.brake, k.steer = 0.0, 1.0, 0.0
        if self.tm is not None:
            if k.select == 'next': self.sel[0] = (self.sel[0] + 1) % len(self.tm.cars)
            elif isinstance(k.select, int) and k.select < len(self.tm.cars): self.sel[0] = k.select
        elif k.select is not None and k.select != 'next' and k.select <= len(self.cars): self.sel[0] = k.select
        elif k.select == 'next' and self.cars: self.sel[0] = (self.sel[0] + 1) % (len(self.cars) + 1)
        k.select = None
        if a.selftest and a.selftest_select and self.step * DT > 1.0: self.sel[0] = a.selftest_select
        ego_planner = self.inner if (self.tm is None and (self.sel[0] == 0 or self.ego_dtpp is None)) else (self.ego_dtpp or self.inner)   # traffic mode: the algorithm always drives the ego
        t0 = time.time()
        if ego_planner is self.ego_dtpp and self.step % max(1, a.ego_replan) != 0 and getattr(self, 'last_traj', None) is not None: traj = self.last_traj
        else:
            with contextlib.redirect_stdout(io.StringIO()): traj = ego_planner.compute_trajectory(pin)
            self.lat.append(time.time() - t0)
        self.last_traj = traj
        if self.advisor is not None and self.step % a.advisor_every == 0 and not self.finishing:
            t0 = time.time()
            with contextlib.redirect_stdout(io.StringIO()): adv = self.advisor.compute_trajectory(pin)
            self.adv_lat.append(time.time() - t0); self.adv_pts = np.array([[s.center.x, s.center.y] for s in adv.get_sampled_trajectory()])
        # ---- live metrics (same definitions/weights as the official engine, running)
        cx, cy, yaw = ego.center.x, ego.center.y, ego.center.heading; v = ego.dynamic_car_state.rear_axle_velocity_2d.x
        lane_h = None; lim = None; best = None
        for layer in (SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR):      # several lanes/connectors overlap at intersections: take the one aligned with the ego
            for lane in m.get_all_map_objects(Point2D(cx, cy), layer):
                bp = lane.baseline_path.discrete_path; j = int(np.argmin([(p.x - cx) ** 2 + (p.y - cy) ** 2 for p in bp])); dh = abs(math.atan2(math.sin(bp[j].heading - yaw), math.cos(bp[j].heading - yaw)))
                if best is None or dh < best[0]: best = (dh, bp[j].heading, lane.speed_limit_mps)
            if best is not None: break
        if best is not None: lane_h, lim = best[1], best[2]
        others = [dict(x=o.center.x, y=o.center.y, yaw=o.center.heading, v=float(np.hypot(o.velocity.x, o.velocity.y)) if hasattr(o, 'velocity') else 0.0, length=o.box.length, width=o.box.width, token=str(o.track_token))
                  for o in det.tracked_objects if o.tracked_object_type.name == 'VEHICLE']
        tm0 = time.time(); self.live.step(dict(x=cx, y=cy, yaw=yaw, v=v, length=VP.length, width=VP.width), others, lambda x, y: m.is_in_layer(Point2D(x, y), SemanticMapLayer.DRIVABLE_AREA), lim, lane_h); self.metric_lat.append(time.time() - tm0)
        if self.last is not None: self.dist += math.hypot(cx - self.last[0], cy - self.last[1])
        self.last = (cx, cy); self.step += 1
        if self.finishing: return traj
        # ---- render (camera on the selected car)
        fx, fy, fyaw = (cx, cy, yaw)
        if self.tm is not None: kc = self.tm.cars[self.sel[0]]; fx, fy, fyaw = kc.x, kc.y, kc.yaw
        elif self.sel[0] > 0 and self.sel[0] <= len(self.cars): cs = self.cars[self.sel[0] - 1].state; fx, fy, fyaw = cs.center.x, cs.center.y, cs.center.heading
        view = self.view; view.set_view(fx, fy, fyaw, k.zoom); view.screen.fill(view.BG); lanes, bases, cws = self.map_cells(fx, fy)
        for p in lanes: view.poly(p, view.ROAD)
        for p in lanes: view.poly(p, view.ROAD_EDGE, 1)
        for b in bases: view.line(b, view.LANE_MARK, 1, dashed=True)
        for p in cws: view.poly(p, view.CROSSWALK)
        j = int(np.argmin(np.linalg.norm(expert - [cx, cy], axis=1))); view.line(expert[j:], (44, 160, 44), 2)
        for tl in pin.traffic_light_data:
            try: lc = m.get_map_object(str(tl.lane_connector_id), SemanticMapLayer.LANE_CONNECTOR); view.line(np.array([[p.x, p.y] for p in lc.baseline_path.discrete_path]), TL_COL.get(tl.status.name, (150, 150, 150)), 3)
            except Exception: pass
        for o in det.tracked_objects:
            col = (255, 127, 14) if str(o.track_token).startswith('chaos') else ((31, 119, 180) if o.tracked_object_type.name == 'VEHICLE' else (148, 103, 189))
            view.box(o.center.x, o.center.y, o.center.heading, o.box.length, o.box.width, col)
        if self.adv_pts is not None: view.line(self.adv_pts, (214, 39, 40), 3)
        # DTPP internals: every DTPP-driven car (and the ego when DTPP drives/advises it)
        def draw_tree(vz, col):
            """DTPP: grey dashed = candidate lane paths; thin cyan = the scored tree, opacity by learned score (faint = unlikely to be
            picked); thick = executed branch; orange = predicted futures of the other cars GIVEN the executed branch (solid) and given
            the next-best branches (fainter) = the contingencies DTPP evaluated."""
            if vz is None: return
            for p in vz['paths']: view.line(p, (160, 160, 160), 1, dashed=True, alpha=120)
            sc = vz['scores']; lo, hi = float(sc.min()), float(sc.max())
            for i, (l, s_) in enumerate(zip(vz['leaves'], sc)):
                u = (s_ - lo) / max(1e-6, hi - lo); view.line(l, (120, 230, 255), 2 if u > 0.8 else 1, alpha=25 + 200 * u ** 2)
            for r, lines in vz['preds']:
                for p in lines:
                    al = 255 if r == 0 else max(40, 130 - 35 * r); view.line(p, (255, 150, 30), 3 if r == 0 else 2, alpha=al)
                    if r == 0: view.dots(p, (255, 150, 30), every=10, alpha=255)      # 1 s ticks + the 8 s end point
            if vz['best'] is not None: view.line(vz['best'], col, 4); view.dots(vz['best'], col, every=10)
        if self.ego_rec and (self.tm is not None or self.sel[0] != 0 or self.advisor is not None or a.driver == 'dtpp'): draw_tree(viz_world(self.ego_rec), (214, 39, 40))
        if self.tm is not None:
            for tc in self.tm.cars:
                col = (40, 40, 40) if tc.idx == self.sel[0] else CAR_COL[1 + tc.idx % (len(CAR_COL) - 1)]
                view.box(tc.x, tc.y, tc.yaw, 4.6, 1.9, col); px = view.to_px(np.array([[tc.x, tc.y]]))[0]; view.screen.blit(view.font.render(str(tc.idx), True, (255, 255, 255)), (px[0] - 5, px[1] - 9))
                if tc.idx == self.sel[0] and tc.kb is not None:   # your 1.2 s roll-out
                    x_, y_, yw, v_, st_ = tc.kb; pts = []
                    for _ in range(12): x_, y_, yw, v_ = bicycle_step(x_, y_, yw, v_, 0.0, st_, DT, 3.0); pts.append((x_, y_))
                    view.line(np.array(pts), (40, 40, 40), 2)
        for c in self.cars:
            if c.idx != self.sel[0]: draw_tree(viz_world(c.rec), CAR_COL[c.idx % len(CAR_COL)])
            st = c.state; view.box(st.center.x, st.center.y, st.center.heading, VP.length, VP.width, CAR_COL[c.idx % len(CAR_COL)])
            px = view.to_px(np.array([[st.center.x, st.center.y]]))[0]; view.screen.blit(view.font.render(str(c.idx), True, (255, 255, 255)), (px[0] - 5, px[1] - 9))
        ego_on_keys = self.tm is None and self.sel[0] == 0 and a.driver == 'keyboard'
        own = np.array([[s.center.x, s.center.y] for s in traj.get_sampled_trajectory()]); view.line(own, (40, 40, 40) if ego_on_keys else (214, 39, 40), 2 if ego_on_keys else 3)
        view.box(cx, cy, yaw, VP.length, VP.width, (220, 60, 60)); px = view.to_px(np.array([[cx, cy]]))[0]; view.screen.blit(view.font.render('ego' if self.tm is not None else '0', True, (255, 255, 255)), (px[0] - (12 if self.tm is not None else 5), px[1] - 9))
        who = ('YOU drive car 0 (nuPlan ego)' if ego_on_keys else ('YOU drive car %d, DTPP drives the rest' % self.sel[0] if self.sel[0] else 'DTPP drives'))
        if self.tm is not None: who = f'DTPP drives EGO (red)   YOU drive car {self.sel[0]} (black), E = next car   others: simple traffic'
        if self.cars: who += '   car plans ' + ' '.join(f'{c.idx}:{np.mean(c.lat[-3:]):.2f}s' for c in self.cars if c.lat)
        view.hud([f'nuPlan  {who}  t = {self.step * DT:5.1f} s   {v * 3.6:4.0f} km/h   agents: {"replay + chaos" if a.chaos else a.agents}   plan {np.mean(self.lat[-10:]):.2f} s' + (f'   advisor {np.mean(self.adv_lat[-5:]):.2f} s' if self.adv_lat else ''),
                  'W/S A/D Space  +/- zoom  E/0-9 hop  ESC ends   black = your roll-out   thick red = DTPP executes   thin cyan = DTPP tree (opacity = score)   orange = others as predicted given that branch, dots = 1 s ticks, big dot = 8 s end (fainter = given next-best branches)   green = human'])
        view.end_overlay(); view.panel(self.live.rows())
        if a.snapshot and abs(self.step * DT - a.selftest * 0.5) < DT / 2: import pygame; pygame.image.save(view.screen, a.snapshot)
        view.flip(a.fps)
        return traj


keys = KeyState(); m = scenario.map_api; expert = np.array([[s.center.x, s.center.y] for s in scenario.get_expert_ego_trajectory()])
TL_COL = {'RED': (214, 39, 40), 'GREEN': (44, 160, 44), 'YELLOW': (255, 127, 14)}
dtpp_planner = None
if a.driver == 'dtpp' or a.advisor == 'dtpp' or a.npcs_dtpp:
    import torch; torch.set_grad_enabled(False); from planner import Planner
    dtpp_planner = Planner(model_path='base_model.pth', device='cuda')
inner = KeyboardPlanner(keys) if a.driver == 'keyboard' else dtpp_planner
advisor = dtpp_planner if (a.driver == 'keyboard' and a.advisor == 'dtpp') else None
view = TopDown('nuPlan ' + ('keyboard drive' if a.driver == 'keyboard' else 'DTPP drives') + '  + live score', ppm=a.ppm)
live = NuPlanLive(expert, DT); sel = [0]
cars = spawn_cars(m, scenario.initial_ego_state, a.npcs_dtpp, 'base_model.pth', scenario.get_time_point(0).time_us) if a.npcs_dtpp else []
if cars: print(f'{len(cars)} DTPP cars spawned; keys 1-{len(cars)} hop onto them, 0 back to the ego', flush=True)
planner = LivePlanner(inner, advisor, keys, view, live, cars=cars, sel=sel, ego_dtpp=dtpp_planner)
if a.traffic:
    e0 = scenario.initial_ego_state; cl = Centreline(expert); offs = [o for o in (0.0, 3.5, -3.5) if m.is_in_layer(Point2D(*cl.pose(cl.project(e0.center.x, e0.center.y) + 10.0, o)[:2]), SemanticMapLayer.DRIVABLE_AREA)]
    tm = SimpleTM(cl, offs or [0.0], a.traffic, cl.project(e0.center.x, e0.center.y), float(np.hypot(e0.dynamic_car_state.rear_axle_velocity_2d.x, e0.dynamic_car_state.rear_axle_velocity_2d.y)), seed=a.index, wheelbase=VP.wheel_base)
    planner.tm = tm; obs = TrafficObservation(scenario, tm, keys, sel); print(f'traffic mode: {a.traffic} simple cars in lanes {offs}, you hold car 0, E hops; DTPP drives the ego', flush=True)
elif cars:
    obs = MultiCarObservation(scenario, cars, keys, sel, replan_every=a.npc_replan, keep_log_agents=not a.no_log_agents)
elif a.chaos:
    from nuplan_chaos import ChaosObservation; from chaos_scripts import ChaosScripts
    obs = ChaosObservation(scenario, list(ChaosScripts.KINDS) if a.chaos == 'all' else a.chaos.split(','), keep_log_agents=not a.no_log_agents)
elif a.agents == 'idm':
    obs = IDMAgents(target_velocity=10, min_gap_to_lead_agent=1.0, headway_time=1.5, accel_max=1.0, decel_max=2.0, scenario=scenario, open_loop_detections_types=['PEDESTRIAN', 'BARRIER', 'CZONE_SIGN', 'TRAFFIC_CONE', 'GENERIC_OBJECT'])
else: obs = TracksObservation(scenario)
if controller == 'lqr':
    tracker = LQRTracker(q_longitudinal=[10.0], r_longitudinal=[1.0], q_lateral=[1.0, 10.0, 0.0], r_lateral=[1.0], discretization_time=0.1, tracking_horizon=10, jerk_penalty=1e-4, curvature_rate_penalty=1e-2, stopping_proportional_gain=0.5, stopping_velocity=0.2)
    ego_controller = TwoStageController(scenario, tracker, KinematicBicycleModel(VP))
else: ego_controller = PerfectTrackingController(scenario)
# ---- nuPlan's metric engine + aggregator, exactly as DTPP's test.py wires them (experiment = closed-loop with the chosen agents)
experiment = 'closed_loop_reactive_agents' if a.agents == 'idm' and not a.chaos else 'closed_loop_nonreactive_agents'
out_dir = f"testing_log/{experiment}/live_{a.driver}/{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"; metric_dir = 'metrics'; agg_dir = 'aggregator_metric'
engine = build_metrics_engine(experiment, out_dir, metric_dir)
main_cb = MultiMainCallback([MetricFileCallback(metric_file_output_path=f'{out_dir}/{metric_dir}', scenario_metric_paths=[f'{out_dir}/{metric_dir}'], delete_scenario_metric_files=True),
                             MetricAggregatorCallback(f'{out_dir}/{metric_dir}', build_metrics_aggregators(experiment, out_dir, agg_dir))])
main_cb.on_run_simulation_start()
sim = Simulation(simulation_setup=SimulationSetup(time_controller=StepSimulationTimeController(scenario), observations=obs, ego_controller=ego_controller, scenario=scenario), callback=MultiCallback([MetricCallback(metric_engine=engine)]))
report = SimulationRunner(sim, planner).run()
main_cb.on_run_simulation_end()
import pygame; pygame.quit()
s = live.scores()
print(f'=== {a.driver} drove {planner.step * DT:.1f} s, {planner.dist:.0f} m; wall {time.time() - planner.t_wall:.1f} s' + (f'; DTPP mean {np.mean(planner.lat):.2f} s/plan' if a.driver == 'dtpp' else '') + f'; live metrics {1000 * np.mean(planner.metric_lat):.1f} ms/step', flush=True)
print(f'live panel at the end: score {s["score"]:.2f} | collision {s["collision"]:.1f} drivable {s["drivable"]:.0f} direction {s["direction"]:.1f} progress {s["progress"]:.2f} ttc {s["ttc"]:.0f} speed {s["speed"]:.2f} comfort {s["comfort"]:.0f}', flush=True)
try:
    import pandas as pd
    f = sorted(glob.glob(f'{out_dir}/{agg_dir}/*.parquet'))[-1]; df = pd.read_parquet(f); row = df[df.scenario == 'final_score'].iloc[0]
    cols = ['score', 'no_ego_at_fault_collisions', 'drivable_area_compliance', 'driving_direction_compliance', 'ego_is_making_progress', 'ego_progress_along_expert_route', 'time_to_collision_within_bound', 'speed_limit_compliance', 'ego_is_comfortable']
    print('OFFICIAL nuPlan metrics (devkit engine, this run):'); [print(f'  {c:36s} {float(row[c]):.2f}') for c in cols if c in row]
except Exception as e: print('official metrics unavailable:', e)
sys.stdout.flush(); os._exit(0)
