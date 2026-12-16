"""Drive the ego yourself inside nuPlan's closed-loop simulation (keyboard), optionally with DTPP as an advisor.

    ~/miniconda3/envs/nuplan/bin/python contingency_driving/carla_adapters/nuplan_drive.py --types high_magnitude_speed --duration 40 --agents idm --advisor dtpp [--chaos all]

What is nuPlan's: the scenario (real Las Vegas log + HD map + traffic lights), the other agents (replayed log or reactive IDM),
the ego controller (perfect tracking of the planned trajectory, as in open-loop nuPlan), the simulation stepping (10 Hz).
What is ours: KeyboardPlanner, an AbstractPlanner whose "plan" is a 1.2 s kinematic-bicycle roll-out of your pedal/steer
inputs, so the simulator treats you like any planner; the pygame top-down view; optional chaos cars (nuplan_chaos.py);
optional DTPP advisor (their planner run on the same inputs every --advisor-every ticks, its trajectory drawn in red).
Rates: simulation and keyboard 10 Hz in simulation time (nuPlan's 0.1 s step), rendered at real time without the advisor;
DTPP needs ~0.3 s per plan, so with --advisor dtpp it is evaluated every 3rd tick and wall-clock runs at ~0.7x (about 7 Hz).
"""
import argparse, contextlib, io, math, os, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__)); DTPP = os.path.abspath(os.path.join(HERE, '..', 'DTPP')); NUP = os.path.abspath(os.path.join(HERE, '..', 'nuplan', 'hf', 'nuplan_data'))
sys.path.insert(0, HERE); sys.path.insert(0, DTPP); os.chdir(DTPP)
os.environ.setdefault('NUPLAN_DATA_ROOT', NUP); os.environ.setdefault('NUPLAN_MAPS_ROOT', os.path.join(NUP, 'maps')); os.environ.setdefault('NUPLAN_EXP_ROOT', os.path.join(DTPP, 'testing_log'))
import numpy as np
from shapely.geometry import Polygon as ShPoly
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint, Point2D
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.controller.perfect_tracking import PerfectTrackingController
from nuplan.planning.simulation.observation.tracks_observation import TracksObservation
from nuplan.planning.simulation.observation.idm_agents import IDMAgents
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import StepSimulationTimeController
from nuplan.planning.simulation.simulation import Simulation
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioMapping
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from common_utils import get_scenario_map, get_filter_parameters  # DTPP's
from drive_common import KeyState, TopDown, bicycle_step

ap = argparse.ArgumentParser()
ap.add_argument('--types', default='high_magnitude_speed'); ap.add_argument('--index', type=int, default=0, help='which of the matching scenarios')
ap.add_argument('--duration', type=float, default=40.0, help='seconds of log to drive (the scenario is cut to this length)')
ap.add_argument('--agents', default='idm', choices=['replay', 'idm'], help='other cars: replay the log or reactive IDM drivers')
ap.add_argument('--chaos', default='', help='scripted chaos cars (all | comma list), see chaos_scripts.py'); ap.add_argument('--no_log_agents', action='store_true')
ap.add_argument('--advisor', default='none', choices=['none', 'dtpp']); ap.add_argument('--advisor-every', type=int, default=3)
ap.add_argument('--fps', type=float, default=10.0); ap.add_argument('--ppm', type=float, default=7.0, help='pixels per metre')
ap.add_argument('--selftest', type=float, default=0.0, help='headless: hold the throttle for N seconds and exit (no window)'); ap.add_argument('--snapshot', default='', help='save a frame (png) halfway through a selftest')
a = ap.parse_args()
if a.selftest: os.environ['SDL_VIDEODRIVER'] = 'dummy'
DT = 0.1; VP = get_pacifica_parameters()

# ---- scenario (duration overridden)
smap = get_scenario_map()
for k in smap: smap[k] = [float(a.duration), -3.0]
builder = NuPlanScenarioBuilder(os.path.join(NUP, 'nuplan-v1.1', 'splits', 'mini'), os.path.join(NUP, 'maps'), None, None, 'nuplan-maps-v1.0', scenario_mapping=ScenarioMapping(scenario_map=smap, subsample_ratio_override=0.5))
params = list(get_filter_parameters(None, None)); params[0] = a.types.split(',')
scenarios = builder.get_scenarios(ScenarioFilter(*params), SingleMachineParallelExecutor(use_process_pool=False))
assert scenarios, 'no scenario of that type in the mini log'; scenario = scenarios[min(a.index, len(scenarios) - 1)]
print(f'{len(scenarios)} scenarios of {a.types}; driving #{a.index}: {scenario.scenario_type} {scenario.token} ({scenario.get_number_of_iterations()} steps of {DT} s)', flush=True)


class KeyboardPlanner(AbstractPlanner):
    def __init__(self, keys): self.keys = keys; self.steer_angle = 0.0
    def name(self): return 'keyboard'
    def observation_type(self): return DetectionsTracks
    def initialize(self, initialization): self.init = initialization
    def compute_planner_trajectory(self, current_input):
        ego, _ = current_input.history.current_state; k = self.keys
        x, y, yaw = ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading; v = ego.dynamic_car_state.rear_axle_velocity_2d.x
        acc = 3.0 * k.throttle - 6.0 * k.brake - (8.0 if k.handbrake else 0.0) - 0.15 - 0.004 * v * v          # pedals + rolling/air drag
        if v < 0.05 and acc < 0: acc = 0.0
        self.steer_angle = k.steer * 0.45 * (1.0 / (1.0 + 0.08 * v))                                             # less tyre angle at speed
        t0 = ego.time_point.time_us; states = [ego]
        for i in range(1, 13):
            x, y, yaw, v = bicycle_step(x, y, yaw, v, acc, self.steer_angle, DT, VP.wheel_base)
            states.append(EgoState.build_from_rear_axle(StateSE2(x, y, yaw), StateVector2D(v, 0.0), StateVector2D(acc, 0.0), self.steer_angle, TimePoint(int(t0 + i * DT * 1e6)), VP))
        return InterpolatedTrajectory(states)


keys = KeyState(); planner = KeyboardPlanner(keys)
if a.chaos:
    from nuplan_chaos import ChaosObservation; from chaos_scripts import ChaosScripts
    obs = ChaosObservation(scenario, list(ChaosScripts.KINDS) if a.chaos == 'all' else a.chaos.split(','), keep_log_agents=not a.no_log_agents)
elif a.agents == 'idm':
    obs = IDMAgents(target_velocity=10, min_gap_to_lead_agent=1.0, headway_time=1.5, accel_max=1.0, decel_max=2.0, scenario=scenario, open_loop_detections_types=['PEDESTRIAN', 'BARRIER', 'CZONE_SIGN', 'TRAFFIC_CONE', 'GENERIC_OBJECT'])
else: obs = TracksObservation(scenario)
sim = Simulation(simulation_setup=SimulationSetup(time_controller=StepSimulationTimeController(scenario), observations=obs, ego_controller=PerfectTrackingController(scenario), scenario=scenario), callback=MultiCallback([]))
init = sim.initialize(); planner.initialize(init)
advisor = None
if a.advisor == 'dtpp':
    import torch; torch.set_grad_enabled(False); from planner import Planner
    advisor = Planner(model_path='base_model.pth', device='cuda'); advisor.initialize(init)

m = scenario.map_api; expert = np.array([[s.center.x, s.center.y] for s in scenario.get_expert_ego_trajectory()])
view = TopDown('nuPlan keyboard drive' + (' + DTPP advisor' if advisor else ''), ppm=a.ppm); cache = {}
def map_cells(cx, cy):
    key = (round(cx / 40), round(cy / 40))
    if key not in cache:
        objs = m.get_proximal_map_objects(Point2D(cx, cy), 140.0, [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR, SemanticMapLayer.CROSSWALK])
        lanes = objs[SemanticMapLayer.LANE] + objs[SemanticMapLayer.LANE_CONNECTOR]
        cache[key] = ([np.array(o.polygon.exterior.coords) for o in lanes], [np.array([[p.x, p.y] for p in o.baseline_path.discrete_path]) for o in lanes], [np.array(o.polygon.exterior.coords) for o in objs[SemanticMapLayer.CROSSWALK]])
    return cache[key]

contacts = 0; in_contact = False; adv_pts = None; adv_lat = []; t_wall = time.time(); step = 0; dist = 0.0; last_xy = None
adv_thread = None   # (a background-thread advisor aborted the process: DTPP's planner and the simulator share GEOS/torch objects)
TL_COL = {'RED': (214, 39, 40), 'GREEN': (44, 160, 44), 'YELLOW': (255, 127, 14)}
while sim.is_simulation_running():
    pin = sim.get_planner_input(); ego, det = pin.history.current_state
    if a.selftest: keys.throttle = 1.0 if step * DT < a.selftest * 0.7 else 0.0; keys.brake = 0.0 if step * DT < a.selftest * 0.7 else 1.0; keys.steer = 0.0
    else: keys.poll(DT)
    if keys.quit or (a.selftest and step * DT >= a.selftest): break
    traj = planner.compute_trajectory(pin)
    if advisor is not None and step % a.advisor_every == 0:
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()): adv = advisor.compute_trajectory(pin)
        adv_lat.append(time.time() - t0); adv_pts = np.array([[s.center.x, s.center.y] for s in adv.get_sampled_trajectory()])
    sim.propagate(traj); step += 1
    # ---- render
    cx, cy, yaw = ego.center.x, ego.center.y, ego.center.heading; view.set_view(cx, cy, yaw, keys.zoom); view.screen.fill((238, 238, 234))
    lanes, bases, cws = map_cells(cx, cy)
    for p in lanes: view.poly(p, (216, 216, 216)); view.poly(p, (195, 195, 195), 1)
    for b in bases: view.line(b, (180, 180, 180), 1, dashed=True)
    for p in cws: view.poly(p, (235, 222, 180))
    j = int(np.argmin(np.linalg.norm(expert - [cx, cy], axis=1))); view.line(expert[j:], (44, 160, 44), 2)
    for tl in pin.traffic_light_data:
        try: lc = m.get_map_object(str(tl.lane_connector_id), SemanticMapLayer.LANE_CONNECTOR); view.line(np.array([[p.x, p.y] for p in lc.baseline_path.discrete_path]), TL_COL.get(tl.status.name, (150, 150, 150)), 3)
        except Exception: pass
    ego_poly = ShPoly([[p.x, p.y] for p in ego.car_footprint.oriented_box.all_corners()]); hit = False
    for o in det.tracked_objects:
        col = (255, 127, 14) if str(o.track_token).startswith('chaos') else ((31, 119, 180) if o.tracked_object_type.name == 'VEHICLE' else (148, 103, 189))
        view.box(o.center.x, o.center.y, o.center.heading, o.box.length, o.box.width, col)
        if o.tracked_object_type.name == 'VEHICLE' and ego_poly.intersects(ShPoly([[p.x, p.y] for p in o.box.all_corners()])): hit = True
    if hit and not in_contact: contacts += 1
    in_contact = hit
    if adv_pts is not None: view.line(adv_pts, (214, 39, 40), 3)
    own = np.array([[s.center.x, s.center.y] for s in traj.get_sampled_trajectory()]); view.line(own, (40, 40, 40), 2)
    view.box(cx, cy, yaw, VP.length, VP.width, (220, 60, 60) if not hit else (255, 0, 0))
    v = ego.dynamic_car_state.rear_axle_velocity_2d.x
    if last_xy is not None: dist += math.hypot(cx - last_xy[0], cy - last_xy[1])
    last_xy = (cx, cy)
    view.hud([f'nuPlan keyboard drive  t = {step * DT:5.1f} s   {v * 3.6:4.0f} km/h   contacts {contacts}   agents: {a.agents if not a.chaos else "replay + chaos"}' + (f'   DTPP advisor {np.mean(adv_lat[-5:]):.2f} s/plan' if adv_lat else ''),
              'W/S throttle-brake  A/D steer  Space handbrake  +/- zoom  ESC quit   black = your 1.2 s roll-out   red = what DTPP would do   green = the human driver   coloured lanes = traffic lights'])
    if a.snapshot and abs(step * DT - a.selftest * 0.5) < DT / 2: import pygame; pygame.image.save(view.screen, a.snapshot)
    view.flip(a.fps)
import pygame; pygame.quit()
print(f'=== drove {step * DT:.1f} s, {dist:.0f} m, {contacts} contacts; wall {time.time() - t_wall:.1f} s = {step * DT / max(1e-6, time.time() - t_wall):.2f}x real time' + (f'; DTPP advisor mean {np.mean(adv_lat):.2f} s' if adv_lat else ''), flush=True)
sys.stdout.flush(); os._exit(0)   # skip interpreter teardown (torch/nuPlan worker threads abort on exit)
