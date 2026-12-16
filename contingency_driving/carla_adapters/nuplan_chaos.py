"""nuPlan observation that adds scripted chaos cars (chaos_scripts.py) around the ego on top of the log's replayed agents.
Plugged into nuPlan's own closed-loop simulation (TwoStageController ego) by run_dtpp_nuplan.py --chaos.
"""
from typing import Type
import numpy as np
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.observation.abstract_observation import AbstractObservation
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from chaos_scripts import Centreline, ChaosScripts, CAR_L, CAR_W


class ChaosObservation(AbstractObservation):
    def __init__(self, scenario, kinds=None, keep_log_agents=True, clear_radius=12.0):
        self.scenario = scenario; self.kinds = kinds; self.keep = keep_log_agents; self.clear_radius = clear_radius
        ex = np.array([[s.center.x, s.center.y] for s in scenario.get_expert_ego_trajectory()])
        self.cl = Centreline(ex); self.scripts = None; self.it = 0; self.t0 = None; self.last_t = None; self.cars = []

    def reset(self): self.it = 0; self.scripts = None; self.cars = []
    def observation_type(self) -> Type[Observation]: return DetectionsTracks
    def initialize(self): pass

    def _agents(self, timestamp_us):
        out = []
        for i, (x, y, h, v, vx, vy, kind) in enumerate(self.cars):
            box = OrientedBox(StateSE2(x, y, h), CAR_L, CAR_W, 1.6)
            out.append(Agent(TrackedObjectType.VEHICLE, box, StateVector2D(vx, vy), SceneObjectMetadata(timestamp_us, f'chaos_{kind}', 9000 + i, f'chaos_{kind}')))
        return out

    def get_observation(self) -> DetectionsTracks:
        base = self.scenario.get_tracked_objects_at_iteration(self.it).tracked_objects if self.keep else []
        chaos = self._agents(self.scenario.get_time_point(self.it).time_us)
        if chaos and base:   # drop replayed cars that would sit inside a scripted one
            cxy = np.array([[a.center.x, a.center.y] for a in chaos])
            base = [o for o in base if np.min(np.linalg.norm(cxy - [o.center.x, o.center.y], axis=1)) > self.clear_radius]
        return DetectionsTracks(TrackedObjects(list(base) + chaos))

    def update_observation(self, iteration, next_iteration, history):
        ego, _ = history.current_state; t = next_iteration.time_s
        if self.t0 is None: self.t0 = iteration.time_s; self.last_t = iteration.time_s; self.scripts = ChaosScripts(self.cl, self.kinds)
        dt = max(1e-3, t - self.last_t); self.last_t = t
        s = self.cl.project(ego.center.x, ego.center.y); v = float(np.hypot(ego.dynamic_car_state.rear_axle_velocity_2d.x, ego.dynamic_car_state.rear_axle_velocity_2d.y))
        self.cars = self.scripts.step(t - self.t0, s, v, dt); self.it = next_iteration.index
