"""MIND in its own Argoverse 2 simulator with scripted chaos cars (chaos_scripts.py) added around the AV.

    ~/miniconda3/envs/mind/bin/python contingency_driving/carla_adapters/mind_chaos.py --config configs/demo_1.json --chaos all

Their Simulator (run_sim, renderer) is used unchanged; the scripted cars are extra NonReactiveAgent-compatible objects whose
state is produced on line from the AV's current position (lane frame on the AV's logged path), so they react to where MIND
actually drives. The script clock starts when MIND takes over (the config's enable_timestep).
Note: their renderer is a multiprocessing 'spawn' pool that pickles the Simulator (agents included) and re-imports this file,
so the agent classes live at module level and all work sits under the __main__ guard.
"""
import argparse, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); MIND = os.path.abspath(os.path.join(HERE, '..', 'MIND'))
sys.path.insert(0, HERE); sys.path.insert(0, MIND); os.chdir(MIND)
import numpy as np
for _n, _t in (('bool', bool), ('int', int), ('float', float), ('complex', complex), ('object', object)):
    if not hasattr(np, _n): setattr(np, _n, _t)
from av2.datasets.motion_forecasting.data_schema import ObjectType
from simulator import Simulator
from agent import NonReactiveAgent, MINDAgent
from common.bbox import VehicleBBox
from chaos_scripts import Centreline, ChaosScripts

COORD = None   # set in main(); the render workers never step agents, so they do not need it


class Coordinator:
    """Advances the shared scripts once per simulator tick (the first scripted car to step in a tick does it)."""
    def __init__(self, n, cl, av, scripts, t_enable): self.n = n; self.cl = cl; self.av = av; self.scripts = scripts; self.t_enable = t_enable; self.calls = 0; self.t = 0.0; self.states = None
    def tick(self, dt):
        if self.calls % self.n == 0:
            s = self.cl.project(self.av.state[0], self.av.state[1]); v = float(self.av.state[2])
            self.states = self.scripts.step(max(0.0, self.t - self.t_enable), s, v, dt); self.t += dt
        self.calls += 1; return self.states


class ScriptedAgent(NonReactiveAgent):
    def __init__(self, idx, kind):
        super().__init__(); self.idx = idx; self.id = f'chaos_{kind}'; self.type = ObjectType.VEHICLE; self.bbox = VehicleBBox(); self.clr = ('orange', 'darkorange')
        self.timestep = 0.0; self.state = np.zeros(4, np.float32); self._live = False
    def is_valid(self): return self._live
    def step(self): pass
    def update_state(self, dt):
        st = COORD.tick(dt) if COORD is not None else None
        if st is None: return
        x, y, h, v, vx, vy, kind = st[self.idx]; self.state = np.array([x, y, v, h], np.float32); self.timestep += dt; self._live = True


def main():
    global COORD
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--chaos', default='all'); ap.add_argument('--no_log_agents', action='store_true')
    a = ap.parse_args(); kinds = list(ChaosScripts.KINDS) if a.chaos == 'all' else a.chaos.split(',')
    if os.environ.get('MIND_PARALLEL'): import mind_parallel; mind_parallel.patch_mindagent(int(os.environ['MIND_PARALLEL']), MIND)
    sim = Simulator(a.config); sim.sim_name += '_chaos'; sim.output_dir = sim.output_dir.rstrip('/') + '_chaos/'
    sim.init_sim()
    av = next(x for x in sim.agents if isinstance(x, MINDAgent)); t_enable = float(av.enable_timestep)
    cl = Centreline(np.asarray(av.traj_info[0], float)[:, :2]); scripts = ChaosScripts(cl, kinds)
    if a.no_log_agents: sim.agents = [x for x in sim.agents if not isinstance(x, NonReactiveAgent) or isinstance(x, MINDAgent)]
    COORD = Coordinator(len(kinds), cl, av, scripts, t_enable)
    chaos = [ScriptedAgent(i, k) for i, k in enumerate(kinds)]; sim.agents += chaos
    for ag in chaos: ag.update_state(0.0)      # prime the states so the cars are drawn from frame 0
    print(f'{len(sim.agents)} agents incl. {len(kinds)} scripted ({",".join(kinds)}); MIND takes over at {t_enable:.1f}s; output {sim.output_dir}', flush=True)
    sim.run_sim(); sim.render_video(); print('=== done', sim.output_dir, flush=True)


if __name__ == '__main__':
    main()
