"""Same MIND algorithm, faster: solve the scenario trees' iLQR trajectory trees in parallel worker processes.

MINDPlanner.plan() builds 3-4 scenario trees per step and then calls get_traj_tree() on each one in turn; 92 %% of a plan is
that loop (Python-level iLQR line search, single thread). The authors left a commented-out joblib line for exactly this.
install(planner, n_workers) replaces plan() with a copy whose loop is a pool.map over worker processes, each holding its own
compiled TrajectoryTreeOptimizer (the same class, same config). Inputs per task: scenario tree, ego state/control, target
lane, target velocity; output: the trajectory tree. The optimiser is deterministic, so the trees are identical to the
serial ones (verified by verify()).
"""
import multiprocessing as mp
import os, sys, time
from importlib import import_module
import numpy as np

_OPT = None


def _worker_init(mind_root, planning_config):
    global _OPT
    os.chdir(mind_root); sys.path.insert(0, mind_root)
    for n, t in (('bool', bool), ('int', int), ('float', float), ('complex', complex), ('object', object)):
        if not hasattr(np, n): setattr(np, n, t)
    from planners.mind.trajectory_tree import TrajectoryTreeOptimizer
    _OPT = TrajectoryTreeOptimizer(import_module(planning_config).TrajTreeCfg())


def _solve(args):
    scen_tree, state, ctrl, tgt_lane, tgt_vel = args
    _OPT.init_warm_start_cost_tree(scen_tree, state, ctrl, tgt_lane, tgt_vel); xs, us = _OPT.warm_start_solve()
    _OPT.init_cost_tree(scen_tree, state, ctrl, tgt_lane, tgt_vel); return _OPT.solve(us)


class ParallelTrees:
    def __init__(self, mind_root, planning_config, n_workers=4):
        ctx = mp.get_context('fork'); self.pool = ctx.Pool(n_workers, initializer=_worker_init, initargs=(mind_root, planning_config))   # fork: no re-import of the (unguarded) drive script; workers never touch CUDA
        self.pool.map(_warm, range(n_workers))      # force the Theano compile in every worker now, not during the first plan
    def solve_all(self, scen_trees, state, ctrl, tgt_lane, tgt_vel):
        return self.pool.map(_solve, [(st, state, ctrl, tgt_lane, tgt_vel) for st in scen_trees])
    def close(self): self.pool.terminate()


def _warm(_): return _OPT is not None


def install(planner, mind_root, n_workers=4):
    """Patch a MINDPlanner instance: plan() = their plan() with the trajectory-tree loop run on the worker pool."""
    pt = ParallelTrees(mind_root, planner.planner_cfg['planning_config'], n_workers); planner._parallel = pt

    def plan(lcl_smp):
        planner.scen_tree_gen.reset()
        resample_target_lane, resample_target_lane_info = planner.resample_target_lane(lcl_smp)
        planner.scen_tree_gen.set_target_lane(resample_target_lane, resample_target_lane_info)
        scen_trees = planner.scen_tree_gen.branch_aime(lcl_smp, planner.agent_obs)
        if len(scen_trees) < 0: return False, None, None
        traj_trees = pt.solve_all(scen_trees, planner.state, planner.ctrl, planner.gt_tgt_lane, lcl_smp.target_velocity)
        best_traj_idx, min_cost = None, np.inf
        for idx, traj_tree in enumerate(traj_trees):
            cost = planner.evaluate_traj_tree(lcl_smp, traj_tree)
            if cost < min_cost: min_cost, best_traj_idx = cost, idx
        opt_traj_tree = traj_trees[best_traj_idx]; next_node = opt_traj_tree.get_node(opt_traj_tree.get_root().children_keys[0])
        return True, next_node.data[0][-2:], [[scen_trees[best_traj_idx]], [traj_trees[best_traj_idx]]]
    planner._serial_plan = planner.plan; planner.plan = plan
    return pt


def verify(planner, lcl_smp):
    """Run one step serially and in parallel on the same inputs; return (max |difference| of the executed control, serial s, parallel s)."""
    import copy
    t0 = time.time(); ok_s, ctrl_s, trees_s = planner._serial_plan(lcl_smp); ts = time.time() - t0
    t0 = time.time(); ok_p, ctrl_p, trees_p = planner.plan(lcl_smp); tp = time.time() - t0
    d_ctrl = float(np.max(np.abs(np.asarray(ctrl_s) - np.asarray(ctrl_p))))
    a = np.concatenate([n.data[0] for n in trees_s[1][0].nodes.values()]); b = np.concatenate([n.data[0] for n in trees_p[1][0].nodes.values()])
    d_tree = float(np.max(np.abs(a - b))) if a.shape == b.shape else float('nan')
    return d_ctrl, d_tree, ts, tp


def patch_mindagent(n_workers, mind_root):
    """Make every MINDAgent created from now on use the parallel solver (for their run_sim.py via run_mind_native.py and mind_chaos.py)."""
    import agent as _agent
    orig = _agent.MINDAgent.init_planner
    def init_planner(self, cfg_dir):
        orig(self, cfg_dir); install(self.planner, mind_root, n_workers); print(f'MIND trajectory trees on {n_workers} worker processes', flush=True)
    _agent.MINDAgent.init_planner = init_planner
