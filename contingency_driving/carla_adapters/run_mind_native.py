"""Run MIND's own Argoverse 2 closed-loop demo (their run_sim.py, unmodified) under a NumPy that removed the aliases Theano 1.0.5 reads.
    ~/miniconda3/envs/mind/bin/python contingency_driving/carla_adapters/run_mind_native.py --config configs/demo_1.json
"""
import os, sys, runpy
import numpy as np
for _n, _t in (('bool', bool), ('int', int), ('float', float), ('complex', complex), ('object', object)):
    if not hasattr(np, _n): setattr(np, _n, _t)
MIND = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'MIND')); os.chdir(MIND); sys.path.insert(0, MIND)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get('MIND_PARALLEL'):   # MIND_PARALLEL=4: same algorithm, trajectory trees solved in 4 worker processes (mind_parallel.py)
    import mind_parallel; mind_parallel.patch_mindagent(int(os.environ['MIND_PARALLEL']), MIND)
sys.argv = ['run_sim.py'] + sys.argv[1:]; runpy.run_path('run_sim.py', run_name='__main__')
