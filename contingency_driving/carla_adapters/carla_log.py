"""Load a CARLA free-roam log (RIFT/scripts/freeroam.py --log, the same .npz the QCNet tools read) into dense arrays in
the right-handed frame: log[k, j] = (x, y, heading, vx, vy), role[k, j] (1 ego, 2 policy-driven, 0 traffic manager),
ext[j] = (half length, half width). 10 Hz."""
import math
import numpy as np


def load_log(path: str, dt_out: float = 0.1):
    z = np.load(path); rows = z['rows']; dt = float(z['dt']); sub = int(round(dt_out / dt))
    ids = np.unique(rows[:, 1]).astype(int); id_to_j = {i: j for j, i in enumerate(ids)}
    ticks = np.unique(rows[:, 0]).astype(int); ticks = ticks[ticks % sub == 0]; t_to_k = {t: k for k, t in enumerate(ticks)}
    T, N = len(ticks), len(ids)
    log = np.full((T, N, 5), np.nan, np.float32); role = np.zeros((T, N), np.int8); ext = np.zeros((N, 2))
    for r in rows:
        t = int(r[0])
        if t not in t_to_k: continue
        k, j = t_to_k[t], id_to_j[int(r[1])]
        log[k, j] = (r[2], -r[3], -math.radians(r[4]), r[5], -r[6]); role[k, j] = int(r[9]); ext[j] = (r[7], r[8])
    ego_j = int(np.argmax((role == 1).sum(0)))
    return dict(log=log, role=role, ext=ext, ids=ids, ego_j=ego_j, dt=dt_out, T=T, N=N)
