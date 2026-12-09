#!/usr/bin/env python
"""Offline bird's-eye trip map + score timeline from an attention_drive.py log.
  python trip_map.py logs/attention_YYYYMMDD_HHMMSS.csv [--out fig.png]
Left: road network (grey) with the driven trail coloured by context risk, event starts marked, start/end.
Right: scene demand D vs attention supply S, risk with the theta0 tolerance line, and the attention score over time."""
import argparse, csv, json, os, sys
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
ap = argparse.ArgumentParser(); ap.add_argument('csv'); ap.add_argument('--out', default=''); a = ap.parse_args()
rows = list(csv.DictReader(open(a.csv)))
if not rows: sys.exit('empty log')
f = lambda k, d=np.nan: np.array([float(r[k]) if r.get(k, '') != '' else d for r in rows])
t, x, y, D, S, risk, score, ev = f('sim_t'), f('x'), f('y'), f('D'), f('S'), f('risk'), f('att_score'), f('event', 0)
zone = [r['zone'] for r in rows]; km = f('km')[-1]; raw = f('att_score_raw')[-1]
fig, (axm, axt) = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={'width_ratios': [1, 1.1]})
mp = a.csv.replace('.csv', '_map.json')
if os.path.exists(mp):
    wp = np.array(json.load(open(mp))['wp']); axm.scatter(wp[:, 0], wp[:, 1], s=1, c='#bbbbbb', zorder=1)
pts = np.c_[x, y].reshape(-1, 1, 2); segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
lc = LineCollection(segs, cmap='RdYlGn_r', norm=plt.Normalize(0, 0.6), linewidths=3, zorder=3); lc.set_array(risk[:-1]); axm.add_collection(lc)
starts = np.where(np.diff(ev, prepend=0) > 0)[0]
axm.scatter(x[starts], y[starts], s=90, facecolors='none', edgecolors='red', linewidths=2, zorder=4, label=f'{len(starts)} risk events')
axm.scatter(x[0], y[0], s=80, c='blue', marker='o', zorder=5, label='start'); axm.scatter(x[-1], y[-1], s=100, c='black', marker='*', zorder=5, label='end')
pad = 40; axm.set_xlim(x.min() - pad, x.max() + pad); axm.set_ylim(y.max() + pad, y.min() - pad)   # CARLA y points down on screen
axm.set_aspect('equal'); axm.set_xlabel('x [m]'); axm.set_ylabel('y [m]'); axm.legend(loc='upper right')
cb = fig.colorbar(lc, ax=axm, fraction=0.04, pad=0.02); cb.set_label('context risk  (D - S + beta z)')
on = np.mean([z == 'ROAD' for z in zone]) * 100
axm.set_title(f"Bird's-eye trail coloured by attention risk  |  {km:.2f} km, eyes on road {on:.0f}%, final score {score[-1]:.1f} (raw per-100 km formula: {raw:.0f})")
axt.remove(); gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.1], hspace=0.35); ax1 = fig.add_subplot(gs[0, 1]); ax2 = fig.add_subplot(gs[1, 1], sharex=ax1); ax3 = fig.add_subplot(gs[2, 1], sharex=ax1)
ax1.plot(t, D, color='#d62728', label='scene demand D'); ax1.plot(t, S, color='#1f77b4', label='attention supply S'); ax1.set_ylim(0, 1.05); ax1.legend(loc='upper right', ncol=2); ax1.set_title('demand vs supply')
ax2.fill_between(t, 0, risk, color='#ff7f0e', alpha=0.5); ax2.axhline(0.2, color='k', ls='--', lw=1, label='theta0 = 0.2'); ax2.set_ylim(0, 1.05); ax2.legend(loc='upper right'); ax2.set_title('risk = clip(D - S + beta z); shaded above theta0 costs 20 pts / risk-second')
off = np.array([z not in ('ROAD', 'NO_TRACKER') for z in zone], float); ax2.fill_between(t, 0, off * 0.08, color='grey', alpha=0.6, label='eyes off road', step='mid')
ax3.plot(t, score, color='#2ca02c', lw=2); ax3.set_ylim(0, 102); ax3.set_title('attention score (100 - net points, km floor)'); ax3.set_xlabel('sim time [s]')
out = a.out or a.csv.replace('.csv', '_map.png'); fig.savefig(out, dpi=110, bbox_inches='tight')
print(f'{out}\n{km:.2f} km, {len(starts)} events, eyes on road {on:.0f}%, final score {score[-1]:.1f}, raw {raw:.0f}')
