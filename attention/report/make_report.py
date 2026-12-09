"""Builds deliverable3_visuals.pdf: every figure for Part 3.1-3.3 of the 12-830 Deliverable 3 (equations left blank)."""
import csv, glob, os, collections, textwrap, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__)); ATT = os.path.dirname(HERE); PV = os.path.join(ATT, 'preview'); LG = os.path.join(ATT, 'logs')
OUT = os.path.join(HERE, 'deliverable3_visuals.pdf'); PAGE = (13.33, 7.5)
REAL = os.path.join(LG, 'attention_20261121_171218.csv'); SIM = os.path.join(LG, 'attention_20261121_171016.csv')
img = lambda p: plt.imread(p)
W = lambda t, n: textwrap.fill(t, n)
def page(title, sub=''):
    fig = plt.figure(figsize=PAGE); fig.text(0.03, 0.955, W(title, 120), fontsize=14, weight='bold', va='center')
    if sub: fig.text(0.03, 0.912, W(sub, 210), fontsize=8.5, color='#444', va='center')
    return fig
def box(ax, x, y, w, h, text, fc='#eef3fb', ec='#2b5797', fs=8.5, weight='normal', style='round,pad=0.02,rounding_size=0.02'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=1.4)); ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, weight=weight, wrap=True)
def arrow(ax, p, q, text='', color='#333', ls='-', fs=7.5, off=(0, 0.012)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=12, color=color, lw=1.3, linestyle=ls))
    if text: ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, fontsize=fs, ha='center', color=color, bbox=dict(fc='white', ec='none', pad=0.5))
def load(p):
    rows = list(csv.DictReader(open(p))); f = lambda k, d=np.nan: np.array([float(r[k]) if r.get(k, '') != '' else d for r in rows]); return rows, f
real_rows, rf = load(REAL); sim_rows, sf = load(SIM)
zones = collections.Counter(r['zone'] for r in real_rows); tot = sum(zones.values())

with PdfPages(OUT) as pdf:
    # ---------- cover ----------
    fig = page('AttentionTwin — Deliverable 3 visuals (Virtual Representation & Analytics Layer)', '12-830 Principles of Digital Twins, Fall 2026 — figure pack generated from the working CARLA + webcam prototype on 2026-11-21. Equations are left blank for the scoring-method author.')
    fig.text(0.03, 0.84, 'Figure index', fontsize=12, weight='bold')
    idx = ['Fig. 1  Model architecture and data flow (Part 3.1 — Model Architecture)',
           'Fig. 2  Data assimilation and updating: calibration, smoothing, baselines, missing data (Part 3.1 — Data Assimilation)',
           'Fig. 3  Model logic: inputs → features → demand / supply / risk → events → score, and alert escalation (Part 3.1 — Model Logic)  [equations blank]',
           'Fig. 4  Dashboard mock-up: annotated driver-seat HUD (Part 3.2 — Dashboard Structure, Visualization Intent)',
           'Fig. 5  Simulation sequence A: clear weather, hazard awareness (Part 3.2 — Simulation Output)',
           'Fig. 6  Simulation sequence B: rain, dense traffic, context score (Part 3.2 — Simulation Output)',
           'Fig. 7a/b  Bird\'s-eye trip maps with risk-coloured trail — real-gaze session and simulated-gaze run (Part 3.2 / 3.3)',
           'Fig. 8  Analytics timeline of the real-gaze session and the analytics summary / platform tables (Part 3.3)']
    for i, s in enumerate(idx): fig.text(0.05, 0.79 - 0.045 * i, s, fontsize=10.5)
    fig.text(0.03, 0.36, 'Prototype at a glance', fontsize=12, weight='bold')
    gl = ['Physical twin stand-in: CARLA 0.9.15 (Unreal Engine 4) Town10HD city, Tesla Model 3 on Traffic-Manager autopilot, ~40 NPC cars + ~40 pedestrians kept spawned around the car',
          'Driver sensing: laptop webcam → MediaPipe Face Landmarker (478 landmarks, iris, 52 blendshapes, head-pose matrix) at 30 Hz',
          'Middleware: gaze JSON over UDP (30 Hz) → lock-step simulation at 20 Hz; every frame logged to CSV (41 columns)',
          'Virtual model: gaze-zone classifier, hazard projection (seen / missed), Tesla-style eyes-off strike logic, context-weighted attention risk and score, driver baseline',
          'Outputs: in-car HUD + escalating alerts + autopilot lockout (actuation), bird\'s-eye risk trail, offline trip map, per-frame analytics log']
    for i, s in enumerate(gl): fig.text(0.05, 0.31 - 0.045 * i, '• ' + s, fontsize=9.5)
    pdf.savefig(fig); plt.close(fig)

    # ---------- Fig 1 architecture ----------
    fig = page('Fig. 1  Model architecture and data flow of the AttentionTwin prototype', 'Physical layer (left) → middleware → virtual model → outputs; dashed arrows are the feedback loops that close the twin (actuation back to the vehicle, calibration back to the sensor, logs back to the model parameters).')
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.84]); ax.set_xlim(0, 1.01); ax.set_ylim(-0.02, 1.02); ax.axis('off')
    for x, lab in ((0.01, 'PHYSICAL LAYER'), (0.255, 'MIDDLEWARE / DATA ACQUISITION'), (0.50, 'VIRTUAL MODEL (per driver-vehicle twin)'), (0.775, 'OUTPUTS / ACTUATION')):
        ax.text(x + 0.11, 0.995, lab, fontsize=9, weight='bold', color='#2b5797', ha='center')
    box(ax, 0.01, 0.70, 0.21, 0.20, 'DRIVER\nface, eyes, head, hands\n(webcam = cabin IR camera)', fc='#fdf1e6', ec='#c55a11')
    box(ax, 0.01, 0.40, 0.21, 0.22, 'VEHICLE (CARLA ego)\nspeed, steering, throttle/brake,\nautomation mode, lights\n(CAN bus stand-in)', fc='#fdf1e6', ec='#c55a11')
    box(ax, 0.01, 0.10, 0.21, 0.22, 'ENVIRONMENT (CARLA world)\nNPC cars, pedestrians, road map,\njunctions, weather & time of day\n(perception stack / map / weather API)', fc='#fdf1e6', ec='#c55a11')
    box(ax, 0.255, 0.70, 0.22, 0.20, 'eye_tracker.py  (30 Hz)\nMediaPipe Face Landmarker →\nhead pose, iris ratios, blink, PERCLOS\n→ gaze angle → screen point (calibrated)')
    box(ax, 0.255, 0.40, 0.22, 0.22, 'UDP gaze stream  127.0.0.1:5600\nJSON packet / frame: face, sx, sy, zone cues,\nhead yaw/pitch/roll, closed, closure, perclos,\ncalibrated, fps, timestamp')
    box(ax, 0.255, 0.10, 0.22, 0.22, 'CARLA Python API, synchronous tick 20 Hz\nego transform & velocity, actor list,\nbounding boxes, waypoint (junction), weather,\n4 RGB cameras (driver seat + 3 mirrors)')
    box(ax, 0.50, 0.74, 0.25, 0.16, 'Gaze-zone classifier\nROAD / MIRROR_L / MIRROR_R / MIRROR_REAR /\nDASH / CABIN / OFF / EYES_CLOSED / NO_FACE', fc='#e8f4e8', ec='#2e7d32')
    box(ax, 0.50, 0.55, 0.25, 0.16, 'Hazard projection\nactors < 45 m ahead → camera pixels →\nseen (gaze in box) / missed (> 1.5 s unseen)', fc='#e8f4e8', ec='#2e7d32')
    box(ax, 0.50, 0.33, 0.25, 0.19, 'Context-weighted risk & score\nscene demand D(t) ⊕ attention supply S(t)\n→ risk(t) → events → net points → score\n+ driver baseline z (personal normal)', fc='#e8f4e8', ec='#2e7d32', weight='bold')
    box(ax, 0.50, 0.10, 0.25, 0.19, 'Supervision logic (Tesla-style)\nspeed-dependent eyes-off limit → warning →\nred alert → strike (3 = autopilot lockout 60 s)\ndrowsiness: PERCLOS > 0.25 or closure > 0.5 s', fc='#e8f4e8', ec='#2e7d32')
    box(ax, 0.775, 0.70, 0.215, 0.20, 'In-car HUD (pygame, fullscreen)\ndriver-monitor panel, gaze dot, hazard boxes,\nscore panel, bird\'s-eye risk trail, warnings', fc='#f3e8f8', ec='#6a1b9a')
    box(ax, 0.775, 0.40, 0.215, 0.22, 'ACTUATION\nvisual → red flashing alert → strike →\nautopilot disengage (driver must take over,\ncar brakes gently if no input)', fc='#f3e8f8', ec='#6a1b9a')
    box(ax, 0.775, 0.10, 0.215, 0.22, 'ANALYTICS STORE\nper-frame CSV (41 columns), map JSON,\ntrail PNG → trip_map.py report;\nbasis for 30-day score & fleet tuning', fc='#f3e8f8', ec='#6a1b9a')
    arrow(ax, (0.22, 0.80), (0.255, 0.80), 'video 640×480'); arrow(ax, (0.365, 0.70), (0.365, 0.62)); arrow(ax, (0.22, 0.51), (0.255, 0.51), 'RPC'); arrow(ax, (0.22, 0.21), (0.255, 0.21), 'RPC')
    arrow(ax, (0.475, 0.51), (0.50, 0.82), 'gaze 30 Hz'); arrow(ax, (0.475, 0.21), (0.50, 0.63), 'scene 20 Hz'); arrow(ax, (0.475, 0.21), (0.50, 0.42))
    arrow(ax, (0.625, 0.74), (0.625, 0.71)); arrow(ax, (0.625, 0.55), (0.625, 0.52)); arrow(ax, (0.625, 0.33), (0.625, 0.29))
    arrow(ax, (0.75, 0.82), (0.775, 0.80)); arrow(ax, (0.75, 0.42), (0.775, 0.51), 'risk, strikes'); arrow(ax, (0.75, 0.20), (0.775, 0.21), 'log row / frame')
    arrow(ax, (0.88, 0.40), (0.88, 0.32)); ax.text(0.90, 0.355, 'events', fontsize=7.5)
    arrow(ax, (0.88, 0.62), (0.88, 0.70))
    def route(pts, text, tx, ty):
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color='#c00000', ls='--', lw=1.2)
        ax.annotate('', xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle='-|>', color='#c00000', lw=1.2, ls='--')); ax.text(tx, ty, text, fontsize=7.5, color='#c00000', ha='center', bbox=dict(fc='white', ec='none', pad=0.5))
    route([(0.88, 0.40), (0.88, 0.355), (0.76, 0.355), (0.76, 0.03), (0.115, 0.03), (0.115, 0.10)], 'FEEDBACK 1: actuation — autopilot off / gentle brake → vehicle', 0.44, 0.045)
    route([(0.99, 0.21), (1.0, 0.21), (1.0, 0.005), (0.625, 0.005), (0.625, 0.10)], 'FEEDBACK 2: replayed logs re-tune ramps, weights, thresholds', 0.80, 0.0)
    route([(0.88, 0.90), (0.88, 0.945), (0.115, 0.945), (0.115, 0.90)], 'FEEDBACK 3: alerts change driver behaviour; calibration & baselines re-fit the sensor model', 0.50, 0.95)
    pdf.savefig(fig); plt.close(fig)

    # ---------- Fig 2 data assimilation ----------
    fig = page('Fig. 2  Data assimilation and updating: calibration, smoothing, baselines and missing-data handling', 'Left: the eye-tracking app on a real webcam frame. Right: the mechanisms implemented in the prototype. Bottom-left: the real-session PERCLOS / eyes-off trace they produce.')
    ax = fig.add_axes([0.03, 0.43, 0.26, 0.42]); ax.imshow(img(os.path.join(PV, 'tracker_overlay.png'))); ax.axis('off'); ax2 = fig.add_axes([0.295, 0.43, 0.19, 0.42]); ax2.imshow(img(os.path.join(PV, 'tracker_overlay_face.png'))); ax2.axis('off'); fig.text(0.03, 0.86, 'Eye tracker window (MediaPipe Face Landmarker, 30 fps, real webcam frame) and 2.5x landmark crop', fontsize=9, weight='bold')
    fig.text(0.03, 0.415, 'Overlay rows (top of the window): ① fps, face found, calibration state  ② head yaw / pitch / roll from the face transformation matrix  ③ iris offset ratios → gaze angle\n④ screen point (sx, sy), eye state, blinks, PERCLOS  ⑤ mini map of the fixation on the driving screen (top right)\nCrop: green = 478-point mesh, yellow = eye corners / lids, cyan = iris + per-eye gaze, orange = fused gaze vector, magenta = head-pose vector', fontsize=7, va='top')
    fig.text(0.50, 0.87, 'Mechanisms (all live in the prototype)', fontsize=11, weight='bold')
    mech = [('Refresh rate', 'gaze 30 Hz (camera-bound), scene + model 20 Hz lock-step; one CSV row per model tick'),
            ('Calibration (sensor model)', '5-point affine fit (gaze yaw, pitch) → (sx, sy): look at 5 on-screen targets, median of ~1 s of samples each, least squares; persisted to calib.json and reloaded'),
            ('Parameter refinement (learning)', 'adaptive open-eye baseline = 90th percentile of the lid gap over the last 30 s → closure threshold is relative to this driver; driver baseline of eyes-off ratio & PERCLOS (running mean/σ after 60 s warm-up) gives the z term'),
            ('Noise: smoothing', 'exponential moving average (α = 0.45) on the screen point with saccade snapping (jump > 0.2 of the screen resets the filter); PERCLOS over a 60 s window; eyes-off ratio over 10 s'),
            ('Missing data', 'no face → NO_FACE after 0.6 s (treated as eyes off after 1 s); no packets for 3 s → NO_TRACKER (no penalty, HUD says "tracker offline"); no lead car → demand terms default to zero (closeness ramps start at TTC 4 s / headway 2 s / pedestrian 30 m)'),
            ('Delayed / stale data', 'every packet carries a timestamp; the model keeps the last valid screen point during blinks and discards packets older than 0.6 s'),
            ('State update', 'per tick: zone → off-road timer, glance duration, 10 s eyes-off ratio → S(t); scene actors → TTC, headway, pedestrian distance, junction, weather → D(t); risk integral, event counter, credit minutes, km → score')]
    y = 0.84
    for k, v in mech:
        vw = W(v, 118); fig.text(0.50, y, k, fontsize=8.5, weight='bold', va='top'); fig.text(0.50, y - 0.024, vw, fontsize=7.4, color='#222', va='top'); y -= 0.045 + 0.0185 * vw.count('\n')
    t = rf('sim_t'); pc = rf('perclos'); zn = [r['zone'] for r in real_rows]
    ax2 = fig.add_axes([0.06, 0.07, 0.40, 0.25]); ax2.plot(t, pc, color='#1f77b4', lw=1.2, label='PERCLOS (60 s window)'); ax2.axhline(0.25, color='r', ls='--', lw=1, label='drowsy threshold 0.25')
    off = np.array([z not in ('ROAD', 'NO_TRACKER') for z in zn], float); ax2.fill_between(t, 0, off * 0.05, color='grey', alpha=0.6, step='mid', label='eyes off road (zone ≠ ROAD)')
    ax2.set_ylim(0, 0.35); ax2.set_xlabel('sim time [s]'); ax2.legend(fontsize=7, loc='upper right'); ax2.set_title('Real-gaze session: smoothed PERCLOS and raw eyes-off zone trace', fontsize=9)
    pdf.savefig(fig); plt.close(fig)

    # ---------- Fig 3 model logic ----------
    fig = page('Fig. 3  Model logic: inputs → features → supply / demand → risk → events, score and alerts  (equation boxes left blank on purpose)', 'Top: the per-tick pipeline. Bottom-left: the alert / actuation state machine. Bottom-right: the thresholds and ramps used by the prototype.')
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.83]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    box(ax, 0.01, 0.80, 0.15, 0.17, 'INPUTS (per tick)\ngaze packet, ego state,\nactor list, map, weather', fc='#fdf1e6', ec='#c55a11')
    box(ax, 0.19, 0.80, 0.19, 0.17, 'DRIVER FEATURES\nzone, glance duration g,\neyes-off ratio r (10 s), PERCLOS p,\nhands-off h (Shift = torque)')
    box(ax, 0.19, 0.58, 0.19, 0.17, 'SCENE FEATURES\nTTC & headway to lead car in lane,\nnearest pedestrian, junction J,\nweather W')
    box(ax, 0.41, 0.80, 0.17, 0.17, 'ATTENTION SUPPLY  S(t)\n\n[ equation ]', fc='#ffffff', ec='#999', weight='bold')
    box(ax, 0.41, 0.58, 0.17, 0.17, 'SCENE DEMAND  D(t)\n\n[ equation ]', fc='#ffffff', ec='#999', weight='bold')
    box(ax, 0.61, 0.69, 0.17, 0.17, 'RISK(t)\n\n[ equation ]\n+ baseline deviation z', fc='#ffffff', ec='#999', weight='bold')
    box(ax, 0.81, 0.80, 0.18, 0.17, 'EVENTS & SCORE\nrisk > θ₀ → event; ∫(risk−θ₀)⁺dt\ncredit minutes; per-100 km\n[ equation ]', fc='#ffffff', ec='#999', weight='bold')
    box(ax, 0.81, 0.58, 0.18, 0.17, 'ALERTS & ACTUATION\neyes-off limit by speed → warning →\nstrike → autopilot lockout', fc='#f3e8f8', ec='#6a1b9a')
    arrow(ax, (0.16, 0.885), (0.19, 0.885)); arrow(ax, (0.16, 0.885), (0.19, 0.665)); arrow(ax, (0.38, 0.885), (0.41, 0.885)); arrow(ax, (0.38, 0.665), (0.41, 0.665))
    arrow(ax, (0.58, 0.885), (0.61, 0.80)); arrow(ax, (0.58, 0.665), (0.61, 0.75)); arrow(ax, (0.78, 0.775), (0.81, 0.885)); arrow(ax, (0.38, 0.885), (0.81, 0.665))
    ax.text(0.5, 0.52, 'Alert / actuation state machine (prototype values)', fontsize=10, weight='bold', ha='center')
    st = [(0.02, 'ATTENTIVE\neyes on road or\n< 1 s mirror / dash glance', '#e8f4e8', '#2e7d32'), (0.22, 'EYES OFF\ntimer running\nlimit 2.0 / 1.4 / 1.0 s\n(<30 / <70 / ≥70 km/h)', '#fff8e1', '#f9a825'),
          (0.42, 'WARNING\nblue bar\n"Keep your eyes on the road"', '#e3f2fd', '#1565c0'), (0.62, 'RED ALERT\nflashing "PAY ATTENTION"\n→ STRIKE after +2 s', '#ffebee', '#c62828'), (0.82, 'LOCKOUT\n3 strikes → autopilot\ndisengaged 60 s, driver drives', '#fce4ec', '#880e4f')]
    for x, t_, fc, ec in st: box(ax, x, 0.28, 0.16, 0.18, t_, fc=fc, ec=ec, fs=7.8)
    for x in (0.18, 0.38, 0.58, 0.78): arrow(ax, (x, 0.37), (x + 0.04, 0.37))
    arrow(ax, (0.50, 0.28), (0.10, 0.28), 'eyes back on road → reset (score recovers)', color='#2e7d32', off=(0, -0.03))
    ax.text(0.5, 0.20, 'Drowsiness path: PERCLOS > 0.25 (60 s) or eye closure > 0.5 s → immediately RED ALERT ("DROWSINESS DETECTED") regardless of zone', fontsize=8, ha='center', color='#c62828')
    ramps = [('g  off-road glance', '0.5 s → 2.5 s'), ('r  eyes-off ratio (10 s)', '0.30 → 0.60'), ('p  PERCLOS (60 s)', '0.10 → 0.25'), ('h  hands off', '0 / 1  (30 s w/o Shift)'), ('c_ttc', '4 s → 1.5 s'), ('c_hw', '2 s → 1 s'), ('c_ped', '30 m → 10 m'), ('J junction', '0 / 1 (map waypoint)'), ('W weather', 'clear 0 · sunset/rain 0.5 · night rain 1'), ('θ₀, k⁻, k⁺, β', '0.2 · 20 pts/risk-s · 0.5/min (cap 5) · 0.05')]
    ax.text(0.02, 0.14, 'Ramps and constants (x_start → x_full; value = clip((x − x_start)/(x_full − x_start)))', fontsize=8.5, weight='bold')
    for i, (k, v) in enumerate(ramps):
        cx = 0.02 + (i % 5) * 0.195; cy = 0.09 - (i // 5) * 0.05
        ax.text(cx, cy, k, fontsize=7.5, weight='bold'); ax.text(cx, cy - 0.025, v, fontsize=7.5)
    pdf.savefig(fig); plt.close(fig)

    # ---------- Fig 4 dashboard mock-up ----------
    fig = page('Fig. 4  Dashboard mock-up: the in-car HUD as rendered by the prototype (driver seat, rain, dense traffic)', 'Numbered callouts = panels; (i) = interactive. Refresh: every panel updates at 20 Hz; the gaze dot at 30 Hz. Platform: CARLA / Unreal Engine 4 render, pygame overlay, MediaPipe tracker, UDP middleware.')
    ax = fig.add_axes([0.03, 0.06, 0.62, 0.82]); ax.imshow(img(os.path.join(PV, 'score_test_060.png'))); ax.axis('off')
    calls = [((210, 120), '1'), ((800, 55), '2'), ((1440, 150), '3'), ((1440, 390), '4'), ((845, 510), '5'), ((170, 810), '6'), ((800, 830), '7'), ((1300, 365), '8'), ((800, 745), '9')]
    for (x, y), n in calls: ax.add_patch(plt.Circle((x, y), 28, color='#ffd600', alpha=0.95)); ax.text(x, y, n, ha='center', va='center', fontsize=11, weight='bold')
    leg = ['1  Driver-monitor panel: attention bar, gaze zone, eyes-off timer vs limit, drowsiness (PERCLOS / closure), head pose, strikes, hazards seen / missed, calibration state; event log beneath',
           '2  Rear-view mirror inset (gaze zone MIRROR_REAR) — top-centre; the two side mirrors (6) are bottom corners',
           '3  Bird\'s-eye map inset (i: V toggles): north-up, centred on the car; driven trail coloured green→red by risk; red rings = risk-event starts',
           '4  Context score panel: ATTENTION SCORE, risk = D − S (+z), demand inputs (TTC, headway, pedestrian, junction, weather), supply inputs (glance, off-10 s, PERCLOS, hands), events, risk-seconds, net points, raw per-km value, risk bar',
           '5  Hazard boxes (i: B toggles): vehicles / pedestrians < 45 m ahead; orange = not yet looked at, green = seen, red = MISSED (> 1.5 s unseen)',
           '6  Side mirrors (zones MIRROR_L / MIRROR_R): < 1 s glances are allowed; longer counts as eyes-off',
           '7  Instrument cluster (zone DASH): speed, AUTOPILOT / MANUAL / AP LOCKED state, cumulative eyes-on-road %',
           '8  Gaze dot (i: G toggles): the driver\'s fixation projected onto the screen; orange ring while eyes are closed',
           '9  Warning bar (not shown here): blue "Keep your eyes on the road" → red flashing "PAY ATTENTION" / "DROWSINESS DETECTED"; centre banner "AUTOPILOT DISENGAGED — TAKE OVER"',
           'Driver controls (i): P autopilot, W/A/S/D + Space take over, Shift = hands on wheel, TAB driver / hood view, M mirrors, C weather, R respawn, K (tracker) calibrate']
    y = 0.87
    for s in leg: sw = W(s, 72); fig.text(0.665, y, sw, fontsize=7.0, va='top'); y -= 0.028 + 0.0165 * sw.count('\n')
    pdf.savefig(fig); plt.close(fig)

    # ---------- Fig 5 / 6 sequences ----------
    def seq(title, sub, files, caps, cols=4):
        fig = page(title, sub); rows_ = int(np.ceil(len(files) / cols)); 
        for i, (f, c) in enumerate(zip(files, caps)):
            ax = fig.add_axes([0.03 + (i % cols) * 0.24, 0.49 - (i // cols) * 0.43, 0.225, 0.33]); ax.imshow(img(f)); ax.axis('off'); ax.set_title(W(c, 48), fontsize=7.2, loc='left')
        pdf.savefig(fig); plt.close(fig)
    A = [os.path.join(PV, f'drive_test_{n:03d}.png') for n in (5, 10, 15, 20, 25, 30, 35)]
    capA = ['t=5 s  spawn in Town10HD, autopilot engaged, traffic spawned around the car', 't=10 s  gaze OFF screen: eyes-off timer 0.7 s of 2.0 s limit; vehicle ahead boxed (not yet seen)', 't=15 s  warning issued, strike 1/3 follows at 18 km/h', 't=20 s  driving through the city; mirrors and rear view live',
            't=25 s  gaze back on ROAD: dot on the road, boxes turn green when looked at', 't=30 s  pedestrians and cars boxed with distances', 't=35 s  pedestrian crossing 8 m ahead flagged MISSED (never looked at)']
    seq('Fig. 5  Simulation sequence A — clear weather, Town10HD: gaze zones, eyes-off strike logic and hazard awareness (simulated gaze, 40 s)', 'Chronological screenshots every 5 s from one run of attention_drive.py --fake-gaze. The simulated gaze wanders across the screen so every monitor state is exercised.', A, capA)
    B = [os.path.join(PV, f'score_test_{n:03d}.png') for n in (10, 20, 30, 40, 50, 60, 70, 85)]
    capB = ['t=10 s  rain (W = 0.5), score 100, map inset starts the trail', 't=20 s  first risk events: demand up (lead car close), supply down (eyes off)', 't=30 s  score panel shows D, S, risk and the running event / risk-second count', 't=40 s  bird\'s-eye trail turning red along the risky stretch',
            't=50 s  dense traffic at a junction: TTC & headway drive demand', 't=60 s  following a car at 1.2 s headway, pedestrians at 8 m: several hazards MISSED', 't=70 s  eyes on road again: risk below θ₀, score stabilises', 't=85 s  end of run: 0.55 km, 10 events, 4.1 risk-s, score 18.6 (raw per-100 km formula: 0)']
    seq('Fig. 6  Simulation sequence B — rain, dense traffic: context-weighted risk, score panel and bird\'s-eye trail (simulated gaze, 90 s)', 'Chronological screenshots from attention_drive.py --fake-gaze --weather rain. Same city, harder scene: higher demand D for the same driver behaviour → faster score loss.', B, capB)

    # ---------- Fig 7 maps ----------
    fig = page('Fig. 7  Bird\'s-eye trip maps: where the car has been, coloured by context risk, plus the D / S / risk / score timeline', 'Left: real-gaze session (driver at the webcam, uncalibrated default mapping). Right: simulated-gaze run B. Both produced by trip_map.py from the per-frame CSV + the map JSON written by the driving app.')
    plt.close(fig)
    for i, p in enumerate((REAL.replace('.csv', '_map.png'), SIM.replace('.csv', '_map.png'))):
        fig = page(['Fig. 7a  Bird\'s-eye trip map — real-gaze session (driver at the webcam), trail coloured by context risk', 'Fig. 7b  Bird\'s-eye trip map — simulated-gaze run B in rain, trail coloured by context risk'][i],
                   ['2026-11-21 17:12, Town10HD, 0.53 km, 10 risk events, eyes on road 71 %, final score 68.6. Produced by trip_map.py from the per-frame CSV and the map JSON written by the driving app.', 'Same city, rain (W = 0.5), 0.55 km, 10 risk events, eyes on road 59 %, final score 18.6 (raw per-100 km formula: 0).'][i])
        ax = fig.add_axes([0.02, 0.03, 0.96, 0.85]); ax.imshow(img(p)); ax.axis('off'); pdf.savefig(fig); plt.close(fig)

    # ---------- Fig 8 analytics ----------
    fig = page('Fig. 8  Analytics: real-gaze session timeline and the analytics summary / platform tables (Part 3.3)', 'Top: every analytic the twin runs, computed on the logged session. Bottom: how each analytic maps to data, method and decision; success metrics are the ones measurable from the logs.')
    t = rf('sim_t'); D = rf('D'); S = rf('S'); R = rf('risk'); SC = rf('att_score'); sp = rf('speed_kmh')
    ax1 = fig.add_axes([0.05, 0.63, 0.42, 0.24]); ax1.plot(t, D, color='#d62728', lw=1, label='demand D'); ax1.plot(t, S, color='#1f77b4', lw=1, label='supply S'); ax1.fill_between(t, 0, R, color='#ff7f0e', alpha=0.4, label='risk'); ax1.axhline(0.2, color='k', ls='--', lw=0.8); ax1.set_ylim(0, 1.05); ax1.legend(fontsize=7, ncol=3, loc='upper right'); ax1.set_title('Real session: demand, supply, risk (θ₀ dashed)', fontsize=9)
    ax2 = fig.add_axes([0.55, 0.63, 0.42, 0.24]); ax2.plot(t, SC, color='#2ca02c', lw=1.5, label='attention score'); ax2.set_ylim(0, 102); ax2b = ax2.twinx(); ax2b.plot(t, sp, color='grey', lw=0.8, alpha=0.7, label='speed km/h'); ax2b.set_ylim(0, 60); ax2.set_title('Real session: score and speed', fontsize=9); ax2.legend(fontsize=7, loc='lower left'); ax2b.legend(fontsize=7, loc='lower right')
    zs = [(z, c / tot * 100) for z, c in zones.most_common()]
    ax3 = fig.add_axes([0.05, 0.36, 0.25, 0.20]); ax3.barh([z for z, _ in zs][::-1], [v for _, v in zs][::-1], color='#2b5797'); ax3.set_xlabel('% of frames'); ax3.set_title('Gaze-zone distribution (real session)', fontsize=9); ax3.tick_params(labelsize=7)
    seen, missed, strikes, ev = int(rf('seen_total')[-1]), int(rf('missed_total')[-1]), int(rf('strikes').max()), int(np.sum(np.diff(rf('event', 0), prepend=0) > 0))
    km = rf('km')[-1]; on = zones['ROAD'] / tot * 100
    kp = [('Session length', f'{t[-1]:.0f} s sim, {km:.2f} km'), ('Eyes on road', f'{on:.0f} % of frames'), ('Risk events / risk-seconds', f'{ev} / {rf("net_pts")[-1] / 20:.2f}'), ('Hazards seen / missed', f'{seen} / {missed}'), ('Strikes', f'{strikes}'), ('Final attention score', f'{SC[-1]:.1f}  (raw per-100 km: {rf("att_score_raw")[-1]:.0f})'), ('Mean PERCLOS', f'{np.nanmean(rf("perclos")):.3f}')]
    fig.text(0.34, 0.555, 'Session KPIs (from the log)', fontsize=9, weight='bold')
    for i, (k, v) in enumerate(kp): fig.text(0.34, 0.525 - i * 0.027, f'{k}:  {v}', fontsize=7.8)
    tbl = [['Analytic task', 'Data inputs', 'Analytical method', 'Expected outcome / decision impact', 'Success metric'],
           ['Gaze-zone classification', 'gaze screen point, HUD layout', 'calibrated affine mapping + zone rectangles', 'what the driver is attending to; feeds eyes-off timer', 'zone agreement vs. instructed fixations'],
           ['Eyes-off anomaly detection', 'zone sequence, speed', 'speed-dependent threshold + escalation', 'warning → strike → lockout (actuation)', 'warning lead time before near-miss; false-alert rate'],
           ['Drowsiness detection', 'blink blendshape, lid gap, baseline', 'PERCLOS (60 s) + closure duration, adaptive thr.', 'early drowsy alert', 'PERCLOS false-positive rate vs. awake driving'],
           ['Hazard awareness', 'actor boxes projected to screen, gaze', 'geometric gaze-in-box test, 1.5 s rule', 'seen / missed counts; explains why a glance mattered', 'share of hazards seen before 30 m'],
           ['Context-weighted risk & score', 'D (TTC, headway, ped, J, W), S (g, r, p, h), z', 'rule-based fusion, event integral, credit, per-100 km', 'fair explainable score; earn-back credit', 'score rank tracks near-miss rate; explanation clarity'],
           ['Driver baseline (personalisation)', 'eyes-off ratio, PERCLOS history', 'running mean / σ, z capped at 3', 'same behaviour judged against own normal', 'drift of baseline over sessions'],
           ['Trip replay / fleet tuning', 'per-frame CSV, map JSON', 'offline plotting; parameter sweeps on logs', 'engineers re-tune ramps / thresholds before OTA', 'alerts in low-demand ↓ without missed high-risk events']]
    ax4 = fig.add_axes([0.05, 0.03, 0.92, 0.30]); ax4.axis('off'); T = ax4.table(cellText=tbl[1:], colLabels=tbl[0], loc='center', cellLoc='left', colWidths=[0.15, 0.2, 0.22, 0.25, 0.2]); T.auto_set_font_size(False); T.set_fontsize(6.6); T.scale(1, 1.25)
    for (r_, c_), cell in T.get_celld().items():
        if r_ == 0: cell.set_facecolor('#2b5797'); cell.set_text_props(color='white', weight='bold')
    fig.text(0.61, 0.555, W('Platforms: CARLA 0.9.15 / Unreal Engine 4 (world, sensors, traffic) · MediaPipe Face Landmarker (driver) · Python 3 (pygame HUD, numpy) · UDP JSON middleware · CSV + matplotlib analytics.\nProduction target: on-vehicle cabin camera + CAN + perception stack; same model code; dashboard in the car UI and a fleet web dashboard (Python Dash / Grafana) over the logged events.', 95), fontsize=7.2, va='top')
    pdf.savefig(fig); plt.close(fig)
print('wrote', OUT)
