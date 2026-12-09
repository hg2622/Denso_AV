"""Part 3.2 (Front End / UI) of 12-830 Deliverable 3: generates figure PNGs into report/figs/ and writes Part3_2_FrontEnd.docx."""
import os, csv, textwrap, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from docx import Document; from docx.shared import Inches, Pt; from docx.enum.text import WD_ALIGN_PARAGRAPH
HERE = os.path.dirname(os.path.abspath(__file__)); ATT = os.path.dirname(HERE); PV = os.path.join(ATT, 'preview'); LG = os.path.join(ATT, 'logs'); FG = os.path.join(HERE, 'figs'); os.makedirs(FG, exist_ok=True)
REAL = os.path.join(LG, 'attention_20261121_171218.csv'); SIM = os.path.join(LG, 'attention_20261121_171016.csv'); img = plt.imread
W = lambda t, n: textwrap.fill(t, n)

# ---- figure PNGs ----
def fig_tracker():
    fig = plt.figure(figsize=(12, 5.2)); ax = fig.add_axes([0.01, 0.02, 0.56, 0.96]); ax.imshow(img(os.path.join(PV, 'tracker_overlay.png'))); ax.axis('off'); ax.set_title('(a) eye-tracker window: status rows, live mesh, mini screen map (top right)', fontsize=9, loc='left')
    ax = fig.add_axes([0.59, 0.02, 0.40, 0.96]); ax.imshow(img(os.path.join(PV, 'tracker_overlay_face.png'))); ax.axis('off'); ax.set_title('(b) 2.5x crop: green = 478-point face mesh, yellow = eye corners / lids,\ncyan = iris + per-eye gaze, orange = fused gaze vector, magenta = head pose', fontsize=9, loc='left')
    p = os.path.join(FG, 'fig_tracker.png'); fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig); return p
def fig_dashboard():
    fig = plt.figure(figsize=(12, 6.75)); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img(os.path.join(PV, 'score_test_060.png'))); ax.axis('off')
    calls = [((210, 120), '1'), ((800, 55), '2'), ((1440, 150), '3'), ((1440, 390), '4'), ((845, 510), '5'), ((170, 810), '6'), ((800, 830), '7'), ((1300, 365), '8'), ((800, 745), '9')]
    for (x, y), n in calls: ax.add_patch(plt.Circle((x, y), 26, color='#ffd600', alpha=0.95)); ax.text(x, y, n, ha='center', va='center', fontsize=12, weight='bold')
    p = os.path.join(FG, 'fig_dashboard.png'); fig.savefig(p, dpi=150, bbox_inches='tight', pad_inches=0); plt.close(fig); return p
def fig_seq(name, files, caps, cols=4):
    rows = int(np.ceil(len(files) / cols)); fig = plt.figure(figsize=(12, 2.9 * rows))
    for i, (f, c) in enumerate(zip(files, caps)):
        ax = fig.add_axes([0.01 + (i % cols) * 0.2475, 1 - (i // cols + 1) * (1 / rows) + 0.04 / rows, 0.235, 0.70 / rows]); ax.imshow(img(f)); ax.axis('off'); ax.set_title(W(c, 46), fontsize=7.5, loc='left')
    p = os.path.join(FG, name); fig.savefig(p, dpi=150, bbox_inches='tight'); plt.close(fig); return p
A = [os.path.join(PV, f'drive_test_{n:03d}.png') for n in (5, 10, 15, 20, 25, 30, 35)]
capA = ['t = 5 s: spawn in Town10HD, autopilot engaged, traffic spawned around the car', 't = 10 s: gaze OFF screen, eyes-off timer 0.7 s of the 2.0 s limit; vehicle ahead boxed (not yet seen)', 't = 15 s: warning issued; strike 1/3 follows at 18 km/h', 't = 20 s: driving through the city; side and rear mirrors live',
        't = 25 s: gaze back on ROAD; boxes turn green when looked at', 't = 30 s: pedestrians and cars boxed with distances', 't = 35 s: pedestrian crossing 8 m ahead flagged MISSED']
B = [os.path.join(PV, f'score_test_{n:03d}.png') for n in (10, 20, 30, 40, 50, 60, 70, 85)]
capB = ['t = 10 s: rain (W = 0.5), score 100, map inset starts the trail', 't = 20 s: first risk events — demand up (lead car close), supply down (eyes off)', 't = 30 s: score panel shows D, S, risk and the running event / risk-second count', 't = 40 s: bird\'s-eye trail turns red along the risky stretch',
        't = 50 s: dense traffic at a junction — TTC and headway drive demand', 't = 60 s: following at 1.2 s headway, pedestrians at 8 m; several hazards MISSED', 't = 70 s: eyes on road again — risk below the tolerance, score stabilises', 't = 85 s: end of run — 0.55 km, 10 events, 4.1 risk-s, score 18.6']
figs = dict(tracker=fig_tracker(), dash=fig_dashboard(), seqA=fig_seq('fig_seqA.png', A, capA), seqB=fig_seq('fig_seqB.png', B, capB), mapReal=REAL.replace('.csv', '_map.png'), mapSim=SIM.replace('.csv', '_map.png'))

# ---- document ----
doc = Document(); st = doc.styles['Normal']; st.font.name = 'Calibri'; st.font.size = Pt(11)
def H(t, l=1): doc.add_heading(t, level=l)
def P(t, bold_lead=None):
    p = doc.add_paragraph()
    if bold_lead: p.add_run(bold_lead + ' ').bold = True
    p.add_run(t); return p
def FIG(path, title, caption, width=6.5):
    doc.add_picture(path, width=Inches(width)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = doc.add_paragraph(); r = c.add_run(title); r.bold = True; r.font.size = Pt(10); c.add_run(' ' + caption).font.size = Pt(10); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
def TABLE(head, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(head)); t.style = 'Light Grid Accent 1'
    for i, h in enumerate(head): t.rows[0].cells[i].text = h
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r): cells[i].text = v
    for row in t.rows:
        for i, c in enumerate(row.cells):
            for p in c.paragraphs:
                for run in p.runs: run.font.size = Pt(9)
            if widths: c.width = Inches(widths[i])
    doc.add_paragraph()

H('Part 3.2 — Diagram / Mock-Up: The Front End and User Interface', 0)
P('AttentionTwin has two audiences. The human audience is the driver, who must be told, at the right moment and with the right urgency, that the current situation needs more attention than they are giving it; secondary human audiences are the OEM engineer who tunes the twin and the fleet or insurance analyst who reads trip summaries. The machine audience is the vehicle itself: the twin\'s risk and strike state drive alert escalation and, as a last resort, disengage supervised automation. This section describes both faces of the interface as they exist in our working prototype (a CARLA driving world with a webcam-based gaze tracker), so that the development team can treat the prototype screens as the functional specification.')

H('3.2.1 Visualization and human–computer interaction design intent')
P('The driver interface has three goals, in priority order. First, never surprise the driver: the state of the twin (what it thinks you are looking at, how long you have been off the road, how much tolerance remains) is always visible in a small panel so that an alert is explainable the moment it appears. Second, alert in proportion to context: the same two-second glance produces a quiet blue bar on an empty road and a red, flashing banner when a pedestrian is 8 m ahead, because the context-weighted risk score, not a fixed timer, drives escalation. Third, make the score learnable: the bird\'s-eye trail and the score panel show where points were lost and why, so the driver can connect the number to the moment.', 'Goals.')
P('The HUD displays the driver state (gaze zone, current off-road glance, eyes-off ratio, PERCLOS, head pose, hands-on state), the vehicle state (speed, automation mode, strikes, lockout timer), the scene demand inputs (time-to-collision and headway to the lead vehicle, nearest pedestrian distance, junction flag, weather level), the fused outputs (risk, attention score, event count, risk-seconds, net points) and the spatial context (hazard boxes with seen / missed status, the risk-coloured trail on the map inset).', 'Variables displayed.')
P('The scene and all panels refresh at the simulation rate of 20 Hz; the gaze dot refreshes at the camera rate of 30 Hz. The eyes-off timer, the warning bar and the strike counter change state within one tick (50 ms) of the triggering condition. The map trail is appended every tick and persists for the whole trip; the score panel updates continuously, and the offline trip map is produced at the end of the drive.', 'Refresh.')
P('Status is communicated on three channels that escalate together: colour (green / amber / red on the attention bar, the gaze-zone label and the risk bar), position (a persistent top-left panel for state, a full-width top bar for warnings, a centre banner only for take-over demands) and motion (the red banner flashes at 4 Hz; nothing else on the screen flashes, so flashing always means "act now"). Predicted behaviour is shown as the remaining tolerance ("eyes off 1.3 s, limit 2.0 s at this speed") and as the live risk value against the 0.2 tolerance line, so the driver can see an alert coming rather than only receiving it.', 'Communicating status and predicted behaviour.')
FIG(figs['tracker'], 'Figure 3.2-1. Driver-sensing front end.', 'The eye-tracking application that feeds the twin (real webcam frame, MediaPipe Face Landmarker at 30 fps). (a) the operator window with status rows and the mini screen map showing where the fixation lands on the driving display; (b) magnified view of the landmark overlay: 478-point face mesh, eye corners and lids, iris circles with per-eye gaze, the fused gaze vector (orange) and the head-pose vector (magenta). Keys: K runs the five-point calibration, X/Y flip an axis, S/L save and load the calibration.')

H('3.2.2 Data exchange, actuation and control design intent')
P('The machine audience is the vehicle\'s driver-assistance software. The twin publishes a compact state every tick and consumes two streams: the gaze packet from the cabin sensor and the vehicle / scene state from the perception and vehicle buses.', 'Goals of the control logic.')
TABLE(['Interface', 'Direction', 'Content', 'Rate'],
      [['Gaze packet (UDP JSON, port 5600)', 'sensor → twin', 'timestamp, face found, screen point (sx, sy), head yaw / pitch / roll, iris offsets, eye closed flag, closure duration, PERCLOS, blink count, calibrated flag, tracker fps', '30 Hz'],
       ['Vehicle / scene state (CARLA Python API in the prototype; CAN + perception in production)', 'vehicle → twin', 'ego pose and velocity, automation mode, driver inputs; positions, velocities and bounding boxes of road users within 45 m; junction flag from the map; weather / lighting level', '20 Hz'],
       ['Twin state (HUD + log row)', 'twin → HUD, log', 'gaze zone, eyes-off seconds and limit, warning level, strikes, drowsy flag, D, S, risk, score, raw score, net points, km, TTC, headway, pedestrian distance, junction, weather, hands-off, glance, 10 s ratio, z, event flag (41 columns)', '20 Hz'],
       ['Actuation commands', 'twin → vehicle', 'warning level 0 / 1 / 2; strike; autopilot disengage with 60 s lockout; gentle braking while locked out with no driver input', 'on change']], widths=[1.6, 1.0, 3.2, 0.7])
P('Escalation is a five-state machine: ATTENTIVE → EYES OFF (timer running, limit 2.0 s below 30 km/h, 1.4 s below 70 km/h, 1.0 s above) → WARNING (blue bar) → RED ALERT (flashing banner; a strike is recorded if it persists 2 s) → LOCKOUT (three strikes disengage supervised automation for 60 s and the driver must drive). Drowsiness (PERCLOS above 0.25 over a minute, or a single eye closure above 0.5 s) jumps straight to RED ALERT. A short mirror or instrument-cluster glance (under 1 s) never advances the machine, which is what keeps alert fatigue low. Returning the eyes to the road resets the timer and lets the attention bar recover.', 'Control logic.')
P('Every exchange carries a timestamp. The twin declares NO_FACE after 0.6 s without a valid face and treats it as eyes-off after a further second; it declares NO_TRACKER after 3 s without packets, shows "eye tracker offline" and suspends penalties, because a dead sensor must not punish the driver. Demand terms default to zero when there is no lead vehicle or pedestrian in range.', 'Fault handling in the exchange.')

H('3.2.3 Dashboard structure')
FIG(figs['dash'], 'Figure 3.2-2. In-car dashboard mock-up as rendered by the prototype', '(driver-seat view, rain, dense traffic; numbered panels are described in Table 3.2-2).')
TABLE(['#', 'Panel', 'Content', 'Interactive', 'Decision / action it supports'],
      [['1', 'Driver-monitor panel + event log', 'attention bar, gaze zone, eyes-off timer vs. limit, drowsy / PERCLOS / closure, head pose, strikes, hazards seen / missed, calibration state; last four events with timestamps', 'no', 'driver understands the twin\'s current belief and remaining tolerance; engineer reads event history'],
       ['2', 'Rear-view mirror inset', 'rear camera (zone MIRROR_REAR)', 'M toggles mirrors', 'mirror checks are recognised as legitimate short glances'],
       ['3', 'Bird\'s-eye map inset', 'north-up road network centred on the car; driven trail coloured green → red by risk; red rings at risk-event starts; distance driven', 'V toggles', 'driver and analyst see where attention lapsed; basis for the trip report'],
       ['4', 'Context score panel', 'ATTENTION SCORE; risk = D − S (+ z); demand inputs (TTC, headway, pedestrian, junction, weather); supply inputs (glance, 10 s ratio, PERCLOS, hands); events, risk-seconds, net points, credit; raw per-km value; risk bar', 'C cycles weather; Shift = hands on wheel', 'explains every point lost or earned; lets the driver see which factor is driving risk'],
       ['5', 'Hazard boxes', 'road users within 45 m ahead with distance; orange = not yet looked at, green = seen, red = MISSED (unseen for 1.5 s)', 'B toggles', 'links the gaze to concrete hazards; "missed" is the explanation attached to a demand-weighted penalty'],
       ['6', 'Side mirrors', 'left / right cameras (zones MIRROR_L / MIRROR_R)', 'M toggles', 'as 2'],
       ['7', 'Instrument cluster', 'speed, AUTOPILOT / MANUAL / AP LOCKED with countdown, cumulative eyes-on-road %', 'P toggles autopilot; W/A/S/D + Space drive', 'driver knows who is in control and when automation returns'],
       ['8', 'Gaze dot', 'the fixation projected on the screen; orange ring while the eyes are closed', 'G toggles; K (tracker) calibrates', 'trust: the driver can verify the sensor before trusting an alert'],
       ['9', 'Warning bar / take-over banner', 'blue "Keep your eyes on the road" → red flashing "PAY ATTENTION TO THE ROAD" / "DROWSINESS DETECTED"; centre banner "AUTOPILOT DISENGAGED — TAKE OVER"', 'no', 'the actuation channel to the driver; escalation level is read at a glance']], widths=[0.3, 1.2, 2.6, 1.0, 1.9])
P('Figures 3.2-3 and 3.2-4 show the interface in operation over two simulated trips: a clear-weather run that exercises the gaze zones, the strike logic and hazard awareness, and a rain run in dense traffic in which the same driver behaviour produces higher demand and therefore faster score loss. Figures 3.2-5 and 3.2-6 are the trip reports the twin produces at the end of a drive: the driven trail coloured by risk with every event start marked, next to the demand / supply / risk / score timeline. Figure 3.2-5 is a real session with a driver at the webcam; Figure 3.2-6 is the simulated-gaze rain run.', 'Simulation output.')
FIG(figs['seqA'], 'Figure 3.2-3. Simulation sequence A — clear weather, Town10HD', '(screenshots every 5 s; simulated gaze wandering across the screen so every monitor state is exercised).')
FIG(figs['seqB'], 'Figure 3.2-4. Simulation sequence B — rain, dense traffic', '(same city; higher scene demand for the same driver behaviour; score panel and bird\'s-eye trail active).')
FIG(figs['mapReal'], 'Figure 3.2-5. Trip report of a real-gaze session', '(0.53 km, 10 risk events, eyes on road 71 %, final score 68.6). Left: trail coloured by context risk, red rings = event starts. Right: scene demand vs. attention supply, risk against the 0.2 tolerance (grey ticks = eyes off road), attention score.')
FIG(figs['mapSim'], 'Figure 3.2-6. Trip report of simulated-gaze run B in rain', '(0.55 km, 10 risk events, eyes on road 59 %, final score 18.6).')

H('3.2.4 Technical platforms and tools')
TABLE(['Layer', 'Prototype (this deliverable)', 'Production target'],
      [['Driving world / vehicle / scene', 'CARLA 0.9.15 on Unreal Engine 4 (Town10HD city, Traffic Manager autopilot, ~40 NPC cars and ~40 pedestrians kept around the ego car; four RGB cameras: driver seat + three mirrors)', 'the vehicle itself: CAN bus (speed, steering, mode, torque), perception stack (tracked road users), HD map (junctions), weather / light sensors'],
       ['Driver sensing', 'laptop webcam + MediaPipe Face Landmarker (Python, CPU, 30 fps); five-point affine calibration; adaptive eyelid baseline', 'infrared cabin camera with the same landmark model on the vehicle SoC; calibration from the seat position and a one-time look-at-targets routine'],
       ['Middleware', 'UDP JSON gaze stream (30 Hz); CARLA Python API in synchronous mode (20 Hz); per-frame CSV + map JSON', 'ROS 2 / automotive middleware topics; on-board ring buffer; event-level upload to the fleet backend (derived features only, no video)'],
       ['Virtual model', 'Python: gaze-zone classifier, hazard projection, supervision state machine, context-weighted risk / score, driver baseline', 'same code path compiled for the vehicle SoC; parameters delivered over the air'],
       ['Driver interface', 'pygame fullscreen HUD at display resolution (2560 × 1600 tested), 20 Hz', 'instrument cluster + centre display; audio and haptic channels added to the visual escalation'],
       ['Analyst / engineer interface', 'trip_map.py (matplotlib) trip report from the CSV; log columns ready for parameter sweeps', 'fleet web dashboard (Python Dash / Grafana) over the event store; replay of logged trips in CARLA to test rule changes before deployment']], widths=[1.4, 2.8, 2.8])
P('All figures in this section are rendered by the prototype itself, not drawn by hand; the screens can therefore be taken as the behavioural specification of the front end, and the CSV schema in Table 3.2-1 as the specification of the data exchange.')
out = os.path.join(HERE, 'Part3_2_FrontEnd.docx'); doc.save(out); print('wrote', out)
