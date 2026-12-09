#!/usr/bin/env python
"""Webcam eye / gaze tracker for the driver-attention demo (env: gaze).

Pipeline per frame: MediaPipe FaceLandmarker (478 landmarks incl. iris, 52 blendshapes, head-pose matrix)
  -> head yaw/pitch/roll (from the facial transformation matrix)
  -> iris offset inside each eye socket (horizontal + vertical ratio)
  -> gaze angle = head angle + k * iris offset
  -> screen point (sx, sy in 0..1 of the driving window) via a 5-point affine calibration (press K)
  -> eye openness / blink / PERCLOS (fraction of the last 60 s with eyes closed)
Publishes one JSON packet per frame over UDP (default 127.0.0.1:5600) that attention_drive.py consumes,
and shows a debug window (landmarks, iris, gaze arrow, head axes, status).

Keys (debug window): K 5-point calibration (look at each dot, SPACE to accept, ESC aborts)
                     C quick centre calibration (look at the middle of the driving screen)
                     X / Y invert the horizontal / vertical axis (if the dot moves opposite to your eyes), S save, L load, F mirror preview, Q/ESC quit.
"""
import argparse, json, math, os, socket, sys, time, collections
import cv2, numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--cam', type=int, default=0)
ap.add_argument('--width', type=int, default=640); ap.add_argument('--height', type=int, default=480)
ap.add_argument('--port', type=int, default=5600); ap.add_argument('--host', default='127.0.0.1')
ap.add_argument('--model', default=os.path.join(HERE, 'models', 'face_landmarker.task'))
ap.add_argument('--calib', default=os.path.join(HERE, 'calib.json'))
ap.add_argument('--no-window', action='store_true'); ap.add_argument('--seconds', type=float, default=0, help='exit after N s (tests)')
ap.add_argument('--snapshot', default='', help='save the debug frame to this path before exiting')
ap.add_argument('--screen', default='', help='WxH of the monitor for the fullscreen calibration window (default: auto)')
args = ap.parse_args()

# ---------------- landmark indices (MediaPipe face mesh) ----------------
# eye A = subject's right eye (image left when not mirrored), eye B = subject's left eye
EYE_A = dict(outer=33, inner=133, up=159, down=145, iris=468)
EYE_B = dict(outer=263, inner=362, up=386, down=374, iris=473)
K_IRIS_H, K_IRIS_V = 110.0, 90.0       # deg of gaze per unit iris ratio (ratio 0.5 = iris at the corner)
EMA = 0.45                             # smoothing of the screen point
BLINK_TH = 0.75                        # eyeBlink blendshape score above which the eye counts as closed (looking down at the screen lowers the lids ~0.5)
OPEN_FRAC = 0.35                       # ... or lid gap below this fraction of the driver's own open-eye baseline (90th pct of the last 30 s)

# ---------------- calibration ----------------
class Calib:
    """affine (gaze_h, gaze_v) -> (sx, sy). Default: centre at the current gaze, ~50 deg across the width, 32 deg down the height."""
    def __init__(self):
        self.A = None; self.center = (0.0, 0.0); self.points = []; self.flip_x = False; self.flip_y = False
    def default_from_center(self, gh, gv):
        self.center = (gh, gv); self.A = None
    def fit(self, samples):   # samples: list of ((gh, gv), (sx, sy))
        X = np.array([[1, g[0], g[1]] for g, _ in samples]); Y = np.array([s for _, s in samples])
        self.A, *_ = np.linalg.lstsq(X, Y, rcond=None); self.points = samples
    def map(self, gh, gv):
        if self.A is not None:
            sx, sy = np.array([1, gh, gv]) @ self.A; return float(sx), float(sy)
        return 0.5 + (gh - self.center[0]) / 50.0, 0.5 + (gv - self.center[1]) / 32.0
    def save(self, path):
        json.dump({'A': None if self.A is None else self.A.tolist(), 'center': list(self.center), 'flip_x': self.flip_x, 'flip_y': self.flip_y}, open(path, 'w'))
    def load(self, path):
        if not os.path.exists(path): return False
        d = json.load(open(path)); self.A = None if d['A'] is None else np.array(d['A']); self.center = tuple(d['center']); self.flip_x = d.get('flip_x', False); self.flip_y = d.get('flip_y', False); return True

calib = Calib(); calib_loaded = calib.load(args.calib)

# ---------------- model ----------------
opts = vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=args.model), running_mode=vision.RunningMode.VIDEO,
                                    num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
landmarker = vision.FaceLandmarker.create_from_options(opts)
cap = cv2.VideoCapture(args.cam); cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
if not cap.isOpened(): sys.exit(f'cannot open camera {args.cam}')
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); addr = (args.host, args.port)

def rot_to_euler(R):
    """face frame -> camera frame rotation. Returns yaw (+ = face turned to its left as seen in the unmirrored image... sign is
    absorbed by the calibration), pitch (+ = looking down), roll in degrees."""
    fwd = R @ np.array([0.0, 0.0, 1.0])            # the face's nose direction in camera coordinates
    yaw = math.degrees(math.atan2(fwd[0], fwd[2])); pitch = -math.degrees(math.atan2(fwd[1], math.hypot(fwd[0], fwd[2])))
    up = R @ np.array([0.0, 1.0, 0.0]); roll = math.degrees(math.atan2(up[0], up[1]))
    return yaw, pitch, roll

def eye_ratios(P, e):
    """iris offset inside the eye socket, both normalised by the eye width. hx: + = iris towards the eye's inner corner (nose)
    for eye A ... we instead use image-x so both eyes share one sign convention: + = iris moved to image right."""
    o, i, u, d, ir = (P[e[k]] for k in ('outer', 'inner', 'up', 'down', 'iris'))
    w = max(np.linalg.norm(i - o), 1e-3); cx = (o + i) / 2; cy = (u + d) / 2
    return (ir[0] - cx[0]) / w, (ir[1] - cy[1]) / w, np.linalg.norm(u - d) / w   # hx, vy, openness

# ---------------- state ----------------
closed_hist = collections.deque()      # (t, closed) for PERCLOS over 60 s
open_hist = collections.deque(maxlen=900)  # lid gap / eye width samples for the adaptive baseline
last_P = None; sx_s = sy_s = None; blink_start = None; blinks = 0; fps_t = time.time(); fps_n = 0; fps = 0.0
mirror = True; calib_mode = None       # None or dict(step, targets, samples, buf, t0)
TARGETS = [(0.5, 0.5), (0.08, 0.1), (0.92, 0.1), (0.92, 0.9), (0.08, 0.9)]   # centre, TL, TR, BR, BL of the driving window
screen_wh = None
if args.screen: screen_wh = tuple(int(v) for v in args.screen.lower().split('x'))

def start_calib():
    global calib_mode
    calib_mode = dict(step=0, samples=[], buf=[], t0=time.time())
    cv2.namedWindow('calib', cv2.WND_PROP_FULLSCREEN); cv2.setWindowProperty('calib', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

def draw_calib(gh, gv, face):
    global calib_mode
    W, H = screen_wh or (1920, 1080)
    img = np.zeros((H, W, 3), np.uint8); tx, ty = TARGETS[calib_mode['step']]
    cx, cy = int(tx * W), int(ty * H)
    held = time.time() - calib_mode['t0']
    cv2.circle(img, (cx, cy), 28, (40, 40, 40), -1); cv2.circle(img, (cx, cy), 22, (0, 200, 255), 3); cv2.circle(img, (cx, cy), 5, (0, 200, 255), -1)
    n = len(calib_mode['buf'])
    cv2.putText(img, f'Calibration {calib_mode["step"] + 1}/5: look at the dot, keep still ({n} samples)  SPACE = accept   ESC = abort',
                (40, H - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
    if face and held > 0.7: calib_mode['buf'].append((gh, gv))    # ignore the first 0.7 s (saccade to the dot)
    cv2.imshow('calib', img)

def accept_calib():
    global calib_mode
    buf = calib_mode['buf']
    if len(buf) < 5: return
    g = np.median(np.array(buf), axis=0); calib_mode['samples'].append(((float(g[0]), float(g[1])), TARGETS[calib_mode['step']]))
    calib_mode['step'] += 1; calib_mode['buf'] = []; calib_mode['t0'] = time.time()
    if calib_mode['step'] >= len(TARGETS):
        calib.fit(calib_mode['samples']); calib.save(args.calib); print('calibration done, saved to', args.calib, flush=True)
        calib_mode = None; cv2.destroyWindow('calib')

t_start = time.time(); last_pkt = {}
while True:
    ok, frame = cap.read()
    if not ok: time.sleep(0.01); continue
    now = time.time(); h, w = frame.shape[:2]
    res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(now * 1000))
    pkt = dict(t=now, face=False, fps=round(fps, 1), calibrated=calib.A is not None)
    gh = gv = 0.0
    if res.face_landmarks:
        lm = res.face_landmarks[0]; P = np.array([[p.x * w, p.y * h] for p in lm])
        bs = {b.category_name: b.score for b in res.face_blendshapes[0]} if res.face_blendshapes else {}
        if res.facial_transformation_matrixes:
            yaw, pitch, roll = rot_to_euler(np.array(res.facial_transformation_matrixes[0])[:3, :3])
        else: yaw = pitch = roll = 0.0
        hxA, vyA, opA = eye_ratios(P, EYE_A); hxB, vyB, opB = eye_ratios(P, EYE_B)
        hx = (hxA + hxB) / 2; vy = (vyA + vyB) / 2
        blink = max(bs.get('eyeBlinkLeft', 0), bs.get('eyeBlinkRight', 0)); op = (opA + opB) / 2
        open_hist.append(op); base = float(np.percentile(open_hist, 90)) if len(open_hist) > 30 else max(op, 0.25)
        closed = bool(blink > BLINK_TH or (blink > 0.45 and op < OPEN_FRAC * base))   # both cues must agree unless the blendshape is near-certain
        # gaze angle: the subject looking to the image's right means (from the camera) their eyes rotate to the image right too
        # unmirrored frame: looking to YOUR right moves the irises to image-LEFT (hx < 0) and the nose to camera -x (yaw < 0),
        # so both terms are negated to get gh > 0 = right. flip_x / flip_y (keys X / Y) invert an axis if your camera differs.
        gh = (-yaw - K_IRIS_H * hx) * (-1 if calib.flip_x else 1)
        gv = (pitch + K_IRIS_V * vy) * (-1 if calib.flip_y else 1)
        sx, sy = calib.map(gh, gv) if not closed else (sx_s if sx_s is not None else 0.5, sy_s if sy_s is not None else 0.5)
        if sx_s is None or abs(sx - sx_s) > 0.2 or abs(sy - sy_s) > 0.2: sx_s, sy_s = sx, sy       # saccade: snap
        else: sx_s += EMA * (sx - sx_s); sy_s += EMA * (sy - sy_s)
        # blink / PERCLOS
        closed_hist.append((now, closed))
        while closed_hist and now - closed_hist[0][0] > 60: closed_hist.popleft()
        perclos = sum(c for _, c in closed_hist) / max(len(closed_hist), 1)
        if closed and blink_start is None: blink_start = now
        if not closed and blink_start is not None:
            if now - blink_start > 0.08: blinks += 1
            blink_start = None
        closure = (now - blink_start) if blink_start else 0.0
        pkt.update(face=True, gaze_h=round(gh, 2), gaze_v=round(gv, 2), head_yaw=round(yaw, 1), head_pitch=round(pitch, 1), head_roll=round(roll, 1),
                   iris_h=round(hx, 3), iris_v=round(vy, 3), sx=round(sx_s, 4), sy=round(sy_s, 4), closed=closed, eye_open=round(1 - blink, 2),
                   closure=round(closure, 2), perclos=round(perclos, 3), blinks=blinks, lid=round(op / max(base, 1e-3), 2),
                   look=dict(l=round(bs.get('eyeLookOutRight', 0) + bs.get('eyeLookInLeft', 0), 2), r=round(bs.get('eyeLookOutLeft', 0) + bs.get('eyeLookInRight', 0), 2),
                             u=round(bs.get('eyeLookUpLeft', 0) + bs.get('eyeLookUpRight', 0), 2), d=round(bs.get('eyeLookDownLeft', 0) + bs.get('eyeLookDownRight', 0), 2)))
        if not args.no_window or args.snapshot:
            for idx in range(0, 468, 2): cv2.circle(frame, (int(P[idx, 0]), int(P[idx, 1])), 1, (0, 170, 0), -1)
            for e in (EYE_A, EYE_B):
                for k in ('outer', 'inner', 'up', 'down'): cv2.circle(frame, tuple(P[e[k]].astype(int)), 3, (0, 255, 255), -1)
                cv2.line(frame, tuple(P[e['outer']].astype(int)), tuple(P[e['inner']].astype(int)), (0, 255, 255), 1); cv2.line(frame, tuple(P[e['up']].astype(int)), tuple(P[e['down']].astype(int)), (0, 255, 255), 1)
                ic = P[e['iris']]; r = np.linalg.norm(P[e['iris'] + 1] - ic)
                cv2.circle(frame, tuple(ic.astype(int)), int(max(r, 2)) + 1, (0, 0, 255) if closed else (0, 255, 0), 2)
                cv2.arrowedLine(frame, tuple(ic.astype(int)), (int(ic[0] - 40 * math.sin(math.radians(gh))), int(ic[1] - 40 * math.sin(math.radians(gv)))), (0, 200, 255), 2, tipLength=0.35)
            nose = P[1]; L = 110
            cv2.arrowedLine(frame, tuple(nose.astype(int)), (int(nose[0] - L * math.sin(math.radians(gh))), int(nose[1] - L * math.sin(math.radians(gv)))), (255, 128, 0), 4, tipLength=0.25)
            cv2.arrowedLine(frame, tuple(nose.astype(int)), (int(nose[0] - L * 0.6 * math.sin(math.radians(-yaw))), int(nose[1] - L * 0.6 * math.sin(math.radians(pitch)))), (255, 0, 255), 3, tipLength=0.3)
            last_P = P
        if calib_mode is not None and not args.no_window: draw_calib(gh, gv, True)
    else:
        sx_s = sy_s = None
        if calib_mode is not None and not args.no_window: draw_calib(0, 0, False)
    last_pkt = pkt
    try: sock.sendto(json.dumps(pkt, default=lambda o: o.item() if hasattr(o, 'item') else str(o)).encode(), addr)
    except OSError: pass
    fps_n += 1
    if now - fps_t >= 1.0: fps = fps_n / (now - fps_t); fps_t = now; fps_n = 0
    if not args.no_window or args.snapshot:
        view = cv2.flip(frame, 1) if mirror else frame
        def put(y, s, c=(255, 255, 255)): cv2.putText(view, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 1, cv2.LINE_AA)
        cv2.rectangle(view, (0, 0), (w, 118), (0, 0, 0), -1)
        put(20, f'EYE TRACKER  {fps:4.1f} fps   face: {"yes" if pkt["face"] else "NO"}   calib: {"5-pt" if calib.A is not None else "default (press K)"}', (0, 255, 255))
        if pkt['face']:
            put(42, f'head  yaw {pkt["head_yaw"]:+6.1f}  pitch {pkt["head_pitch"]:+6.1f}  roll {pkt["head_roll"]:+6.1f}')
            put(62, f'iris  h {pkt["iris_h"]:+.3f}  v {pkt["iris_v"]:+.3f}     gaze  h {gh:+6.1f}  v {gv:+6.1f} deg')
            put(82, f'screen x {pkt["sx"]:+.2f} y {pkt["sy"]:+.2f}   eyes {"CLOSED" if pkt["closed"] else "open"} lid {pkt["lid"]:.2f}  blinks {blinks}  PERCLOS {pkt["perclos"]:.2f}',
                (0, 80, 255) if pkt['closed'] else (255, 255, 255))
            # mini screen map
            mx, my, mw, mh = w - 170, 6, 160, 90
            cv2.rectangle(view, (mx, my), (mx + mw, my + mh), (70, 70, 70), 1)
            gx, gy = int(mx + min(max(pkt['sx'], -0.05), 1.05) * mw), int(my + min(max(pkt['sy'], -0.05), 1.05) * mh)
            cv2.circle(view, (gx, gy), 6, (0, 200, 255), -1)
        put(104, f'K calibrate  C centre  X/Y flip axis  S save  L load  F mirror  Q quit   | arrows: orange = gaze, magenta = head, cyan = iris', (160, 160, 160))
        if not args.no_window:
            cv2.imshow('eye tracker', view)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord('q')):
                if calib_mode is not None: calib_mode = None; cv2.destroyWindow('calib')
                else: break
            elif k == ord('k') and calib_mode is None: start_calib()
            elif k == ord(' ') and calib_mode is not None: accept_calib()
            elif k == ord('c') and pkt['face']: calib.default_from_center(gh, gv); calib.save(args.calib); print('centre calibrated', flush=True)
            elif k == ord('s'): calib.save(args.calib); print('saved', args.calib, flush=True)
            elif k == ord('l'): print('loaded' if calib.load(args.calib) else 'no calib file', flush=True)
            elif k == ord('f'): mirror = not mirror
            elif k == ord('x'): calib.flip_x = not calib.flip_x; calib.save(args.calib); print('flip_x', calib.flip_x, flush=True)
            elif k == ord('y'): calib.flip_y = not calib.flip_y; calib.save(args.calib); print('flip_y', calib.flip_y, flush=True)
    if args.seconds and now - t_start > args.seconds:
        if args.snapshot:
            cv2.imwrite(args.snapshot, view); print('snapshot', args.snapshot)
            if last_P is not None:   # magnified face crop (2.5x) for reports
                x0, y0 = np.maximum(last_P.min(0) - 40, 0).astype(int); x1, y1 = np.minimum(last_P.max(0) + 40, (w - 1, h - 1)).astype(int)
                crop = frame[y0:y1, x0:x1]; crop = cv2.resize(crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                if mirror: crop = cv2.flip(crop, 1)
                fp = args.snapshot.replace('.png', '_face.png'); cv2.imwrite(fp, crop); print('snapshot', fp)
        break
print('last packet:', json.dumps(last_pkt)); cap.release()
try: landmarker.close()
except Exception: pass
cv2.destroyAllWindows()
