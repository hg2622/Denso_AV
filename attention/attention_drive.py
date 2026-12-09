#!/usr/bin/env python
"""In-car CARLA driving world + Tesla-style driver-attention monitor (env: b2d).

The car drives itself (Traffic Manager autopilot) through a city map full of NPC cars and pedestrians that are kept
spawned around you. The view is the driver's seat (left/right/rear mirrors as insets). Gaze packets from eye_tracker.py
(UDP, port 5600) are projected onto the screen and the monitor decides, every frame, what the driver is looking at:
  zones      ROAD (windshield), MIRROR_L / MIRROR_R / MIRROR_REAR, DASH (instrument cluster), OFF (outside the window)
  hazards    vehicles / pedestrians within 45 m in front are projected to the screen; a hazard is "seen" when the gaze point
             enters its box. Hazards that stay > 1.5 s in front without ever being looked at are counted as MISSED.
  eyes-off   Tesla logic: eyes off the road (and not a < 1 s mirror / dash glance) for longer than the speed-dependent limit
             -> blue bar warning -> red flashing "PAY ATTENTION" -> strike. 3 strikes = Autopilot disengages for 60 s (you drive: WASD).
  drowsy     PERCLOS > 0.25 over the last minute or an eye closure > 0.5 s -> DROWSY alert (also eyes-off).
  no face    driver not detected -> treated as eyes-off after 1 s.
An attention score (0-100) is updated continuously and the whole stream is logged to attention/logs/<timestamp>.csv.

Keys: P autopilot on/off, W/S/A/D manual override (auto-returns to autopilot 4 s after the last key unless P was used),
      SPACE brake, TAB driver-seat / hood view, M mirrors, B hazard boxes, G gaze dot, F fullscreen, R new spawn, ESC quit.
Usage: python attention_drive.py [--map Town10HD_Opt] [--cars 40] [--walkers 40] [--res 1600x900] [--windowed] [--filter vehicle.tesla.model3]
"""
import argparse, csv, json, math, os, queue, random, socket, sys, time, collections
import numpy as np, carla, pygame
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import score as scoremod

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--map', default='Town10HD_Opt'); ap.add_argument('--port', type=int, default=2000); ap.add_argument('--tm-port', type=int, default=8000)
ap.add_argument('--cars', type=int, default=40); ap.add_argument('--walkers', type=int, default=40); ap.add_argument('--radius', type=float, default=120)
ap.add_argument('--res', default=''); ap.add_argument('--windowed', action='store_true'); ap.add_argument('--filter', default='vehicle.tesla.model3')
ap.add_argument('--gaze-port', type=int, default=5600); ap.add_argument('--fps', type=int, default=20)
ap.add_argument('--seconds', type=float, default=0, help='exit after N s (tests)'); ap.add_argument('--snapshot', default='', help='save screenshots to this prefix every 5 s (tests)')
ap.add_argument('--fake-gaze', action='store_true', help='no tracker: gaze wanders around the screen (tests)')
ap.add_argument('--seed', type=int, default=None)
ap.add_argument('--km-floor', type=float, default=100.0, help='score normalisation floor in km (formula is per 100 km over 30 days; 100 = score reads as 100 - net points on short drives)')
ap.add_argument('--weather', default='clear', choices=['clear', 'sunset', 'rain', 'night_rain'])
args = ap.parse_args()
if args.seed is not None: random.seed(args.seed)

# ---------------- CARLA ----------------
client = carla.Client('localhost', args.port); client.set_timeout(10.0)
for _try in range(60):
    try: client.get_world().get_map().name; break
    except RuntimeError: print(f'waiting for the CARLA server on port {args.port} ... ({_try + 1}/60)', flush=True); time.sleep(5)
else: sys.exit('CARLA server not reachable - start it with: bash ~/carla_ws/carla_server.sh')
client.set_timeout(300.0)
if client.get_world().get_map().name.split('/')[-1] != args.map: print('loading', args.map, flush=True); client.load_world(args.map)
world = client.get_world(); cmap = world.get_map(); bpl = world.get_blueprint_library()
settings = world.get_settings(); settings.synchronous_mode = True; settings.fixed_delta_seconds = 1.0 / args.fps; world.apply_settings(settings)
tm = client.get_trafficmanager(args.tm_port); tm.set_synchronous_mode(True); tm.set_global_distance_to_leading_vehicle(2.5)
tm.set_hybrid_physics_mode(True); tm.set_hybrid_physics_radius(args.radius); world.set_pedestrians_cross_factor(0.3)
spawn_pts = cmap.get_spawn_points()
WEATHERS = {'clear': carla.WeatherParameters.ClearNoon, 'sunset': carla.WeatherParameters.ClearSunset, 'rain': carla.WeatherParameters.HardRainNoon, 'night_rain': carla.WeatherParameters.HardRainNight}
WEATHER_W = {'clear': 0.0, 'sunset': 0.5, 'rain': 0.5, 'night_rain': 1.0}; weather_names = list(WEATHERS); weather = args.weather; world.set_weather(WEATHERS[weather])
car_bps = [b for b in bpl.filter('vehicle.*') if int(b.get_attribute('number_of_wheels')) == 4 and not any(k in b.id for k in ('firetruck', 'ambulance', 'police', 'carlacola', 'sprinter', 't2', 'cybertruck'))]
walker_bps = bpl.filter('walker.pedestrian.*'); ctrl_bp = bpl.find('controller.ai.walker')

# ---------------- pygame window ----------------
pygame.init(); pygame.font.init(); info = pygame.display.Info()
if args.res: W, H = (int(v) for v in args.res.lower().split('x'))
else: W, H = (1600, 900) if args.windowed else (info.current_w, info.current_h)
flags = pygame.HWSURFACE | pygame.DOUBLEBUF | (0 if args.windowed else pygame.FULLSCREEN)
screen = pygame.display.set_mode((W, H), flags); pygame.display.set_caption('Driver attention — CARLA'); clock = pygame.time.Clock()
F = pygame.font.SysFont('dejavusansmono', 16); FB = pygame.font.SysFont('dejavusansmono', 22, bold=True); FH = pygame.font.SysFont('dejavusans', 44, bold=True)
MW, MH = W // 5, H // 6                      # mirror inset size
ZONES = {'MIRROR_L': pygame.Rect(12, H - MH - 12, MW, MH), 'MIRROR_R': pygame.Rect(W - MW - 12, H - MH - 12, MW, MH),
         'MIRROR_REAR': pygame.Rect(W // 2 - MW // 2, 12, MW, MH // 2 + 20), 'DASH': pygame.Rect(W // 2 - 190, H - 120, 380, 120)}
ROAD = pygame.Rect(int(0.1 * W), int(0.06 * H), int(0.8 * W), int(0.66 * H))
# ---------------- bird's-eye map (road network prerendered once; the trail is painted onto it, coloured by risk) ----------------
MAP_SCALE = 1.5; MINI = 300; wps = cmap.generate_waypoints(2.0); xs = [w.transform.location.x for w in wps]; ys = [w.transform.location.y for w in wps]
MX0, MY0 = min(xs) - 30, min(ys) - 30; MAPW, MAPH = int((max(xs) - MX0 + 30) * MAP_SCALE), int((max(ys) - MY0 + 30) * MAP_SCALE)
map_surf = pygame.Surface((MAPW, MAPH)); map_surf.fill((18, 18, 22))
def m2p(x, y): return int((x - MX0) * MAP_SCALE), int((y - MY0) * MAP_SCALE)
for w in wps: pygame.draw.circle(map_surf, (70, 70, 78), m2p(w.transform.location.x, w.transform.location.y), 2)
def risk_color(r): r = min(max(r / 0.6, 0.0), 1.0); return (int(60 + 195 * r), int(220 - 160 * r), int(90 - 60 * r))
show_map = True; trail_prev = None

# ---------------- hero + cameras ----------------
def spawn_hero():
    bp = bpl.find(args.filter); bp.set_attribute('role_name', 'hero')
    if bp.has_attribute('color'): bp.set_attribute('color', '20,20,20')
    for sp in random.sample(spawn_pts, len(spawn_pts)):
        a = world.try_spawn_actor(bp, sp)
        if a: return a
    sys.exit('no free spawn point for the hero')
hero = spawn_hero(); ext = hero.bounding_box.extent
hero.set_autopilot(True, args.tm_port); tm.auto_lane_change(hero, True); tm.vehicle_percentage_speed_difference(hero, -10); tm.ignore_lights_percentage(hero, 0)
hero.set_light_state(carla.VehicleLightState(carla.VehicleLightState.LowBeam | carla.VehicleLightState.Position))
CAMS = {'driver': carla.Transform(carla.Location(x=0.28, y=-0.38, z=1.18)),     # driver's eye point (left-hand drive)
        'hood': carla.Transform(carla.Location(x=ext.x + 0.3, z=1.1))}
FOV = 95.0
sensors, frames = {}, {}
def add_cam(name, tf, w, h, fov):
    b = bpl.find('sensor.camera.rgb'); b.set_attribute('image_size_x', str(w)); b.set_attribute('image_size_y', str(h)); b.set_attribute('fov', str(fov))
    b.set_attribute('motion_blur_intensity', '0.0'); s = world.spawn_actor(b, tf, attach_to=hero); q = queue.Queue()
    s.listen(lambda img, q=q: q.put(img)); sensors[name] = (s, q)
def build_cams(view):
    for s, _ in sensors.values(): s.stop(); s.destroy()
    sensors.clear(); frames.clear()
    add_cam('main', CAMS[view], W, H, FOV)
    add_cam('mirror_l', carla.Transform(carla.Location(x=0.6, y=-1.05, z=1.05), carla.Rotation(yaw=200)), MW, MH, 60)
    add_cam('mirror_r', carla.Transform(carla.Location(x=0.6, y=1.05, z=1.05), carla.Rotation(yaw=160)), MW, MH, 60)
    add_cam('mirror_rear', carla.Transform(carla.Location(x=-0.3, z=1.3), carla.Rotation(yaw=180)), MW, MH // 2 + 20, 50)
view = 'driver'; build_cams(view)
def to_surface(img, flip=False):
    a = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))[:, :, :3][:, :, ::-1]
    if flip: a = a[:, ::-1]
    return pygame.surfarray.make_surface(np.ascontiguousarray(a.swapaxes(0, 1)))
# camera intrinsics for projecting hazards (main camera)
fx = W / (2.0 * math.tan(math.radians(FOV) / 2.0)); K = np.array([[fx, 0, W / 2.0], [0, fx, H / 2.0], [0, 0, 1]])
def project(loc_world, cam_tf):
    """world location -> (u, v, depth) in the main camera image, or None if behind."""
    p = np.array([loc_world.x, loc_world.y, loc_world.z, 1.0]); M = np.array(cam_tf.get_inverse_matrix()); c = M @ p   # camera frame (x fwd, y right, z up)
    if c[0] <= 0.3: return None
    uv = K @ np.array([c[1], -c[2], c[0]]); return uv[0] / uv[2], uv[1] / uv[2], c[0]

# ---------------- NPC traffic around the hero ----------------
cars, walkers, ctrls = [], [], []
def hero_loc(): return hero.get_transform().location
def spawn_cars(n):
    hl = hero_loc(); pts = [p for p in spawn_pts if 15 < p.location.distance(hl) < args.radius]; random.shuffle(pts)
    batch = []
    for p in pts[:n]:
        bp = random.choice(car_bps)
        if bp.has_attribute('color'): bp.set_attribute('color', random.choice(bp.get_attribute('color').recommended_values))
        bp.set_attribute('role_name', 'npc'); batch.append(carla.command.SpawnActor(bp, p).then(carla.command.SetAutopilot(carla.command.FutureActor, True, args.tm_port)))
    ok = 0
    for r in client.apply_batch_sync(batch, True):
        if not r.error: cars.append(r.actor_id); ok += 1
    for a in world.get_actors(cars[-ok:] if ok else []):
        tm.vehicle_percentage_speed_difference(a, random.uniform(-15, 25)); tm.auto_lane_change(a, random.random() < 0.5)
        if random.random() < 0.5: a.set_light_state(carla.VehicleLightState.LowBeam)
    return ok
def spawn_walkers(n):
    hl = hero_loc(); locs = []
    for _ in range(n * 6):
        l = world.get_random_location_from_navigation()
        if l and l.distance(hl) < args.radius: locs.append(l)
        if len(locs) >= n: break
    batch = []
    for l in locs:
        bp = random.choice(walker_bps)
        if bp.has_attribute('is_invincible'): bp.set_attribute('is_invincible', 'true')
        batch.append(carla.command.SpawnActor(bp, carla.Transform(l)))
    ids = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]
    cres = client.apply_batch_sync([carla.command.SpawnActor(ctrl_bp, carla.Transform(), wid) for wid in ids], True)
    world.tick()
    for wid, r in zip(ids, cres):
        if r.error: continue
        c = world.get_actor(r.actor_id); c.start(); c.go_to_location(world.get_random_location_from_navigation()); c.set_max_speed(random.uniform(0.8, 2.2))
        walkers.append(wid); ctrls.append(r.actor_id)
    return len(ctrls)
def cull_far():
    hl = hero_loc(); gone = 0
    for a in world.get_actors(cars):
        if a.get_location().distance(hl) > args.radius * 1.6: a.destroy(); cars.remove(a.id); gone += 1
    for w, c in list(zip(walkers, ctrls)):
        wa = world.get_actor(w)
        if wa is None or wa.get_location().distance(hl) > args.radius * 1.3:
            ca = world.get_actor(c)
            if ca: ca.stop(); ca.destroy()
            if wa: wa.destroy()
            walkers.remove(w); ctrls.remove(c); gone += 1
    return gone
world.tick(); print(f'traffic: {spawn_cars(args.cars)} cars, {spawn_walkers(args.walkers)} walkers around the hero', flush=True)

# ---------------- gaze input ----------------
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sock.setblocking(False)
try: sock.bind(('127.0.0.1', args.gaze_port))
except OSError as e: print('gaze port busy:', e)
gaze = {'face': False, 't': 0.0}; fake_target = [0.5, 0.4]
def read_gaze():
    global gaze
    while True:
        try: data, _ = sock.recvfrom(4096)
        except BlockingIOError: break
        try: gaze = json.loads(data.decode())
        except ValueError: pass
    if args.fake_gaze:
        if random.random() < 0.02: fake_target[:] = [random.uniform(-0.1, 1.1), random.uniform(0.0, 1.05)]
        gaze = {'face': True, 't': time.time(), 'sx': fake_target[0] + random.gauss(0, 0.01), 'sy': fake_target[1] + random.gauss(0, 0.01), 'closed': random.random() < 0.05, 'perclos': 0.05, 'closure': 0.0, 'head_yaw': 0.0, 'head_pitch': 0.0, 'eye_open': 0.9, 'fps': 30}

# ---------------- attention monitor ----------------
class Monitor:
    """Tesla-style cabin-camera logic + hazard-awareness bookkeeping."""
    def __init__(self):
        self.zone = 'NO_FACE'; self.off_road_since = None; self.glance_since = None; self.warn_level = 0; self.strikes = 0; self.strike_t = 0
        self.score = 100.0; self.drowsy = False; self.ap_lockout_until = 0; self.events = collections.deque(maxlen=8); self.hazards = {}; self.seen = 0; self.missed = 0
        self.zone_time = collections.Counter(); self.last_t = time.time()
    def log_event(self, s):
        self.events.append((time.time(), s)); print(f'[{time.strftime("%H:%M:%S")}] {s}', flush=True)
    def classify(self, g):
        if time.time() - g.get('t', 0) > 3.0: return 'NO_TRACKER', None       # no packets at all: tracker not running -> no penalty
        if not g.get('face') or time.time() - g.get('t', 0) > 0.6: return 'NO_FACE', None
        if g.get('closed'): return 'EYES_CLOSED', None
        px, py = g['sx'] * W, g['sy'] * H
        if not (0 <= px < W and 0 <= py < H): return 'OFF', (px, py)
        for z, r in ZONES.items():
            if r.collidepoint(px, py): return z, (px, py)
        if ROAD.collidepoint(px, py): return 'ROAD', (px, py)
        return 'CABIN', (px, py)            # inside the window but not on road/mirrors/dash: side pillars, roof, door
    def update(self, g, speed_kmh, autopilot, dt):
        now = time.time(); zone, px = self.classify(g); self.zone = zone; self.zone_time[zone] += dt
        limit = 2.0 if speed_kmh < 30 else (1.4 if speed_kmh < 70 else 1.0)         # allowed eyes-off time (Tesla: shorter at speed)
        on_road = zone == 'ROAD'; glance_ok = zone in ('MIRROR_L', 'MIRROR_R', 'MIRROR_REAR', 'DASH') or zone == 'EYES_CLOSED' and g.get('closure', 0) < 0.4
        self.drowsy = g.get('face', False) and (g.get('perclos', 0) > 0.25 or g.get('closure', 0) > 0.5)
        if on_road or zone == 'NO_TRACKER': self.off_road_since = None; self.glance_since = None
        else:
            if glance_ok:
                if self.glance_since is None: self.glance_since = now
                if now - self.glance_since < 1.0: self.off_road_since = None          # short mirror / dash check is fine
                elif self.off_road_since is None: self.off_road_since = self.glance_since + 1.0
            else:
                self.glance_since = None
                if self.off_road_since is None: self.off_road_since = now + (1.0 if zone == 'NO_FACE' else 0.0)
        off = max(0.0, now - self.off_road_since) if self.off_road_since else 0.0
        if self.drowsy: off = max(off, limit + 0.1)
        new_level = 0 if off < limit else (1 if off < limit + 2.0 else 2)
        if new_level == 2 and now - self.strike_t > 6.0 and autopilot:
            self.strikes += 1; self.strike_t = now; self.log_event(f'STRIKE {self.strikes}/3: eyes off road {off:.1f}s at {speed_kmh:.0f} km/h' + (' (drowsy)' if self.drowsy else ''))
            if self.strikes >= 3: self.ap_lockout_until = now + 60; self.strikes = 0; self.log_event('AUTOPILOT DISENGAGED for 60 s - take the wheel (WASD)')
        if new_level != self.warn_level and new_level == 1: self.log_event(f'warning: eyes off road ({zone})')
        self.warn_level = new_level
        # attention score: decays while off-road / drowsy / warnings, recovers on the road
        target = 100.0 if on_road or zone == 'NO_TRACKER' or (glance_ok and off == 0) else (40.0 if new_level == 0 else 10.0)
        if self.drowsy: target = min(target, 20.0)
        self.score += (target - self.score) * (0.6 if target < self.score else 0.25) * dt
        return off, limit
    def update_hazards(self, actors, cam_tf, g):
        """actors: list of carla actors in front. Returns list of (rect, dist, seen_recently, kind) for drawing."""
        now = time.time(); out = []; live = set()
        gp = (g['sx'] * W, g['sy'] * H) if g.get('face') and not g.get('closed') and 'sx' in g else None
        hl = hero.get_transform().location
        for a in actors:
            tf = a.get_transform(); bb = a.bounding_box; d = tf.location.distance(hl)
            if d > 45: continue
            pts = [project(v, cam_tf) for v in bb.get_world_vertices(tf)]
            if any(p is None for p in pts): continue
            us = [p[0] for p in pts]; vs = [p[1] for p in pts]
            r = pygame.Rect(min(us), min(vs), max(us) - min(us), max(vs) - min(vs))
            if r.right < 0 or r.left > W or r.bottom < 0 or r.top > H or r.width > W * 0.9: continue
            live.add(a.id); h = self.hazards.setdefault(a.id, {'first': now, 'seen_t': None, 'counted': False, 'kind': 'walker' if 'walker' in a.type_id else 'vehicle'})
            if gp and r.inflate(70, 70).collidepoint(gp):
                if h['seen_t'] is None: self.seen += 1
                h['seen_t'] = now
            if h['seen_t'] is None and not h['counted'] and now - h['first'] > 1.5 and d < 30:
                h['counted'] = True; self.missed += 1
            out.append((r, d, h['seen_t'] is not None and now - h['seen_t'] < 2.0, h['kind'], h['counted'] and h['seen_t'] is None))
        for k in list(self.hazards):
            if k not in live: del self.hazards[k]
        return out
mon = Monitor()

# ---------------- logging ----------------
os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True); log_path = os.path.join(HERE, 'logs', time.strftime('attention_%Y%m%d_%H%M%S.csv'))
logf = open(log_path, 'w', newline=''); logw = csv.writer(logf)
json.dump({'map': args.map, 'scale': MAP_SCALE, 'x0': MX0, 'y0': MY0, 'wp': [[round(x, 1), round(y, 1)] for x, y in zip(xs[::2], ys[::2])]}, open(log_path.replace('.csv', '_map.json'), 'w'))
scorer = scoremod.AttentionScore(km_floor=args.km_floor); hands_t = time.time(); glance_since = None; prev_loc = None
logw.writerow(['t', 'sim_t', 'speed_kmh', 'autopilot', 'face', 'sx', 'sy', 'zone', 'eyes_off_s', 'limit_s', 'warn', 'strikes', 'drowsy', 'perclos', 'head_yaw', 'head_pitch', 'score', 'hazards', 'seen_total', 'missed_total', 'x', 'y', 'D', 'S', 'risk', 'att_score', 'att_score_raw', 'net_pts', 'km', 'ttc', 'headway', 'ped_dist', 'junction', 'weather', 'hands_off', 'glance_s', 'r10', 'z', 'event'])

# ---------------- main loop ----------------
autopilot = True; manual_until = 0; manual_mode = False; show_mirrors = True; show_boxes = True; show_gaze = True; running = True
ctrl = carla.VehicleControl(); t0 = time.time(); last_topup = t0; last_snap = t0; sim_t = 0.0; help_until = t0 + 12
def set_autopilot(on):
    global autopilot
    autopilot = on; hero.set_autopilot(on, args.tm_port)
    if not on: hero.apply_control(carla.VehicleControl(brake=0.0))
def respawn():
    global hero
    for s, _ in sensors.values(): s.stop(); s.destroy()
    hero.set_autopilot(False, args.tm_port); hero.destroy(); hero = spawn_hero(); hero.set_autopilot(True, args.tm_port); build_cams(view)
while running:
    dt = clock.tick(args.fps) / 1000.0 if False else 1.0 / args.fps
    for ev in pygame.event.get():
        if ev.type == pygame.QUIT: running = False; print('exit: window QUIT event', flush=True)
        elif ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE: running = False; print('exit: ESC pressed', flush=True)
            elif ev.key == pygame.K_p: manual_mode = autopilot; set_autopilot(not autopilot); mon.log_event('autopilot ' + ('ON' if autopilot else 'OFF (manual)'))
            elif ev.key == pygame.K_TAB: view = 'hood' if view == 'driver' else 'driver'; build_cams(view)
            elif ev.key == pygame.K_m: show_mirrors = not show_mirrors
            elif ev.key == pygame.K_b: show_boxes = not show_boxes
            elif ev.key == pygame.K_g: show_gaze = not show_gaze
            elif ev.key == pygame.K_h: help_until = time.time() + 12
            elif ev.key == pygame.K_r: respawn()
            elif ev.key == pygame.K_f: pygame.display.toggle_fullscreen()
            elif ev.key == pygame.K_v: show_map = not show_map
            elif ev.key == pygame.K_c: weather = weather_names[(weather_names.index(weather) + 1) % len(weather_names)]; world.set_weather(WEATHERS[weather]); mon.log_event('weather: ' + weather)
    keys = pygame.key.get_pressed(); now = time.time()
    drive_keys = keys[pygame.K_w] or keys[pygame.K_s] or keys[pygame.K_a] or keys[pygame.K_d] or keys[pygame.K_SPACE]
    if drive_keys or keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]: hands_t = now      # Shift = hands on the wheel (torque sensor stand-in)
    locked = now < mon.ap_lockout_until
    if drive_keys:
        manual_until = now + 4.0
        if autopilot: set_autopilot(False)
    if autopilot and locked: set_autopilot(False); mon.log_event('autopilot unavailable (lockout)')
    if not autopilot and not manual_mode and not locked and now > manual_until: set_autopilot(True)
    if not autopilot:
        ctrl.throttle = 0.7 if keys[pygame.K_w] else 0.0; ctrl.brake = 0.8 if keys[pygame.K_s] or keys[pygame.K_SPACE] else (0.3 if locked and not keys[pygame.K_w] else 0.0)
        st = (-0.5 if keys[pygame.K_a] else 0) + (0.5 if keys[pygame.K_d] else 0); ctrl.steer = ctrl.steer * 0.7 + st * 0.3 if st else ctrl.steer * 0.6
        ctrl.hand_brake = False; ctrl.reverse = False; hero.apply_control(ctrl)
    world.tick(); sim_t += 1.0 / args.fps
    for name, (s, q) in sensors.items():
        try: frames[name] = q.get(timeout=2.0)
        except queue.Empty: pass
    read_gaze(); v = hero.get_velocity(); speed = 3.6 * math.hypot(v.x, v.y)
    off, limit = mon.update(gaze, speed, autopilot, dt)
    # hazards in front
    cam_tf = sensors['main'][0].get_transform(); htf = hero.get_transform(); fwd = htf.get_forward_vector(); hl = htf.location
    cands = []
    for a in list(world.get_actors().filter('vehicle.*')) + list(world.get_actors().filter('walker.pedestrian.*')):
        if a.id == hero.id: continue
        d = a.get_location() - hl
        if d.x * fwd.x + d.y * fwd.y > 2.0 and d.length() < 45: cands.append(a)
    boxes = mon.update_hazards(cands, cam_tf, gaze)
    # ---- scene demand features: lead gap / TTC / headway in my lane corridor, nearest pedestrian, junction, weather
    right = htf.get_right_vector(); vh = v.x * fwd.x + v.y * fwd.y; lead_gap = None; closing = 0.0; ped_dist = None
    for a in cands:
        d = a.get_location() - hl; lon = d.x * fwd.x + d.y * fwd.y; lat = abs(d.x * right.x + d.y * right.y)
        if 'walker' in a.type_id: ped_dist = min(ped_dist, d.length()) if ped_dist is not None else d.length()
        if lat < 2.2 and lon > 0:
            gap = lon - ext.x - a.bounding_box.extent.x
            if lead_gap is None or gap < lead_gap:
                va = a.get_velocity(); lead_gap = max(gap, 0.1); closing = vh - (va.x * fwd.x + va.y * fwd.y)
    ttc = lead_gap / closing if (lead_gap is not None and closing > 0.2) else None
    headway = lead_gap / vh if (lead_gap is not None and vh > 1.0) else None
    junction = cmap.get_waypoint(hl, project_to_road=True).is_junction
    hands_off = autopilot and (now - hands_t) > 30.0
    on_road_raw = mon.zone in ('ROAD', 'NO_TRACKER')
    if on_road_raw: glance_since = None
    elif glance_since is None: glance_since = now
    glance_s = (now - glance_since) if glance_since else 0.0
    step_m = hl.distance(prev_loc) if prev_loc else 0.0; prev_loc = hl
    scorer.update(dt, step_m if step_m < 20 else 0.0, on_road_raw, glance_s, gaze.get('perclos', 0.0) or 0.0, hands_off, ttc, headway, ped_dist, junction, WEATHER_W[weather], sim_t)
    raw_score = min(100.0, max(0.0, 100.0 - scoremod.LAMBDA * scorer.net * 100.0 / max(scorer.km, 0.05)))
    # trail on the bird's-eye map
    tp = m2p(hl.x, hl.y)
    if trail_prev is not None and trail_prev != tp: pygame.draw.line(map_surf, risk_color(scorer.risk), trail_prev, tp, 3)
    if scorer.in_event and scorer.event_t < dt * 1.5: pygame.draw.circle(map_surf, (255, 60, 60), tp, 5, 2)
    trail_prev = tp
    # ---- draw ----
    if 'main' in frames: screen.blit(to_surface(frames['main']), (0, 0))
    if show_boxes:
        for r, d, seen, kind, missed in boxes:
            col = (60, 220, 90) if seen else ((255, 60, 60) if missed else (255, 170, 0))
            pygame.draw.rect(screen, col, r, 2); screen.blit(F.render(f'{kind} {d:.0f}m' + ('  seen' if seen else ('  MISSED' if missed else '')), True, col), (r.left, max(r.top - 18, 0)))
    if show_mirrors:
        for name, z in (('mirror_l', 'MIRROR_L'), ('mirror_r', 'MIRROR_R'), ('mirror_rear', 'MIRROR_REAR')):
            if name in frames:
                r = ZONES[z]; screen.blit(to_surface(frames[name], flip=True), r.topleft); pygame.draw.rect(screen, (30, 30, 30), r, 3)
    # dash / instrument cluster
    dr = ZONES['DASH']; s = pygame.Surface(dr.size, pygame.SRCALPHA); s.fill((10, 10, 14, 215)); screen.blit(s, dr.topleft)
    screen.blit(FH.render(f'{speed:3.0f}', True, (240, 240, 240)), (dr.x + 20, dr.y + 22)); screen.blit(F.render('km/h', True, (160, 160, 160)), (dr.x + 112, dr.y + 50))
    apc = (90, 160, 255) if autopilot else ((255, 80, 80) if locked else (200, 200, 200))
    screen.blit(FB.render('AUTOPILOT' if autopilot else ('AP LOCKED %ds' % (mon.ap_lockout_until - now) if locked else 'MANUAL'), True, apc), (dr.x + 180, dr.y + 24))
    screen.blit(F.render(f'{mon.zone_time["ROAD"] / max(sum(mon.zone_time.values()), 1e-6) * 100:3.0f}% eyes on road', True, (170, 170, 170)), (dr.x + 180, dr.y + 56))
    # driver monitor panel
    px, py = 12, 12; p = pygame.Surface((420, 230), pygame.SRCALPHA); p.fill((0, 0, 0, 150)); screen.blit(p, (px, py))
    sc = (60, 220, 90) if mon.score > 70 else ((255, 170, 0) if mon.score > 40 else (255, 60, 60))
    screen.blit(FB.render('DRIVER MONITOR', True, (255, 255, 255)), (px + 10, py + 6))
    pygame.draw.rect(screen, (50, 50, 50), (px + 10, py + 36, 400, 14)); pygame.draw.rect(screen, sc, (px + 10, py + 36, int(4 * mon.score), 14))
    screen.blit(F.render(f'attention {mon.score:3.0f}', True, sc), (px + 300, py + 52))
    zc = {'ROAD': (60, 220, 90), 'NO_FACE': (255, 60, 60), 'NO_TRACKER': (160, 160, 160), 'OFF': (255, 60, 60), 'EYES_CLOSED': (255, 120, 0)}.get(mon.zone, (255, 200, 0))
    lines = [(f'gaze zone   {mon.zone}', zc), (f'eyes off    {off:4.1f} s   (limit {limit:.1f} s at this speed)', (255, 255, 255) if off < limit else (255, 80, 80)),
             (f'drowsy      {"YES" if mon.drowsy else "no"}   PERCLOS {gaze.get("perclos", 0):.2f}  closure {gaze.get("closure", 0):.1f}s', (255, 80, 80) if mon.drowsy else (255, 255, 255)),
             (f'head        yaw {gaze.get("head_yaw", 0):+5.1f}  pitch {gaze.get("head_pitch", 0):+5.1f}   tracker {gaze.get("fps", 0):.0f} fps', (200, 200, 200)),
             (f'strikes     {mon.strikes}/3     hazards seen {mon.seen}  missed {mon.missed}', (255, 255, 255)),
             (f'calibrated  {"yes" if gaze.get("calibrated") else "NO - press K in the tracker window"}', (200, 200, 200) if gaze.get('calibrated') else (255, 170, 0))]
    for i, (txt, c) in enumerate(lines): screen.blit(F.render(txt, True, c), (px + 10, py + 72 + 22 * i))
    for i, (te, e) in enumerate(list(mon.events)[-4:]): screen.blit(F.render(time.strftime('%H:%M:%S', time.localtime(te)) + ' ' + e, True, (255, 200, 120)), (px, py + 240 + 18 * i))
    # bird's-eye inset (north-up, centred on the car) + context score panel
    if show_map:
        mr = pygame.Rect(W - MINI - 12, 12, MINI, MINI); crop = pygame.Rect(tp[0] - MINI // 2, tp[1] - MINI // 2, MINI, MINI)
        sub = pygame.Surface((MINI, MINI)); sub.fill((18, 18, 22)); sub.blit(map_surf, (0, 0), crop); screen.blit(sub, mr.topleft)
        yaw = math.radians(htf.rotation.yaw); c0 = (mr.centerx, mr.centery)
        tri = [(c0[0] + 9 * math.cos(yaw), c0[1] + 9 * math.sin(yaw)), (c0[0] + 7 * math.cos(yaw + 2.5), c0[1] + 7 * math.sin(yaw + 2.5)), (c0[0] + 7 * math.cos(yaw - 2.5), c0[1] + 7 * math.sin(yaw - 2.5))]
        pygame.draw.polygon(screen, (255, 255, 255), tri); pygame.draw.rect(screen, (60, 60, 70), mr, 2)
        screen.blit(F.render(f'trail {scorer.km:.2f} km  (V hides)', True, (200, 200, 200)), (mr.x + 6, mr.y + 4))
        PW = 470; sp = pygame.Rect(W - PW - 12, mr.bottom + 6, PW, 150); ps = pygame.Surface(sp.size, pygame.SRCALPHA); ps.fill((0, 0, 0, 150)); screen.blit(ps, sp.topleft)
        rc = risk_color(scorer.risk)
        screen.blit(FB.render(f'ATTENTION SCORE {scorer.score:5.1f}', True, (60, 220, 90) if scorer.score > 80 else ((255, 170, 0) if scorer.score > 50 else (255, 60, 60))), (sp.x + 8, sp.y + 4))
        rows = [(f'risk  {scorer.risk:.2f}  = D {scorer.D:.2f} - S {scorer.S:.2f}' + (f' + z {scorer.z:.1f}' if scorer.z > 0 else ''), rc),
                (f'demand  ttc {"-" if ttc is None else f"{ttc:.1f}s"}  hw {"-" if headway is None else f"{headway:.1f}s"}  ped {"-" if ped_dist is None else f"{ped_dist:.0f}m"}  J {int(junction)}  W {WEATHER_W[weather]:.1f}', (220, 220, 220)),
                (f'supply  glance {glance_s:.1f}s  off10s {scorer.c.get("r_raw", 0):.2f}  perclos {gaze.get("perclos", 0) or 0:.2f}  hands {"OFF" if hands_off else "on"}', (255, 120, 120) if hands_off else (220, 220, 220)),
                (f'events {scorer.events}  risk-s {scorer.risk_int:.2f}  net {scorer.net:+.1f} pts  credit {min(scoremod.CREDIT_CAP, scoremod.K_PLUS * scorer.credit_min):.1f}', (220, 220, 220)),
                (f'raw formula @ {scorer.km:.2f} km: {raw_score:.0f}   (floor {args.km_floor:.0f} km)   weather: {weather} (C)', (150, 150, 150))]
        for i, (txt, c) in enumerate(rows): screen.blit(F.render(txt, True, c), (sp.x + 8, sp.y + 32 + 22 * i))
        pygame.draw.rect(screen, (50, 50, 50), (sp.x + 8, sp.y + 142, PW - 16, 5)); pygame.draw.rect(screen, rc, (sp.x + 8, sp.y + 142, int((PW - 16) * scorer.risk), 5))
        if hands_off: screen.blit(FB.render('HANDS ON WHEEL: tap Shift', True, (255, 120, 120)), (sp.x + 8, sp.bottom + 6))
    # warnings (Tesla style: blue bar at the top -> red flashing)
    if mon.warn_level >= 1 or mon.drowsy:
        red = mon.warn_level >= 2 or mon.drowsy; flash = red and int(now * 4) % 2 == 0
        bar = pygame.Surface((W, 54), pygame.SRCALPHA); bar.fill((220, 30, 30, 230) if flash else ((40, 90, 220, 220) if not red else (120, 20, 20, 230))); screen.blit(bar, (0, 0))
        msg = 'DROWSINESS DETECTED - STAY ALERT' if mon.drowsy else ('PAY ATTENTION TO THE ROAD' if red else 'Keep your eyes on the road')
        screen.blit(FB.render(msg, True, (255, 255, 255)), (W // 2 - FB.size(msg)[0] // 2, 14))
    if locked:
        m = 'AUTOPILOT DISENGAGED - TAKE OVER (W/S/A/D)'; screen.blit(FH.render(m, True, (255, 70, 70)), (W // 2 - FH.size(m)[0] // 2, H // 2 - 30))
    if show_gaze and gaze.get('face') and 'sx' in gaze:
        gx, gy = int(min(max(gaze['sx'], -0.02), 1.02) * W), int(min(max(gaze['sy'], -0.02), 1.02) * H)
        pygame.draw.circle(screen, (0, 200, 255) if not gaze.get('closed') else (255, 80, 0), (gx, gy), 14, 3); pygame.draw.circle(screen, (0, 200, 255), (gx, gy), 3)
    elif show_gaze: screen.blit(FB.render('EYE TRACKER OFFLINE (bash attention/tracker.sh)' if mon.zone == 'NO_TRACKER' else 'NO DRIVER FACE', True, (255, 60, 60)), (W // 2 - 90, H // 2 + 120))
    if now < help_until:
        hs = ['P autopilot  WASD/Space drive (manual, back to autopilot 4 s after the last key)  TAB view  M mirrors  B boxes  G gaze  V map  C weather  Shift hands-on  R respawn  ESC quit',
              'look at the road / mirrors / dash: eyes off the road beyond the limit -> warning -> strike; 3 strikes = autopilot lockout']
        for i, s_ in enumerate(hs): screen.blit(F.render(s_, True, (230, 230, 230)), (W // 2 - F.size(s_)[0] // 2, H - 215 + 20 * i))
    pygame.display.flip()
    logw.writerow([f'{now:.3f}', f'{sim_t:.2f}', f'{speed:.1f}', int(autopilot), int(bool(gaze.get('face'))), gaze.get('sx', ''), gaze.get('sy', ''), mon.zone, f'{off:.2f}', limit, mon.warn_level, mon.strikes,
                   int(mon.drowsy), gaze.get('perclos', ''), gaze.get('head_yaw', ''), gaze.get('head_pitch', ''), f'{mon.score:.1f}', len(boxes), mon.seen, mon.missed, f'{hl.x:.1f}', f'{hl.y:.1f}', f'{scorer.D:.3f}', f'{scorer.S:.3f}', f'{scorer.risk:.3f}', f'{scorer.score:.1f}', f'{raw_score:.1f}', f'{scorer.net:.2f}', f'{scorer.km:.3f}', '' if ttc is None else f'{ttc:.2f}', '' if headway is None else f'{headway:.2f}', '' if ped_dist is None else f'{ped_dist:.1f}', int(junction), WEATHER_W[weather], int(hands_off), f'{glance_s:.2f}', f'{scorer.c.get("r_raw", 0):.2f}', f'{scorer.z:.2f}', int(scorer.in_event)])
    if now - last_topup > 5.0:
        last_topup = now; g = cull_far(); nc = spawn_cars(args.cars - len(cars)) if len(cars) < args.cars * 0.8 else 0; nw = spawn_walkers(args.walkers - len(walkers)) if len(walkers) < args.walkers * 0.8 else 0
        if g or nc or nw: print(f'traffic top-up: -{g} +{nc} cars +{nw} walkers (now {len(cars)} cars, {len(walkers)} walkers)', flush=True)
    if args.snapshot and now - last_snap > 5.0:
        last_snap = now; path = f'{args.snapshot}_{int(now - t0):03d}.png'; pygame.image.save(screen, path); print('snapshot', path, flush=True)
    if args.seconds and now - t0 > args.seconds: running = False

# ---------------- cleanup ----------------
print(f'eyes on road {mon.zone_time["ROAD"] / max(sum(mon.zone_time.values()), 1e-6) * 100:.0f}%  hazards seen {mon.seen} missed {mon.missed}  attention score {scorer.score:.1f} ({scorer.events} events, {scorer.risk_int:.2f} risk-s, {scorer.km:.2f} km)  log: {log_path}', flush=True)
pygame.image.save(map_surf, log_path.replace('.csv', '_trail.png'))
logf.close()
for s, _ in sensors.values(): s.stop(); s.destroy()
for c in world.get_actors(ctrls): c.stop()
client.apply_batch([carla.command.DestroyActor(x) for x in ctrls + walkers + cars + [hero.id]])
settings.synchronous_mode = False; settings.fixed_delta_seconds = None; world.apply_settings(settings); tm.set_synchronous_mode(False)
pygame.quit()
