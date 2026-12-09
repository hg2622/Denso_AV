"""Shared CARLA harness for running a contingency planner LIVE in the simulator (as opposed to the *_carla.py log replays).

LiveWorld: synchronous CARLA at dt, an ego (Lincoln MKZ) spawned on a long stretch of road, Traffic-Manager cars kept
around it (spawned in lane slots ahead/behind, recycled when they fall behind), a collision sensor, a top-down camera
recorded to mp4 with a HUD, per-vehicle state histories in the planners' right-handed frame (x, -y, -yaw), debug
polylines drawn in the world, and ego actuation by velocity tracking (physics on, no teleport: the planner hands over
the pose it wants 0.1 s from now and the car is commanded the linear/angular velocity that reaches it).
"""
import math
import queue
import time
from collections import deque

import numpy as np
import cv2
import carla

from carla_map import nearest_segment, chain_from, chain_points


def to_rh(x, y, yaw_deg):
    """CARLA (left-handed, yaw deg) -> right-handed planner frame (heading rad)."""
    return x, -y, -math.radians(yaw_deg)


def to_carla(x, y, yaw):
    return x, -y, -math.degrees(yaw)


class LiveWorld:
    def __init__(self, polys, port=2000, town='Town05', seed=0, weather='clear_noon', npcs=30, dt=0.1, hist_len=60,
                 record='', size=(1280, 720), cam_height=52.0, min_run=350.0, tm_speed_diff=-50.0):
        self.polys, self.dt, self.hist_len, self.size = polys, dt, hist_len, size
        self.rng = np.random.default_rng(seed)
        self.client = carla.Client('localhost', port); self.client.set_timeout(120.0)
        self.world = self.client.get_world()
        if town and town not in self.world.get_map().name:
            print(f'loading {town} ...', flush=True); self.world = self.client.load_world(town)
        self.cmap = self.world.get_map(); self.lib = self.world.get_blueprint_library()
        st = self.world.get_settings(); st.synchronous_mode = True; st.fixed_delta_seconds = dt; self.world.apply_settings(st)
        self.tm = self.client.get_trafficmanager(port + 6000); self.tm.set_synchronous_mode(True); self.tm.set_random_device_seed(seed)
        self.tm.global_percentage_speed_difference(tm_speed_diff)   # Town05 limits are 30 km/h; -50 %% lets traffic flow near the planners' ~13 m/s target, as nuPlan/Argoverse traffic does
        for act in self.world.get_actors().filter('vehicle.*'): act.destroy()
        if weather != 'keep':
            _W = {'clear_noon': 'ClearNoon', 'clear_sunset': 'ClearSunset', 'cloudy_noon': 'CloudyNoon', 'wet_noon': 'WetNoon'}
            self.world.set_weather(getattr(carla.WeatherParameters, _W[weather]))
        self.world.tick()
        # ---- ego on a long run of road (so the planner has a target lane for the whole clip)
        spawns = self.cmap.get_spawn_points(); self.rng.shuffle(spawns); best, best_len = None, -1.0
        for sp in spawns:
            wp = self.cmap.get_waypoint(sp.location)
            if wp is None or wp.is_junction: continue
            x, y, h = to_rh(sp.location.x, sp.location.y, sp.rotation.yaw); seg = nearest_segment(polys, x, y, heading=h)
            if seg is None: continue
            chain = chain_from(polys, seg, 450.0); pts = chain_points(polys, chain); run = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
            free = 0.0            # junction-free road ahead: the planner should take over on a plain stretch, not inside an intersection
            for sidx in chain:
                if polys[sidx]['is_int']: break
                free += float(np.linalg.norm(np.diff(polys[sidx]['center'][:, :2], axis=0), axis=1).sum())
            if free < 120.0: continue
            if run > best_len: best, best_len = sp, run
            if run >= min_run: break
        eb = self.lib.find('vehicle.lincoln.mkz_2020'); eb.set_attribute('role_name', 'hero'); eb.set_attribute('color', '200,20,20')
        self.ego = self.world.try_spawn_actor(eb, best); assert self.ego is not None, 'ego spawn failed'
        print(f'ego spawned at ({best.location.x:.0f},{best.location.y:.0f}), {best_len:.0f} m of road ahead', flush=True)
        self.ego_ext = self.ego.bounding_box.extent
        # ---- traffic
        self.car_bps = [b for b in self.lib.filter('vehicle.*') if int(b.get_attribute('number_of_wheels')) == 4
                        and not any(k in b.id for k in ('carlacola', 'firetruck', 'ambulance', 'sprinter', 'truck', 'bus', 'fusorosa', 'cybertruck', 't2', 'isetta', 'microlino'))]
        self.npcs = []
        slots = self.lane_slots(self.cmap.get_waypoint(self.ego.get_location()), 15.0, 120.0); self.rng.shuffle(slots)
        for wp in slots:
            if len(self.npcs) >= npcs: break
            if self.clear_of_vehicles(wp.transform.location): self.spawn_npc(wp)
        self.collisions = []
        self.cs = self.world.spawn_actor(self.lib.find('sensor.other.collision'), carla.Transform(), attach_to=self.ego); self.cs.listen(self._on_collision)
        # ---- camera (top-down, follows the ego; image up = ego forward)
        cb = self.lib.find('sensor.camera.rgb'); cb.set_attribute('image_size_x', str(size[0])); cb.set_attribute('image_size_y', str(size[1])); cb.set_attribute('fov', '90')
        self.cam = self.world.spawn_actor(cb, carla.Transform(carla.Location(z=cam_height), carla.Rotation(pitch=-90)), attach_to=self.ego)
        self.q = queue.Queue(); self.cam.listen(self.q.put); self.last_img = np.zeros((size[1], size[0], 3), np.uint8)
        self.writer = cv2.VideoWriter(record, cv2.VideoWriter_fourcc(*'mp4v'), 1.0 / dt, size) if record else None
        self.hist = {}; self.tick_n = 0; self.t0 = time.time()
        for _ in range(3): self.tick()
        print(f'ego + {len(self.npcs)} Traffic-Manager cars', flush=True)

    # ------------------------------------------------------------ traffic
    def lane_slots(self, center_wp, dist_min, dist_max, step=4.0):
        out = []
        for direction in ('next', 'previous'):
            frontier = [center_wp]; d = 0.0
            while d < dist_max and frontier:
                d += step; nxt = []
                for w in frontier: nxt += (w.next(step) if direction == 'next' else w.previous(step))
                frontier = nxt[:6]
                if d < dist_min: continue
                for w in frontier:
                    for ww in (w, w.get_left_lane(), w.get_right_lane()):
                        if ww is not None and ww.lane_type == carla.LaneType.Driving and not ww.is_junction: out.append(ww)
        return out

    def clear_of_vehicles(self, loc, margin=9.0):
        return all(v.get_location().distance(loc) > margin for v in [self.ego] + self.npcs if v.is_alive)

    def spawn_npc(self, wp):
        bp = self.car_bps[int(self.rng.integers(len(self.car_bps)))]
        if bp.has_attribute('color'): cols = bp.get_attribute('color').recommended_values; bp.set_attribute('color', cols[int(self.rng.integers(len(cols)))])
        bp.set_attribute('role_name', 'npc'); tf = wp.transform; tf.location.z += 0.3
        v = self.world.try_spawn_actor(bp, tf)
        if v: v.set_autopilot(True, self.tm.get_port()); self.tm.vehicle_percentage_speed_difference(v, float(self.rng.uniform(-65, -35))); self.npcs.append(v)
        return v

    def recycle_far_npcs(self, max_dist=110.0):
        el = self.ego.get_location(); far = [v for v in self.npcs if v.is_alive and v.get_location().distance(el) > max_dist]
        if not far: return
        slots = self.lane_slots(self.cmap.get_waypoint(el), 40.0, 95.0); self.rng.shuffle(slots); used = []
        for v in far:
            for wp in slots:
                loc = wp.transform.location
                if self.clear_of_vehicles(loc) and all(loc.distance(u) > 9.0 for u in used):
                    tf = wp.transform; tf.location.z += 0.3; v.set_transform(tf); v.set_target_velocity(carla.Vector3D(0, 0, 0))
                    v.set_target_angular_velocity(carla.Vector3D(0, 0, 0)); self.hist.pop(v.id, None); used.append(loc); break

    def _on_collision(self, e):
        t = self.world.get_snapshot().timestamp.elapsed_seconds
        if self.collisions and self.collisions[-1][2] == e.other_actor.id and t - self.collisions[-1][0] < 2.0: self.collisions[-1] = (t, self.collisions[-1][1], e.other_actor.id); return
        self.collisions.append((t, e.other_actor.type_id, e.other_actor.id))

    # ------------------------------------------------------------ stepping + state
    def tick(self):
        self.world.tick(); self.tick_n += 1
        try:
            im = self.q.get(timeout=5.0)
            while not self.q.empty(): im = self.q.get_nowait()
            self.last_img = np.frombuffer(im.raw_data, dtype=np.uint8).reshape((im.height, im.width, 4))[:, :, :3].copy()
        except queue.Empty: pass
        for v in [self.ego] + self.npcs:
            if not v.is_alive: continue
            tf = v.get_transform(); vel = v.get_velocity(); x, y, yaw = to_rh(tf.location.x, tf.location.y, tf.rotation.yaw)
            self.hist.setdefault(v.id, deque(maxlen=self.hist_len)).append((x, y, yaw, vel.x, -vel.y))
        if self.tick_n % 20 == 0: self.recycle_far_npcs()

    @property
    def sim_t(self): return self.tick_n * self.dt

    def hist_array(self, v, n):
        buf = self.hist.get(v.id, []); arr = np.full((n, 5), np.nan)
        if buf: b = np.array(buf)[-n:]; arr[-len(b):] = b
        return arr

    def ego_state(self):
        """centre (x, y, heading) right-handed, speed [m/s], acceleration estimate along the heading."""
        h = self.hist_array(self.ego, 3); v = math.hypot(h[-1, 3], h[-1, 4])
        vp = math.hypot(h[-2, 3], h[-2, 4]) if not np.isnan(h[-2, 3]) else v
        return h[-1, :3].copy(), v, (v - vp) / self.dt

    def others(self, n, max_dist=120.0):
        """[(actor, hist (n,5), half_len, half_wid)] for live NPCs within max_dist."""
        el = self.ego.get_location(); out = []
        for v in self.npcs:
            if not v.is_alive or v.get_location().distance(el) > max_dist: continue
            e = v.bounding_box.extent; out.append((v, self.hist_array(v, n), e.x, e.y))
        return out

    # ------------------------------------------------------------ actuation
    def drive_to(self, x, y, yaw, speed):
        """Command the ego the velocity that reaches right-handed pose (x, y, yaw) in one dt, at magnitude `speed` (the plan's
        own speed there); yaw rate from the heading difference. Within a bumper's reach of another car it coasts (a commanded
        interpenetration launches cars in PhysX; coasting keeps the contact a real-mass collision)."""
        tx, ty, tyaw = to_carla(x, y, yaw); tf = self.ego.get_transform(); cx, cy = tf.location.x, tf.location.y
        half = self.ego_ext.x
        for o in self.npcs:
            if o.is_alive and tf.location.distance(o.get_location()) < half + o.bounding_box.extent.x + 0.3: return False
        dx, dy = tx - cx, ty - cy; d = math.hypot(dx, dy)
        if d > 0.05: ux, uy = dx / d, dy / d
        else: ux, uy = math.cos(math.radians(tf.rotation.yaw)), math.sin(math.radians(tf.rotation.yaw))
        sp = max(0.0, speed); vx, vy = ux * sp, uy * sp
        dyaw = (tyaw - tf.rotation.yaw + 180.0) % 360.0 - 180.0; wz = max(-120.0, min(120.0, dyaw / self.dt))
        self.ego.set_target_velocity(carla.Vector3D(vx, vy, self.ego.get_velocity().z)); self.ego.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, wz))
        return True

    def follow_chain(self, pts, speed):
        """Warm-up driver: move the ego along polyline pts (right-handed) at `speed`."""
        pose, v, _ = self.ego_state(); d = np.linalg.norm(pts - pose[:2], axis=1); i = int(d.argmin())
        adv = speed * self.dt; j = i
        while j + 1 < len(pts) and adv > 0: adv -= float(np.linalg.norm(pts[j + 1] - pts[j])); j += 1
        j = min(j, len(pts) - 2); tgt = pts[j + 1]; yaw = math.atan2(pts[j + 1, 1] - pts[j, 1], pts[j + 1, 0] - pts[j, 0])
        self.drive_to(float(tgt[0]), float(tgt[1]), yaw, speed)

    # ------------------------------------------------------------ drawing + recording
    def road_z(self, cx, cy, default=0.5):
        wp = self.cmap.get_waypoint(carla.Location(x=cx, y=cy, z=default), project_to_road=True)
        return wp.transform.location.z if wp else default

    def draw_polyline(self, pts, color, z=0.3, thickness=0.08, life=None, step=1, dots=False, dot_size=0.07):
        """pts (N,2+) right-handed. CARLA debug primitives are emissive: pass dark colours (0..90)."""
        life = life if life is not None else self.dt * 1.5; col = carla.Color(*[int(c) for c in color]); locs = []
        for p in pts[::step]:
            cx, cy, _ = to_carla(float(p[0]), float(p[1]), 0.0); locs.append(carla.Location(x=cx, y=cy, z=self.road_z(cx, cy) + z))
        for i in range(len(locs) - 1):
            self.world.debug.draw_line(locs[i], locs[i + 1], thickness=thickness, color=col, life_time=life)
            if dots and i % 3 == 0: self.world.debug.draw_point(locs[i], size=dot_size, color=col, life_time=life)
        return locs

    def draw_point(self, x, y, color, z=0.4, size=0.12, life=None):
        life = life if life is not None else self.dt * 1.5; cx, cy, _ = to_carla(float(x), float(y), 0.0)
        self.world.debug.draw_point(carla.Location(x=cx, y=cy, z=self.road_z(cx, cy) + z), size=size, color=carla.Color(*[int(c) for c in color]), life_time=life)

    def write_frame(self, lines):
        fr = self.last_img.copy()
        for i, line in enumerate(lines):
            (w, h), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(fr, (8, 8 + 24 * i), (16 + w, 30 + 24 * i), (0, 0, 0), -1); cv2.putText(fr, line, (12, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 230, 255), 1, cv2.LINE_AA)
        if self.writer is not None: self.writer.write(fr)
        return fr

    def close(self):
        if self.writer is not None: self.writer.release()
        for s in (self.cam, self.cs):
            try: s.stop(); s.destroy()
            except Exception: pass
        try:
            self.tm.set_synchronous_mode(False); st = self.world.get_settings(); st.synchronous_mode = False; st.fixed_delta_seconds = None; self.world.apply_settings(st)
        except Exception: pass
