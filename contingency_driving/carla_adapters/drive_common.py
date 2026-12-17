"""Keyboard driving shared bits: a pygame top-down view in metres (ego-up), keyboard -> (throttle, brake, steer), HUD.

Keys: W/Up throttle, S/Down brake, A/Left and D/Right steer (self-centering), Space handbrake, R reset view scale,
+/- zoom, ESC quit. The view rotates with the ego (image up = ego heading); the ego sits at 60 %% height.
"""
import math
import numpy as np
import pygame


class KeyState:
    """Smooth pedal/steer values from held keys: steer ramps up while held and recentres when released."""
    def __init__(self, steer_rate=1.6, steer_max=1.0):
        self.throttle = 0.0; self.brake = 0.0; self.steer = 0.0; self.handbrake = False; self.quit = False; self.zoom = 0; self.steer_rate = steer_rate; self.steer_max = steer_max; self.select = None

    def poll(self, dt):
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE): self.quit = True
            if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS): self.zoom += 1
            if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS): self.zoom -= 1
            if ev.type == pygame.KEYDOWN and pygame.K_0 <= ev.key <= pygame.K_9: self.select = ev.key - pygame.K_0   # hop onto car N
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_e: self.select = 'next'                                      # hop to the next car
        k = pygame.key.get_pressed()
        self.throttle = 1.0 if (k[pygame.K_w] or k[pygame.K_UP]) else 0.0
        self.brake = 1.0 if (k[pygame.K_s] or k[pygame.K_DOWN]) else 0.0
        self.handbrake = bool(k[pygame.K_SPACE])
        if k[pygame.K_a] or k[pygame.K_LEFT]: self.steer = min(self.steer_max, self.steer + self.steer_rate * dt)
        elif k[pygame.K_d] or k[pygame.K_RIGHT]: self.steer = max(-self.steer_max, self.steer - self.steer_rate * dt)
        else: self.steer = self.steer - math.copysign(min(abs(self.steer), 3.0 * dt), self.steer)
        return self


def bicycle_step(x, y, yaw, v, acc, steer_angle, dt, wheelbase):
    """Kinematic bicycle (rear axle reference), heading right-handed (CCW)."""
    x += v * math.cos(yaw) * dt; y += v * math.sin(yaw) * dt; yaw += v / wheelbase * math.tan(steer_angle) * dt; v = max(0.0, v + acc * dt)
    return x, y, yaw, v


class TopDown:
    def __init__(self, title, size=(1100, 1100), ppm=7.0):
        pygame.init(); self.screen = pygame.display.set_mode(size); pygame.display.set_caption(title); self.font = pygame.font.SysFont('dejavusansmono', 16, bold=True)
        self.small = pygame.font.SysFont('dejavusansmono', 13); self.W, self.H = size; self.ppm = ppm; self.clock = pygame.time.Clock(); self.center = (0.0, 0.0); self.yaw = 0.0

    ROAD = (62, 62, 66); ROAD_EDGE = (95, 95, 100); LANE_MARK = (150, 150, 150); CROSSWALK = (120, 112, 90); BG = (205, 205, 200)

    def set_view(self, cx, cy, yaw, zoom=0):
        self.center = (cx, cy); self.yaw = yaw; self.scale = self.ppm * (1.25 ** zoom); self.overlay = None

    def _ov(self):
        if self.overlay is None: self.overlay = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
        return self.overlay

    def end_overlay(self):
        if self.overlay is not None: self.screen.blit(self.overlay, (0, 0)); self.overlay = None

    def to_px(self, pts):
        """world (N,2) -> pixels; ego heading points up."""
        p = np.asarray(pts, float).reshape(-1, 2) - self.center; th = math.pi / 2 - self.yaw; c, s = math.cos(th), math.sin(th)
        q = np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c], 1) * self.scale
        return np.stack([self.W / 2 + q[:, 0], self.H * 0.62 - q[:, 1]], 1)

    def poly(self, pts, color, width=0, alpha=None):
        px = self.to_px(pts)
        if len(px) < 3: return
        if alpha is None: pygame.draw.polygon(self.screen, color, px.tolist(), width)
        else:
            srf = pygame.Surface((self.W, self.H), pygame.SRCALPHA); pygame.draw.polygon(srf, (*color, alpha), px.tolist(), width); self.screen.blit(srf, (0, 0))

    def line(self, pts, color, width=1, dashed=False, alpha=None):
        """alpha (0-255) draws onto a per-frame overlay (call end_overlay() before the HUD)."""
        px = self.to_px(pts)
        if len(px) < 2: return
        surf = self.screen if alpha is None else self._ov(); col = color if alpha is None else (*color[:3], int(max(0, min(255, alpha))))
        if not dashed: pygame.draw.lines(surf, col, False, px.tolist(), width); return
        for i in range(0, len(px) - 1, 2): pygame.draw.line(surf, col, px[i].tolist(), px[i + 1].tolist(), width)

    def dots(self, pts, color, every=10, r=2, end_r=5, alpha=None):
        """Time ticks along a trajectory (every `every` samples) and a bigger dot at its end point."""
        px = self.to_px(pts); surf = self.screen if alpha is None else self._ov(); col = color if alpha is None else (*color[:3], int(max(0, min(255, alpha))))
        for i in range(every, len(px) - 1, every): pygame.draw.circle(surf, col, (int(px[i, 0]), int(px[i, 1])), r)
        if len(px): pygame.draw.circle(surf, col, (int(px[-1, 0]), int(px[-1, 1])), end_r); pygame.draw.circle(surf, (0, 0, 0, 255) if alpha is not None else (0, 0, 0), (int(px[-1, 0]), int(px[-1, 1])), end_r, 1)

    def box(self, x, y, yaw, length, width, color, outline=(20, 20, 20)):
        c, s = math.cos(yaw), math.sin(yaw); hl, hw = length / 2, width / 2
        pts = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]]) @ np.array([[c, s], [-s, c]]) + [x, y]
        self.poly(pts, color); self.poly(pts, outline, 1); nose = np.array([[hl, 0], [hl * 0.5, hw], [hl * 0.5, -hw]]) @ np.array([[c, s], [-s, c]]) + [x, y]; self.poly(nose, outline, 1)

    def hud(self, lines, color=(255, 230, 90)):
        for i, t in enumerate(lines):
            lab = (self.font if i == 0 else self.small).render(t, True, color); bg = pygame.Surface((lab.get_width() + 8, lab.get_height() + 2)); bg.set_alpha(150); bg.fill((0, 0, 0))
            self.screen.blit(bg, (6, 6 + 22 * i)); self.screen.blit(lab, (10, 8 + 22 * i))

    def panel(self, rows, x0=None, y0=60, w=420):
        """Score table: rows of (label, value text, score in [0,1] or None); the bar is green..red by score."""
        x0 = self.W - w - 10 if x0 is None else x0; bg = pygame.Surface((w, 24 * len(rows) + 12)); bg.set_alpha(170); bg.fill((0, 0, 0)); self.screen.blit(bg, (x0, y0))
        for i, (lab, val, sc) in enumerate(rows):
            y = y0 + 6 + 24 * i; f = self.font if i == 0 else self.small
            self.screen.blit(f.render(lab, True, (235, 235, 235)), (x0 + 8, y))
            if sc is not None:
                col = (int(220 * (1 - sc)), int(200 * sc), 40); pygame.draw.rect(self.screen, (60, 60, 60), (x0 + w - 150, y + 4, 60, 12)); pygame.draw.rect(self.screen, col, (x0 + w - 150, y + 4, int(60 * max(0.0, min(1.0, sc))), 12))
            self.screen.blit(f.render(val, True, (255, 230, 90)), (x0 + w - 84, y))

    def flip(self, fps): pygame.display.flip(); return self.clock.tick(fps)
