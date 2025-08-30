import math
import random
import pygame

class Ball:
    def __init__(self, screen, radius):
        self.screen = screen
        self.radius = radius
        self.x = screen.get_width() / 2
        self.y = screen.get_height() / 2

        self.speed = 12

        angle = random.uniform(-0.8, 0.8)
        self.velocity = [
            math.cos(angle) * self.speed * random.choice([-1, 1]),
            math.sin(angle) * self.speed
        ]


        self.MAX_BOUNCE_DEG = 60
        self._EPS = 0.01

    def draw(self):
        pygame.draw.circle(self.screen, (255, 255, 255),
                           (int(self.x), int(self.y)), self.radius)

    def update(self):
        self.collide_walls()
        self.x += self.velocity[0]
        self.y += self.velocity[1]

    def gety(self):
        return self.y

    def reset(self, direction=None):
        W, H = self.screen.get_width(), self.screen.get_height()
        self.x = W / 2
        self.y = H / 2

        if direction is None:
            dir_sign = random.choice([-1, 1])
        else:
            dir_sign = 1 if direction == "right" else -1

        angle = random.uniform(-0.7, 0.7)
        self.velocity = [
            dir_sign * math.cos(angle) * self.speed,
            math.sin(angle) * self.speed
        ]

    def collide_walls(self):
        W, H = self.screen.get_width(), self.screen.get_height()
        r = self.radius

        if self.y - r <= 0:
            self.y = r + self._EPS
            self.velocity[1] = abs(self.velocity[1])  # go down
        elif self.y + r >= H:
            self.y = H - r - self._EPS
            self.velocity[1] = -abs(self.velocity[1])  # go up

    def paddleCollision(self, paddles):
        if isinstance(paddles, (list, tuple)):
            for p in paddles:
                self._collide_paddle(p)
        else:
            self._collide_paddle(paddles)

    def _collide_paddle(self, paddle):
        rect = paddle.rect
        r = self.radius
        closest_x = max(rect.left, min(self.x, rect.right))
        closest_y = max(rect.top,  min(self.y, rect.bottom))
        dx = self.x - closest_x
        dy = self.y - closest_y
        if dx*dx + dy*dy < r*r:
            hit_right_face = (self.x >= rect.centerx)
            if hit_right_face:
                self.x = rect.right + r + self._EPS
            else:
                self.x = rect.left - r - self._EPS
            relative = (self.y - rect.centery) / (rect.height / 2)
            relative = max(-1.0, min(1.0, relative))
            max_angle = math.radians(self.MAX_BOUNCE_DEG)
            out_angle = relative * max_angle
            if hit_right_face:
                vx =  math.cos(out_angle) * self.speed
                vy =  math.sin(out_angle) * self.speed
                if vx <= 0:
                    vx = abs(vx) if vx != 0 else self.speed
            else:
                vx = -math.cos(out_angle) * self.speed
                vy =  math.sin(out_angle) * self.speed
                if vx >= 0:
                    vx = -abs(vx) if vx != 0 else -self.speed
            self.velocity[0] = vx
            self.velocity[1] = vy
