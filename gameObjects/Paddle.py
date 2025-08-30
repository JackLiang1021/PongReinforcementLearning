import pygame
import random

class Paddle:
    def __init__(self, screen, x, y, w=10, h=60, speed=10, color="white"):
        self.screen = screen
        self.color = color
        self.speed = speed
        self.rect = pygame.Rect(int(x), int(y), w, h)
        self.target_y = self.rect.centery
        self.deadzone = 30

    def getWidth(self):  return self.rect.width
    def getHeight(self): return self.rect.height
    def getPosition(self): return self.rect.x, self.rect.y

    def move_up(self):
        self.rect.y -= self.speed
        self._clamp_to_screen()

    def move_down(self):
        self.rect.y += self.speed
        self._clamp_to_screen()

    def _clamp_to_screen(self):
        h = self.screen.get_height()
        if self.rect.top < 0:
            self.rect.top = 0
        if self.rect.bottom > h:
            self.rect.bottom = h

    def update(self):
        cy = self.rect.centery
        if abs(self.target_y - cy) > self.deadzone:
            direction = 1 if self.target_y > cy else -1
            self.rect.y += direction * self.speed
            self._clamp_to_screen()
        self.draw()

    def draw(self):
        pygame.draw.rect(self.screen, self.color, self.rect)

    def sety(self, y):
        self.target_y = int(y)
