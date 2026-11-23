"""In-window tuning panel; shares the driver's existing feedback connection."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import time

import pygame

from tuning import DEFAULT_PATH, LIMITS, ForceSettings, save_settings

BG = (17, 23, 30)
CARD = (26, 34, 44)
TEXT = (229, 237, 244)
MUTED = (144, 161, 178)
GREEN = (79, 221, 168)
AMBER = (255, 189, 94)
BLUE = (111, 172, 255)

SLIDERS = (
    ('strength', 'Overall strength'),
    ('centering', 'Centering'),
    ('damping', 'Damping'),
    ('speed_effect', 'Speed effect'),
    ('neutral_degrees', 'Center neutral zone'),
)


class Dashboard:
    width = 360
    height = 720

    def __init__(self, settings=None, path=DEFAULT_PATH, x=960):
        self.settings = settings or ForceSettings()
        self.saved = self.settings
        self.path = path
        self.x = x
        self.selected = 0
        self.dragging = None
        self.history = deque(maxlen=120)
        self.last_sample = 0
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ffb-save')
        self.saving = None
        self.saving_settings = None
        self.message = ''
        self.font = pygame.font.Font(None, 23)
        self.small = pygame.font.Font(None, 19)
        self.title = pygame.font.Font(None, 29)
        self.save_button = pygame.Rect(x + 20, 651, 99, 32)
        self.reset_button = pygame.Rect(x + 129, 651, 99, 32)
        self.off_button = pygame.Rect(x + 238, 651, 102, 32)

    def track(self, index):
        return pygame.Rect(self.x + 22, 426 + index * 46, 316, 6)

    def _set(self, index, fraction):
        key = SLIDERS[index][0]
        low, high = LIMITS[key]
        value = round(low + max(0, min(1, fraction)) * (high - low), 3)
        self.settings = replace(self.settings, **{key: value})
        self.message = ''

    def _save(self):
        if self.saving is None:
            self.saving_settings = self.settings
            self.saving = self.pool.submit(save_settings, self.settings, self.path)

    def poll_save(self):
        if self.saving is not None and self.saving.done():
            try:
                self.saving.result()
                self.saved = self.saving_settings
                self.message = ('Saved for the next session' if self.saved == self.settings else
                                'Saved snapshot; newer edits are unsaved')
            except Exception as exc:
                self.message = 'Save failed: ' + str(exc)
            self.saving = None

    def handle(self, events):
        """Returns an off request; never arms feedback or sends serial itself."""
        off = False
        self.poll_save()
        for event in events:
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.off_button.collidepoint(event.pos):
                    off = True
                elif self.save_button.collidepoint(event.pos):
                    self._save()
                elif self.reset_button.collidepoint(event.pos):
                    self.settings = ForceSettings()
                    self.message = 'Original tuning restored; Save to keep'
                else:
                    for index in range(len(SLIDERS)):
                        track = self.track(index)
                        if track.inflate(12, 26).collidepoint(event.pos):
                            self.selected = self.dragging = index
                            self._set(index, (event.pos[0] - track.x) / track.width)
            elif event.type == pygame.MOUSEMOTION and self.dragging is not None:
                if event.buttons[0]:
                    track = self.track(self.dragging)
                    self._set(self.dragging, (event.pos[0] - track.x) / track.width)
                else:
                    self.dragging = None
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self.dragging = None
            elif event.type == pygame.WINDOWFOCUSLOST:
                self.dragging = None
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_UP, pygame.K_DOWN):
                    self.selected = (self.selected + (1 if event.key == pygame.K_DOWN else -1)) % len(SLIDERS)
                elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    key = SLIDERS[self.selected][0]
                    low, high = LIMITS[key]
                    fraction = (getattr(self.settings, key) - low) / (high - low)
                    self._set(self.selected, fraction + (0.01 if event.key == pygame.K_RIGHT else -0.01))
                elif event.key == pygame.K_s and event.mod & pygame.KMOD_CTRL:
                    self._save()
        return off

    def draw(self, screen, feedback, speed, throttle, brake, warning, drive_armed, usb_warning=''):
        self.poll_save()
        x = self.x
        screen.fill(BG, (x, 0, self.width, self.height))

        def text(value, y, color=TEXT, left=20, font=None):
            screen.blit((font or self.font).render(str(value), True, color), (x + left, y))

        text('FORCE CONTROL', 20, font=self.title)
        text('Live tuning / saved on this laptop', 50, MUTED, font=self.small)
        age = time.monotonic() - feedback.last_telemetry
        fresh = age < 0.5
        state = 'FEEDBACK ON' if feedback.enabled else 'FEEDBACK OFF'
        text(state if fresh else 'TELEMETRY STALE', 79, GREEN if feedback.enabled and fresh else AMBER)
        text('Driving armed' if drive_armed else 'Driving disarmed', 81, MUTED, left=213, font=self.small)

        pygame.draw.rect(screen, CARD, (x + 16, 109, 328, 149), border_radius=8)
        text(f'{speed:5.1f} km/h', 122, font=self.title)
        text(f'{feedback.angle:+7.1f} deg', 122, BLUE, left=191, font=self.title)
        text('Vehicle speed', 149, MUTED, font=self.small)
        text('Wheel angle', 149, MUTED, left=191, font=self.small)
        text(f'PWM {feedback.pwm:+6.1f}%', 177, GREEN)
        text(f'{feedback.velocity:+6.0f} deg/s', 177, MUTED, left=191)
        for label, value, y, color in [('Throttle', throttle, 211, GREEN), ('Brake', brake, 233, AMBER)]:
            text(label, y - 3, MUTED, font=self.small)
            pygame.draw.rect(screen, BG, (x + 86, y, 182, 8), border_radius=4)
            pygame.draw.rect(screen, color, (x + 86, y, round(182 * max(0, min(1, value))), 8), border_radius=4)
            text(f'{value:4.0%}', y - 4, left=280, font=self.small)

        if fresh and time.monotonic() - self.last_sample >= 0.1:
            self.history.append((feedback.angle, feedback.pwm))
            self.last_sample = time.monotonic()
        graph = pygame.Rect(x + 20, 286, 320, 64)
        pygame.draw.rect(screen, CARD, graph, border_radius=6)
        pygame.draw.line(screen, MUTED, (graph.left, graph.centery), (graph.right, graph.centery), 1)
        for channel, limit, color in ((0, 450, BLUE), (1, 75, GREEN)):
            points = [(graph.left + i * graph.width / 119,
                       graph.centery - max(-1, min(1, pair[channel] / limit)) * 28)
                      for i, pair in enumerate(self.history)]
            if len(points) > 1:
                pygame.draw.lines(screen, color, False, points, 2)
        text('ANGLE +/-450 deg', 265, BLUE, font=self.small)
        text('PWM +/-75%', 265, GREEN, left=210, font=self.small)
        fault = usb_warning or (feedback.fault if feedback.fault not in ('none', 'disarmed') else '') or warning
        text((fault or 'Link healthy')[:48], 361, AMBER if fault else MUTED, font=self.small)

        for index, (key, label) in enumerate(SLIDERS):
            track = self.track(index)
            value = getattr(self.settings, key)
            low, high = LIMITS[key]
            fraction = (value - low) / (high - low)
            color = GREEN if index == self.selected else MUTED
            text(label, track.y - 22, color, font=self.small)
            formatted = f'{value:.2f} deg' if key == 'neutral_degrees' else f'{value * 100:.0f}%'
            text(formatted, track.y - 22, left=266, font=self.small)
            pygame.draw.rect(screen, CARD, track, border_radius=3)
            pygame.draw.rect(screen, color, (track.x, track.y, round(track.width * fraction), track.height), border_radius=3)
            pygame.draw.circle(screen, TEXT, (round(track.x + track.width * fraction), track.centery), 6)

        text('Drag sliders / arrows adjust selected setting', 634, MUTED, font=self.small)
        for button, label, color in ((self.save_button, 'Saving...' if self.saving else 'Save', GREEN),
                                     (self.reset_button, 'Reset', MUTED), (self.off_button, 'FFB OFF', AMBER)):
            pygame.draw.rect(screen, CARD, button, border_radius=5)
            surface = self.small.render(label, True, color)
            screen.blit(surface, surface.get_rect(center=button.center))
        message = self.message or ('Unsaved changes' if self.saved != self.settings else 'Settings saved / F toggles feedback')
        text(message[:51], 694, MUTED, font=self.small)

    def close(self):
        self.pool.shutdown(wait=True)
