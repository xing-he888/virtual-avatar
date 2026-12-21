"""Execute a bounded robot-agent plan against simulated pose, independent of display FPS.

Supports chassis motion (unlimited positive distance, 0-360° turn, per-step and live speed
adjustments), physical neck pan/look_around, and robot-scoped control events (speed, spawn,
reset, listen). Preserves progress telemetry so obstacle stops and live queries are grounded.
"""
import math

MOTION = ('forward', 'back', 'left', 'right')


class Motion:
    def __init__(self, steps, speed=1.0, neck_deg=0.0):
        self.steps = list(steps)
        self.current = None
        self.ready = 0
        self.finished = None
        self.default_speed = float(speed)
        self.speed = self.default_speed
        self.neck_deg = float(neck_deg)
        self._sweep_start = None
        self._sweep_dur = 2.4
        self.origin = None
        self.last = 0.0
        self.angle = 0.0
        self.deadline = 0.0
        self.events = []

    def pop_events(self):
        out, self.events = self.events, []
        return out

    def neck_rad(self):
        return math.radians(self.neck_deg)

    def adjust_speed(self, mult, now=None):
        """Change active speed multiplier without losing destination or remaining distance."""
        mult = float(mult)
        self.speed = mult
        if self.current and self.current[0] in MOTION:
            rem = self._remaining_estimate()
            if rem is not None and now is not None:
                cmd = self.current[0]
                if cmd in ('forward', 'back'):
                    self.deadline = now + max(11.0, (rem * 4.5 + 5.0) / mult)
                else:
                    self.deadline = now + max(11.0, 11.0 / mult)

    def _progress(self, d):
        if not self.current or self.current[0] not in MOTION or self.origin is None:
            return 0.0
        cmd = self.current[0]
        if cmd in ('left', 'right'):
            return math.degrees(self.angle) * (1 if cmd == 'left' else -1)
        return math.dist(self.origin, d.qpos[:2])

    def _remaining_estimate(self):
        if not self.current or self.current[0] not in MOTION:
            return None
        return max(0.0, float(self.current[1]) - getattr(self, '_last_progress', 0.0))

    def snapshot(self, d=None):
        if not self.current or self.current[0] not in MOTION:
            return {
                'action': self.current[0] if self.current else 'idle',
                'target': None,
                'travelled': 0.0,
                'remaining': 0.0,
                'speed_multiplier': round(self.speed, 2),
                'default_speed': round(self.default_speed, 2),
                'neck_deg': round(self.neck_deg, 1),
            }
        prog = self._progress(d) if d is not None else getattr(self, '_last_progress', 0.0)
        target = float(self.current[1])
        rem = max(0.0, target - prog)
        return {
            'action': self.current[0],
            'target': round(target, 3),
            'travelled': round(prog, 3),
            'remaining': round(rem, 3),
            'speed_multiplier': round(self.speed, 2),
            'default_speed': round(self.default_speed, 2),
            'neck_deg': round(self.neck_deg, 1),
        }

    def remaining_plan(self, d):
        """Return uncompleted steps (with current remaining distance) for obstacle reporting."""
        out = []
        if self.current and self.current[0] in MOTION:
            prog = self._progress(d)
            rem = max(0.0, float(self.current[1]) - prog)
            if rem > 0.02:
                step = (self.current[0], round(rem, 3), self.speed) if len(self.current) > 2 else (self.current[0], round(rem, 3))
                out.append(step)
        out.extend(self.steps)
        return out

    def step(self, d):
        if self._sweep_start is not None:
            elapsed = d.time - self._sweep_start
            if elapsed >= self._sweep_dur:
                self.neck_deg = 0.0
                self._sweep_start = None
                self.current = None
                self.ready = d.time + .1
                return 'stop'
            self.neck_deg = 45.0 * math.sin(2.0 * math.pi * elapsed / self._sweep_dur)
            return 'stop'

        if d.time < self.ready:
            return 'stop'
        yaw = 2 * math.atan2(d.qpos[6], d.qpos[3])
        if not self.current:
            if not self.steps:
                return None
            nxt = self.steps.pop(0)
            act = nxt[0]
            if act == 'pan':
                self.neck_deg = float(nxt[1])
                self.events.append(('pan', self.neck_deg))
                self.ready = d.time + .35
                return 'stop'
            if act == 'look_around':
                self.current = nxt
                self._sweep_start = d.time
                self.events.append(('look_around', 1.0))
                return 'stop'
            if act not in MOTION and act != 'stop':
                if act == 'speed':
                    self.default_speed = float(nxt[1])
                elif act == 'adjust_speed':
                    self.adjust_speed(nxt[1], d.time)
                self.events.append((act, nxt[1]))
                self.ready = d.time + .02
                return 'stop'
            self.current = nxt
            self.speed = float(nxt[2]) if len(nxt) > 2 else self.default_speed
            self.origin = d.qpos[:2].copy()
            self.last = yaw
            self.angle = 0.0
            self._last_progress = 0.0
            cmd, target = nxt[0], nxt[1]
            if cmd in ('forward', 'back'):
                self.deadline = d.time + max(11.0, (target * 4.5 + 5.0) / self.speed)
            else:
                self.deadline = d.time + max(11.0, 11.0 / self.speed)
        cmd, target = self.current[0], self.current[1]
        self.angle += math.remainder(yaw - self.last, 2 * math.pi)
        self.last = yaw
        progress = self._progress(d)
        self._last_progress = progress
        if cmd in ('left', 'right'):
            coast = .48 * self.speed
        else:
            coast = .011 * self.speed
        if cmd == 'stop' or d.time >= self.deadline:
            self.steps.clear()
            return None
        if progress >= max(target - coast, target * .65):
            self.finished = tuple(self.current[:2])
            self.current = None
            self.speed = self.default_speed
            self.ready = d.time + .25
            return 'stop'
        return cmd
