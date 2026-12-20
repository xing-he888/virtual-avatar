"""Execute a bounded plan against simulated pose, independent of display FPS."""
import math


class Motion:
    def __init__(self, steps):
        self.steps=list(steps)
        self.current=None
        self.ready=0
        self.finished=None

    def step(self,d):
        if d.time<self.ready:
            return 'stop'
        yaw=2*math.atan2(d.qpos[6],d.qpos[3])
        if not self.current:
            if not self.steps:
                return None
            self.current=self.steps.pop(0)
            self.origin=d.qpos[:2].copy()
            self.last=yaw
            self.angle=0
            self.deadline=d.time+11
        cmd,target=self.current
        self.angle+=math.remainder(yaw-self.last,2*math.pi)
        self.last=yaw
        if cmd in ('left','right'):
            progress=math.degrees(self.angle)*(1 if cmd=='left' else -1)
            coast=.48
        else:
            progress=math.dist(self.origin,d.qpos[:2])
            coast=.011
        if cmd=='stop' or d.time>=self.deadline:
            self.steps.clear()
            return None
        if progress>=max(target-coast,target*.65):
            self.finished=self.current
            self.current=None
            self.ready=d.time+.25
            return 'stop'
        return cmd
