import json
import math
import unittest
from pathlib import Path

import mujoco
import sim
from motion import Motion
from natural import plan


class PlanTests(unittest.TestCase):
    def test_phrases(self):
        for text,expected in json.loads(Path(__file__).with_name('command_cases.json').read_text()):
            with self.subTest(text=text):
                self.assertEqual([cmd for cmd,value in plan(text)],expected)

    def test_limits(self):
        for bad in ('前进再发呆','前进再前进再前进再前进再前进','不要左转','别前进，右转','左转零度','前进-1米','再来一次'):
            with self.subTest(text=bad):
                self.assertEqual(plan(bad),[])
        self.assertEqual(plan('前进三米'),[('forward',3.0)])
        self.assertEqual(plan('前进十米'),[('forward',10.0)])
        self.assertEqual(plan('小星，再来一次。',('left',45)),[('left',45)])

    def test_pose(self):
        m=sim.model()
        d=mujoco.MjData(m)
        steps=plan('小星，前进半米，左转九十度。')
        self.assertEqual(steps,[('forward',.5),('left',90)])
        motion=Motion(steps)
        for i in range(3500):
            action=motion.step(d)
            if action is None:
                break
            sim.drive(d,action)
            mujoco.mj_step(m,d)
        self.assertLess(d.time,6)
        self.assertAlmostEqual(d.qpos[1],-.5,delta=.015)
        yaw=math.degrees(2*math.atan2(d.qpos[6],d.qpos[3]))
        self.assertAlmostEqual(yaw,90,delta=1)
        print('Pose:',d.qpos[:2],yaw)

    def _run(self, motion, speed_fn=None, limit=40000):
        m=sim.model()
        d=mujoco.MjData(m)
        events=[]
        for _ in range(limit):
            action=motion.step(d)
            events+=motion.pop_events()
            if action is None:
                break
            sim.drive(d,action)
            if action!='stop':
                d.ctrl[:2]*=motion.speed
            mujoco.mj_step(m,d)
        return d,events

    def test_speed_and_control_events(self):
        slow,_=self._run(Motion([('forward',3.0)]))
        fast,events=self._run(Motion([('pan',30.0),('forward',3.0,2.0),('spawn','lib')]))
        self.assertAlmostEqual(-fast.qpos[1],3.0,delta=.06)
        self.assertLess(fast.time,slow.time*.7)
        self.assertEqual(events,[('pan',30.0),('spawn','lib')])

    def test_default_speed_persists(self):
        motion=Motion([('speed',2.0),('forward',1.0)])
        d,events=self._run(motion)
        self.assertEqual(events,[('speed',2.0)])
        self.assertEqual(motion.default_speed,2.0)
        self.assertAlmostEqual(-d.qpos[1],1.0,delta=.05)

    def test_adjust_speed_keeps_destination(self):
        m=sim.model()
        d=mujoco.MjData(m)
        motion=Motion([('forward',4.0)])
        adjusted=False
        for _ in range(40000):
            action=motion.step(d)
            if action is None:
                break
            if not adjusted and motion.snapshot(d)['travelled']>=1.0:
                motion.adjust_speed(2.5,d.time)
                adjusted=True
            sim.drive(d,action)
            if action!='stop':
                d.ctrl[:2]*=motion.speed
            mujoco.mj_step(m,d)
        self.assertTrue(adjusted)
        self.assertAlmostEqual(-d.qpos[1],4.0,delta=.08)
        self.assertEqual(motion.speed,1.0)


if __name__=='__main__':
    unittest.main()
