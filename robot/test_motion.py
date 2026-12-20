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
        for bad in ('前进三米','前进再发呆','前进再前进再前进再前进再前进','不要左转','别前进，右转','左转零度','前进-1米','再来一次'):
            with self.subTest(text=bad):
                self.assertEqual(plan(bad),[])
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


if __name__=='__main__':
    unittest.main()
