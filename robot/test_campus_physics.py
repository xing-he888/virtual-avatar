import math
import unittest

import mujoco as mj

import sim
from campus_voice import SPAWNS
from campus_physics import add_campus, blocked, reset_pose, to_map


class CampusPhysicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = sim.model(environment=add_campus)
        cls.bumper = cls.model.geom("bumper").id

    def setUp(self):
        self.data = mj.MjData(self.model)

    def drive(self, mode, steps):
        sim.drive(self.data, mode)
        mj.mj_step(self.model, self.data, nstep=steps)
        return to_map(*self.data.qpos[:2])

    def test_spawns_and_reset(self):
        for pose in SPAWNS.values():
            reset_pose(self.model, self.data, *pose)
            self.assertEqual(to_map(*self.data.qpos[:2]), pose[:2])
            self.assertFalse(self.data.qvel.any())
            x, z = self.drive("forward", 500)
            self.assertAlmostEqual(x, pose[0], places=3)
            self.assertLess(z, pose[1] - .25)
            self.assertNotIn(self.bumper, self.data.contact.geom)

    def test_flag_stop_and_reverse(self):
        reset_pose(self.model, self.data, 324, 353)
        _, z = self.drive("forward", 3000)
        self.assertAlmostEqual(z, 350 + 1.65 + .45, delta=.01)
        self.assertTrue(blocked(self.data, self.bumper, "forward"))
        self.assertFalse(blocked(self.data, self.bumper, "back"))
        self.assertGreater(self.drive("back", 700)[1], z + .3)

    def test_island_side_and_oblique_impact(self):
        for yaw in (-math.pi/2, -1.35):
            reset_pose(self.model, self.data, 312.5, 412, yaw)
            x, _ = self.drive("forward", 2400)
            self.assertTrue(313 < x < 313.4)
            self.assertTrue(any(self.model.geom("wall_9").id in c.geom
                                and self.bumper in c.geom and c.dist > -.01
                                for c in self.data.contact))

    def test_trunk_and_lamp(self):
        for name in ("trees_0", "lamps_0"):
            geom = self.model.geom(name)
            x, z = to_map(*geom.pos[:2])
            reset_pose(self.model, self.data, x, z + geom.size[0] + .4)
            self.assertTrue(any(geom.id in c.geom and self.bumper in c.geom
                                for c in self.data.contact))


if __name__ == "__main__":
    unittest.main()
