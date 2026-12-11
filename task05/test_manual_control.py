# -*- coding: utf-8 -*-
"""Offline tests for task05/manual_control.py (no robot or GUI required)."""

import unittest

import manual_control as mc


class ManualControlTests(unittest.TestCase):
    def test_starts_blocked_until_all_motion_keys_released(self):
        ctrl = mc.ManualController()
        chassis, gimbal, _ = ctrl.step({"w"}, video_ready=True)
        self.assertEqual(chassis, mc.ZERO_CHASSIS)
        self.assertEqual(gimbal, mc.ZERO_GIMBAL)
        self.assertTrue(ctrl.blocked)

        # Releasing keys arms the controller on the next tick.
        ctrl.step(set(), video_ready=True)
        self.assertFalse(ctrl.blocked)
        chassis, gimbal, _ = ctrl.step({"w", "d", "j", "up", "left"}, video_ready=True)
        self.assertAlmostEqual(chassis[0], 0.15)
        self.assertAlmostEqual(chassis[1], 0.15)
        self.assertAlmostEqual(chassis[2], -25.0)
        self.assertAlmostEqual(gimbal[0], 18.0)
        self.assertAlmostEqual(gimbal[1], -18.0)

    def test_ik_uo_alternate_gimbal_keys_and_speed_presets(self):
        ctrl = mc.ManualController()
        ctrl.step(set(), video_ready=True)
        ctrl.step({"1"}, video_ready=True)
        chassis, gimbal, _ = ctrl.step({"s", "l", "k", "o"}, video_ready=True)
        self.assertAlmostEqual(chassis[0], -0.08)
        self.assertAlmostEqual(chassis[2], 12.0)
        self.assertAlmostEqual(gimbal[0], -8.0)
        self.assertAlmostEqual(gimbal[1], 8.0)

        ctrl.step({"3"}, video_ready=True)
        chassis, gimbal, _ = ctrl.step({"w", "i"}, video_ready=True)
        self.assertAlmostEqual(chassis[0], 0.30)
        self.assertAlmostEqual(gimbal[0], 35.0)

    def test_gimbal_presets_align_and_can_be_interrupted(self):
        ctrl = mc.ManualController(track_pitch=-16.0)
        ctrl.step(set(), video_ready=True)
        # Press T -> drive pitch down toward -16 and yaw toward 0
        _, gimbal, status = ctrl.step({"t"}, video_ready=True, pose=(0.0, 10.0, 0.0, 10.0))
        self.assertLess(gimbal[0], 0.0)
        self.assertLess(gimbal[1], 0.0)
        self.assertIn("ALIGNING", status)

        # Manual key immediately interrupts preset alignment
        _, gimbal, status = ctrl.step({"up"}, video_ready=True, pose=(-8.0, 5.0, -8.0, 5.0))
        self.assertGreater(gimbal[0], 0.0)
        self.assertEqual(gimbal[1], 0.0)
        self.assertEqual(status, "MANUAL")
        self.assertIsNone(ctrl.gimbal_target)

        # Press C -> reaches target and stops
        ctrl.step({"c"}, video_ready=True, pose=(-10.0, -5.0, -10.0, -5.0))
        _, gimbal, status = ctrl.step(set(), video_ready=True, pose=(-0.2, 0.3, -0.2, 0.3))
        self.assertEqual(gimbal, mc.ZERO_GIMBAL)
        self.assertEqual(status, "GIMBAL ALIGNED")

    def test_space_focus_loss_and_stale_video_stop_and_reblock(self):
        ctrl = mc.ManualController()
        ctrl.step(set(), video_ready=True)
        chassis, gimbal, _ = ctrl.step({"w", "space"}, video_ready=True)
        self.assertEqual(chassis, mc.ZERO_CHASSIS)
        self.assertEqual(gimbal, mc.ZERO_GIMBAL)
        self.assertTrue(ctrl.blocked)

        ctrl.step(set(), video_ready=True)
        chassis, gimbal, _ = ctrl.step(None, video_ready=True)
        self.assertEqual(chassis, mc.ZERO_CHASSIS)
        self.assertEqual(gimbal, mc.ZERO_GIMBAL)
        self.assertTrue(ctrl.blocked)

        ctrl.step(set(), video_ready=True)
        chassis, gimbal, _ = ctrl.step({"w"}, video_ready=False)
        self.assertEqual(chassis, mc.ZERO_CHASSIS)
        self.assertEqual(gimbal, mc.ZERO_GIMBAL)
        self.assertTrue(ctrl.blocked)

    def test_parse_args_validation(self):
        args = mc.parse_args(["--robot-ip", "192.168.43.14", "--local-ip", "192.168.43.87",
                              "--preset", "1", "--track-pitch", "-16"])
        self.assertEqual(args.robot_ip, "192.168.43.14")
        self.assertEqual(args.preset, 1)
        self.assertEqual(args.track_pitch, -16.0)
        with self.assertRaises(SystemExit):
            mc.parse_args(["--speed", "2.0"])


if __name__ == "__main__":
    unittest.main()
