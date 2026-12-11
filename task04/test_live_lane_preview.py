"""离线替身检查预览生命周期；绝不连接小车。"""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

PATH = Path(__file__).parent / "live_lane_preview.py"
SPEC = importlib.util.spec_from_file_location("live_lane_preview", str(PATH))
app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(app)


class PreviewTests(unittest.TestCase):
    def test_telemetry_rejects_invalid_and_stale_samples(self):
        data = app.Telemetry()
        with patch.object(app.time, "monotonic", return_value=1.0):
            data.update_pose((1, 2, 3, 4))
            data.update_velocity((0, 0, 0, 0, 0, 0))
        self.assertEqual(data.snapshot(now=1.4)[0], (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(data.snapshot(now=2.0), (None, None))
        with patch.object(app.time, "monotonic", return_value=3.0):
            data.update_pose((1, float("nan"), 3, 4))
        self.assertEqual(data.snapshot(now=3.0)[0], None)

    def test_live_preview_never_calls_motion_and_cleans_up(self):
        from robomaster import robot
        args = app.parse_args(["--live", "--robot-ip", "192.0.2.1"])
        ep = MagicMock()
        ep.initialize.return_value = True
        ep.gimbal.sub_angle.return_value = True
        ep.chassis.sub_velocity.return_value = True
        ep.camera.start_video_stream.return_value = True
        with patch.object(robot, "Robot", return_value=ep):
            with patch.object(app, "preview", return_value=1):
                self.assertEqual(app.live(args, object()), 1)
        ep.chassis.drive_speed.assert_not_called()
        ep.gimbal.drive_speed.assert_not_called()
        ep.gimbal.moveto.assert_not_called()
        ep.gimbal.recenter.assert_not_called()
        ep.set_robot_mode.assert_not_called()
        ep.gimbal.unsub_angle.assert_called_once()
        ep.chassis.unsub_velocity.assert_called_once()
        ep.camera.stop_video_stream.assert_called_once()
        ep.close.assert_called_once()

    def test_initialization_failure_closes_without_module_access(self):
        from robomaster import robot
        args = app.parse_args(["--live", "--robot-ip", "192.0.2.1"])
        ep = MagicMock()
        ep.initialize.return_value = False
        with patch.object(robot, "Robot", return_value=ep):
            with self.assertRaisesRegex(RuntimeError, "连接失败"):
                app.live(args, object())
        ep.close.assert_called_once()
        ep.chassis.drive_speed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
