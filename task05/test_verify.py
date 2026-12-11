"""离线测试：所有机器人、视频和计时接口均用替身，不连接实车。"""

import unittest
from unittest.mock import MagicMock, patch

import verify


class VerificationTests(unittest.TestCase):
    def test_default_checks_environment_without_connecting(self):
        with patch.object(verify, "check_environment") as check:
            with patch.object(verify, "robot_session") as session:
                self.assertEqual(verify.main([]), 0)
        check.assert_called_once_with()
        session.assert_not_called()

    def test_interrupted_speed_command_still_stops(self):
        send, stop = MagicMock(return_value=True), MagicMock(return_value=True)
        with patch.object(verify.time, "sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                verify.timed_command(send, stop, "test")
        stop.assert_called_once_with()

    def test_rejected_speed_command_still_stops(self):
        send, stop = MagicMock(return_value=False), MagicMock(return_value=True)
        with self.assertRaises(RuntimeError):
            verify.timed_command(send, stop, "test")
        stop.assert_called_once_with()

    def test_completed_but_failed_action_is_not_success(self):
        action = MagicMock(has_succeeded=False, state="action_failed")
        action.wait_for_completed.return_value = True
        with self.assertRaises(RuntimeError):
            verify.wait_action(action, "test")

    def test_action_timeout_fails(self):
        action = MagicMock()
        action.wait_for_completed.return_value = False
        with self.assertRaises(RuntimeError):
            verify.wait_action(action, "test")

    def test_stop_failure_still_attempts_wheels_and_close(self):
        ep = MagicMock()
        ep.chassis.drive_speed.return_value = False
        args = verify.parse_args(["--test", "chassis-speed", "--robot-ip", "192.168.1.2"])
        with patch("robomaster.robot.Robot", return_value=ep):
            with self.assertRaises(RuntimeError):
                with verify.robot_session(args):
                    pass
        ep.chassis.drive_wheels.assert_called_once_with(w1=0, w2=0, w3=0, w4=0)
        ep.close.assert_called_once_with()

    def test_failed_initialize_still_closes(self):
        ep = MagicMock()
        ep.initialize.return_value = False
        args = verify.parse_args(["--test", "connect", "--robot-ip", "192.168.1.2"])
        with patch("robomaster.robot.Robot", return_value=ep):
            with self.assertRaises(RuntimeError):
                with verify.robot_session(args):
                    self.fail("Failed initialization must not yield a robot")
        ep.close.assert_called_once_with()

    def test_cleanup_error_does_not_hide_connection_error(self):
        ep = MagicMock()
        ep.initialize.side_effect = OSError("connection timeout")
        ep.close.side_effect = AttributeError("SDK cleanup failed")
        args = verify.parse_args(["--test", "connect", "--robot-ip", "192.168.1.2"])
        with patch("robomaster.robot.Robot", return_value=ep):
            with self.assertRaisesRegex(RuntimeError, "connection timeout"):
                with verify.robot_session(args):
                    self.fail("Failed initialization must not yield a robot")
        ep.close.assert_called_once_with()

    def test_cli_connection_uses_sdk_constant_identity(self):
        from robomaster import conn
        ep = MagicMock()
        args = verify.parse_args(["--conn", "".join(["a", "p"]), "--test", "connect"])
        with patch("robomaster.robot.Robot", return_value=ep):
            with verify.robot_session(args):
                pass
        self.assertIs(ep.initialize.call_args.kwargs["conn_type"], conn.CONNECTION_WIFI_AP)
        ep.chassis.drive_speed.assert_not_called()
        ep.gimbal.drive_speed.assert_not_called()

    def test_no_video_frames_fails_and_cleans_up(self):
        ep = MagicMock()
        ep.camera.read_cv2_image.side_effect = verify.queue.Empty
        with patch.object(verify.time, "monotonic", side_effect=[0, 0, 0, 6]):
            with patch("cv2.destroyAllWindows") as destroy:
                with self.assertRaises(RuntimeError):
                    verify.camera_preview(ep, 20)
        ep.camera.stop_video_stream.assert_called_once_with()
        destroy.assert_called_once_with()


class CameraDriveTests(unittest.TestCase):
    def make_keyboard(self, focused=True, held_keys=()):
        keyboard = verify.CameraKeys.__new__(verify.CameraKeys)
        keyboard.window_name = "test window"
        keyboard.user32 = MagicMock()
        keyboard.user32.FindWindowW.return_value = 123
        keyboard.user32.GetForegroundWindow.return_value = 123 if focused else 456
        held_codes = {verify.CameraKeys.KEY_CODES[key] for key in held_keys}
        keyboard.user32.GetAsyncKeyState.side_effect = (
            lambda code: 0x8000 if code in held_codes else 0
        )
        return keyboard

    def run_camera(self, ep, key_states, events=None, visible=1, read=None):
        """替换 GUI、按键和时间，只调用假底盘，绝不访问实车。"""
        import numpy as np

        clock = [0.0]
        frame = np.zeros((360, 640, 3), dtype=np.uint8)

        def receive(**kwargs):
            clock[0] += 0.2
            if read is not None:
                return read(frame)
            return frame

        cv2 = MagicMock()
        cv2.error = RuntimeError
        cv2.waitKey.side_effect = events or [-1, -1, ord("q")]
        cv2.getWindowProperty.return_value = visible
        ep.camera.read_cv2_image.side_effect = receive
        self.fake_cv2 = cv2
        with patch.dict("sys.modules", {"cv2": cv2}):
            with patch.object(verify, "CameraKeys") as key_type:
                key_type.return_value.read.side_effect = key_states
                with patch.object(verify.time, "monotonic", side_effect=lambda: clock[0]):
                    verify.drive_camera(ep, 20)

    def test_camera_drive_defaults_to_two_minutes(self):
        self.assertEqual(verify.parse_args(["--test", "drive-camera"]).seconds, 120)
        self.assertEqual(verify.parse_args(["--test", "camera"]).seconds, 20)

    def test_motion_directions_and_opposite_keys(self):
        self.assertEqual(verify.camera_drive_velocity({"w", "a", "j"}, True),
                         (0.1, -0.1, -15.0))
        self.assertEqual(verify.camera_drive_velocity({"s", "d", "l"}, True),
                         (-0.1, 0.1, 15.0))
        self.assertEqual(verify.camera_drive_velocity({"w", "s"}, True),
                         (0.0, 0.0, 0.0))

    def test_space_or_stale_video_overrides_motion(self):
        for keys, ready in (({"w", "space"}, True), ({"w"}, False), (set(), True)):
            with self.subTest(keys=keys, ready=ready):
                self.assertEqual(verify.camera_drive_velocity(keys, ready),
                                 (0.0, 0.0, 0.0))

    def test_unfocused_window_ignores_held_movement_key(self):
        keyboard = self.make_keyboard(focused=False, held_keys={"w"})
        self.assertEqual(keyboard.read(), set())
        keyboard.user32.GetAsyncKeyState.assert_not_called()

    def test_key_reader_uses_current_state_high_bit(self):
        keyboard = self.make_keyboard(held_keys={"w"})
        self.assertEqual(keyboard.read(), {"w"})
        keyboard.user32.GetAsyncKeyState.side_effect = None
        keyboard.user32.GetAsyncKeyState.return_value = 1
        self.assertEqual(keyboard.read(), set())

    def test_release_stops_while_video_continues(self):
        ep = MagicMock()
        self.run_camera(ep, [{"w"}, set(), set()])
        commands = [call.kwargs for call in ep.chassis.drive_speed.call_args_list]
        self.assertEqual(commands[1], {"x": 0.1, "y": 0.0, "z": 0.0, "timeout": 0.3})
        self.assertEqual(commands[2]["x"], 0.0)
        self.assertEqual(commands[-1], {"x": 0, "y": 0, "z": 0})
        self.assertEqual(ep.camera.read_cv2_image.call_count, 3)
        ep.camera.start_video_stream.assert_called_once_with(display=False, resolution="360p")
        ep.camera.stop_video_stream.assert_called_once_with()
        self.fake_cv2.destroyAllWindows.assert_called_once_with()

    def test_stalled_video_stops_before_exit(self):
        ep = MagicMock()
        received = [0]

        def receive(frame):
            received[0] += 1
            if received[0] == 1:
                return frame
            raise verify.queue.Empty

        self.run_camera(ep, [{"w"}] * 4, events=[-1, -1, -1, ord("q")], read=receive)
        commands = [call.kwargs for call in ep.chassis.drive_speed.call_args_list]
        self.assertEqual(commands[1]["x"], 0.1)
        self.assertEqual(commands[-2]["x"], 0.0)

    def test_no_frames_never_drives_and_cleans_up(self):
        ep = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "5"):
            self.run_camera(ep, [set()] * 30, events=[-1] * 30,
                            read=lambda frame: None)
        for call in ep.chassis.drive_speed.call_args_list:
            self.assertEqual((call.kwargs["x"], call.kwargs["y"], call.kwargs["z"]),
                             (0, 0, 0))
        ep.camera.stop_video_stream.assert_called_once_with()
        self.fake_cv2.destroyAllWindows.assert_called_once_with()

    def test_closing_window_prevents_movement(self):
        ep = MagicMock()
        self.run_camera(ep, [{"w"}], events=[-1], visible=0)
        self.assertEqual(ep.chassis.drive_speed.call_count, 2)
        ep.chassis.drive_speed.assert_called_with(x=0, y=0, z=0)
        ep.camera.stop_video_stream.assert_called_once_with()

    def test_failed_motion_command_still_cleans_up(self):
        ep = MagicMock()
        ep.chassis.drive_speed.side_effect = [True, False, True]
        with self.assertRaises(RuntimeError):
            self.run_camera(ep, [{"w"}], events=[-1])
        ep.chassis.drive_speed.assert_called_with(x=0, y=0, z=0)
        ep.camera.stop_video_stream.assert_called_once_with()
        self.fake_cv2.destroyAllWindows.assert_called_once_with()

    def test_interrupt_still_cleans_up(self):
        ep = MagicMock()

        def interrupt(frame):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.run_camera(ep, [], read=interrupt)
        ep.chassis.drive_speed.assert_called_with(x=0, y=0, z=0)
        ep.camera.stop_video_stream.assert_called_once_with()
        self.fake_cv2.destroyAllWindows.assert_called_once_with()

    def test_drive_mode_session_sets_free_and_stops_on_exit(self):
        from robomaster import robot
        ep = MagicMock()
        args = verify.parse_args(["--test", "drive-camera", "--robot-ip", "192.168.1.2"])
        with patch("robomaster.robot.Robot", return_value=ep):
            with verify.robot_session(args):
                pass
        ep.set_robot_mode.assert_called_once_with(mode=robot.FREE)
        ep.chassis.drive_speed.assert_called_once_with(x=0, y=0, z=0)
        ep.chassis.drive_wheels.assert_called_once_with(w1=0, w2=0, w3=0, w4=0)
        ep.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
