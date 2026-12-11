"""SDK 统一示例的离线测试：不连接机器人，不创建 GUI。"""

import importlib.util
from pathlib import Path
import threading
import unittest
from unittest.mock import MagicMock, patch


EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1] / "RoboMaster-SDK" / "examples" /
    "04_camera" / "06_video_chassis_gimbal.py"
)
SPEC = importlib.util.spec_from_file_location("unified_ep_example", EXAMPLE_PATH)
app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(app)


class UnifiedControlTests(unittest.TestCase):
    def armed_controls(self):
        controls = app.KeyControls()
        controls.velocities(set(), True)
        return controls

    def test_startup_requires_releasing_motion_keys(self):
        controls = app.KeyControls()
        self.assertEqual(controls.velocities({"w", "up"}, True),
                         (app.ZERO_CHASSIS, app.ZERO_GIMBAL))
        controls.velocities(set(), True)
        self.assertEqual(controls.velocities({"w", "up"}, True),
                         ((0.1, 0.0, 0.0), (10.0, 0.0)))

    def test_chassis_and_gimbal_move_together(self):
        controls = self.armed_controls()
        self.assertEqual(controls.velocities({"w", "a", "j", "up", "right"}, True),
                         ((0.1, -0.1, -15.0), (10.0, 10.0)))
        self.assertEqual(controls.velocities({"s", "d", "l", "down", "left"}, True),
                         ((-0.1, 0.1, 15.0), (-10.0, -10.0)))

    def test_release_and_opposing_keys_stop(self):
        controls = self.armed_controls()
        controls.velocities({"w", "up"}, True)
        self.assertEqual(controls.velocities(set(), True),
                         (app.ZERO_CHASSIS, app.ZERO_GIMBAL))
        self.assertEqual(controls.velocities(app.KeyControls.MOTION_KEYS, True),
                         (app.ZERO_CHASSIS, app.ZERO_GIMBAL))

    def test_space_stop_requires_release_before_resuming(self):
        controls = self.armed_controls()
        controls.velocities({"w", "up"}, True)
        for keys in ({"w", "up", "space"}, {"w", "up"}):
            self.assertEqual(controls.velocities(keys, True),
                             (app.ZERO_CHASSIS, app.ZERO_GIMBAL))
        controls.velocities(set(), True)
        self.assertEqual(controls.velocities({"w"}, True)[0][0], 0.1)

    def test_focus_loss_and_stale_video_stop_both_modules(self):
        for keys, ready in ((None, True), ({"w", "up"}, False)):
            controls = self.armed_controls()
            controls.velocities({"w", "up"}, True)
            self.assertEqual(controls.velocities(keys, ready),
                             (app.ZERO_CHASSIS, app.ZERO_GIMBAL))
            self.assertEqual(controls.velocities({"w", "up"}, True),
                             (app.ZERO_CHASSIS, app.ZERO_GIMBAL))

    def test_targets_expire_if_video_thread_stalls(self):
        targets = app.MotionTargets()
        self.assertEqual(targets.read(0), app.ZERO_CHASSIS)
        with patch.object(app.time, "monotonic", return_value=10):
            targets.update((0.1, 0, 0), (10, 0))
            self.assertEqual(targets.read(0), (0.1, 0, 0))
            self.assertEqual(targets.read(1), (10, 0))
        with patch.object(app.time, "monotonic", return_value=10.31):
            self.assertEqual(targets.read(0), app.ZERO_CHASSIS)
            self.assertEqual(targets.read(1), app.ZERO_GIMBAL)

    def test_sender_sends_zero_after_input_expiry(self):
        targets = app.MotionTargets()
        send = MagicMock(return_value=True)
        sender = app.SpeedSender("test", targets, 0, send, threading.Event())
        with patch.object(app.time, "monotonic", return_value=10):
            targets.update((0.1, 0, 0), (0, 0))
            sender.send_once()
        with patch.object(app.time, "monotonic", return_value=10.31):
            sender.send_once()
        self.assertEqual(send.call_args_list[0].args, (0.1, 0, 0))
        self.assertEqual(send.call_args_list[1].args, app.ZERO_CHASSIS)

    def test_async_gimbal_none_is_a_successful_send(self):
        send = MagicMock(return_value=None)
        sender = app.SpeedSender("gimbal", app.MotionTargets(), 1, send,
                                 threading.Event(), allow_none=True)
        sender.send_once()
        send.assert_called_once_with(*app.ZERO_GIMBAL)
        with self.assertRaises(RuntimeError):
            app.check_result(None, "chassis")
        with self.assertRaises(RuntimeError):
            app.check_result(False, "gimbal", allow_none=True)

    def test_worker_failure_requests_global_stop_and_final_zero(self):
        targets = MagicMock()
        targets.read.return_value = (0.1, 0, 0)
        send = MagicMock(side_effect=[False, True])
        stop = threading.Event()
        sender = app.SpeedSender("chassis", targets, 0, send, stop)
        sender.run()
        self.assertTrue(stop.is_set())
        self.assertIsInstance(sender.error, RuntimeError)
        send.assert_called_with(*app.ZERO_CHASSIS)

    def test_gimbal_worker_always_stops_on_shutdown(self):
        send = MagicMock(return_value=None)
        stop = threading.Event()
        stop.set()
        sender = app.SpeedSender("gimbal", app.MotionTargets(), 1, send,
                                 stop, allow_none=True)
        sender.run()
        self.assertIsNone(sender.error)
        send.assert_called_once_with(*app.ZERO_GIMBAL)

    def test_background_workers_share_targets_without_robot_creation(self):
        targets = app.MotionTargets()
        stop = threading.Event()
        send_chassis = MagicMock(return_value=True)
        send_gimbal = MagicMock(return_value=None)
        senders = [
            app.SpeedSender("chassis", targets, 0, send_chassis, stop),
            app.SpeedSender("gimbal", targets, 1, send_gimbal, stop,
                            allow_none=True),
        ]
        for sender in senders:
            sender.start()
        stop.set()
        for sender in senders:
            sender.join(timeout=1)
            self.assertFalse(sender.is_alive())
            self.assertIsNone(sender.error)
        send_chassis.assert_called_with(*app.ZERO_CHASSIS)
        send_gimbal.assert_called_with(*app.ZERO_GIMBAL)

    def test_keyboard_only_reads_held_keys_in_video_window(self):
        keyboard = app.WindowKeyboard.__new__(app.WindowKeyboard)
        keyboard.title = "test"
        keyboard.user32 = MagicMock()
        keyboard.user32.FindWindowW.return_value = 100
        keyboard.user32.GetForegroundWindow.return_value = 200
        self.assertIsNone(keyboard.read())
        keyboard.user32.GetAsyncKeyState.assert_not_called()
        keyboard.user32.GetForegroundWindow.return_value = 100
        keyboard.user32.GetAsyncKeyState.side_effect = (
            lambda code: 0x8000 if code == 0x26 else 0)
        self.assertEqual(keyboard.read(), {"up"})
        keyboard.user32.GetAsyncKeyState.side_effect = None
        keyboard.user32.GetAsyncKeyState.return_value = 1
        self.assertEqual(keyboard.read(), set())


class UnifiedLifecycleTests(unittest.TestCase):
    def run_fake_robot(self, ep, **loop_options):
        from robomaster import robot

        args = app.parse_args(["--robot-ip", "192.168.43.14"])
        cv2 = MagicMock()
        fake_sender = MagicMock()
        fake_sender.ident = None
        fake_sender.error = None
        self.cv2 = cv2
        with patch.dict("sys.modules", {"cv2": cv2}):
            with patch.object(robot, "Robot", return_value=ep) as factory:
                self.factory = factory
                with patch.object(app, "SpeedSender", return_value=fake_sender):
                    with patch.object(app, "video_loop", **loop_options):
                        app.run(args)

    def test_three_modules_use_one_robot_and_one_close(self):
        ep = MagicMock()
        ep.gimbal.drive_speed.return_value = None
        self.run_fake_robot(ep, return_value=20)
        self.factory.assert_called_once_with()
        ep.initialize.assert_called_once()
        ep.close.assert_called_once_with()
        ep.camera.start_video_stream.assert_called_once_with(
            display=False, resolution="360p")
        ep.camera.stop_video_stream.assert_called_once_with()
        ep.chassis.drive_speed.assert_called_with(x=0, y=0, z=0)
        ep.gimbal.drive_speed.assert_called_with(pitch_speed=0, yaw_speed=0)

    def test_interrupted_video_stops_both_and_closes(self):
        ep = MagicMock()
        ep.gimbal.drive_speed.return_value = None
        with self.assertRaises(KeyboardInterrupt):
            self.run_fake_robot(ep, side_effect=KeyboardInterrupt)
        ep.chassis.drive_speed.assert_called_with(x=0, y=0, z=0)
        ep.gimbal.drive_speed.assert_called_with(pitch_speed=0, yaw_speed=0)
        ep.camera.stop_video_stream.assert_called_once_with()
        ep.close.assert_called_once_with()
        self.cv2.destroyAllWindows.assert_called_once_with()

    def test_chassis_cleanup_failure_does_not_skip_gimbal_or_camera(self):
        ep = MagicMock()
        ep.chassis.drive_speed.return_value = False
        ep.gimbal.drive_speed.return_value = None
        with self.assertRaises(RuntimeError):
            self.run_fake_robot(ep, return_value=1)
        ep.gimbal.drive_speed.assert_called_with(pitch_speed=0, yaw_speed=0)
        ep.camera.stop_video_stream.assert_called_once_with()
        ep.close.assert_called_once_with()

    def test_failed_initialize_still_closes(self):
        ep = MagicMock()
        ep.initialize.return_value = False
        with self.assertRaises(RuntimeError):
            self.run_fake_robot(ep, return_value=0)
        ep.camera.start_video_stream.assert_not_called()
        ep.close.assert_called_once_with()

    def test_default_keeps_running_until_exit(self):
        self.assertEqual(app.parse_args([]).seconds, 0)


class UnifiedVideoTests(unittest.TestCase):
    def run_fake_video(self, key_states, events, receive=None, senders=None):
        import numpy as np

        clock = [0.0]
        frame = np.zeros((360, 640, 3), dtype=np.uint8)

        def read(**kwargs):
            clock[0] += 0.1
            return frame if receive is None else receive(frame)

        camera = MagicMock()
        camera.read_cv2_image.side_effect = read
        targets = MagicMock()
        self.targets = targets
        self.camera = camera
        cv2 = MagicMock()
        cv2.error = RuntimeError
        cv2.waitKey.side_effect = events
        cv2.getWindowProperty.return_value = 1
        with patch.dict("sys.modules", {"cv2": cv2}):
            with patch.object(app, "WindowKeyboard") as keyboard:
                keyboard.return_value.read.side_effect = key_states
                with patch.object(app.time, "monotonic",
                                  side_effect=lambda: clock[0]):
                    return app.video_loop(camera, targets, senders or [], 0)

    def test_video_publishes_joint_control_then_stops_on_release(self):
        frames = self.run_fake_video(
            [set(), {"w", "up"}, set(), set()],
            [-1, -1, -1, ord("q")])
        self.assertEqual(frames, 4)
        calls = self.targets.update.call_args_list
        self.assertEqual(calls[1].args,
                         ((0.1, 0.0, 0.0), (10.0, 0.0)))
        self.assertEqual(calls[2].args,
                         (app.ZERO_CHASSIS, app.ZERO_GIMBAL))

    def test_video_stall_publishes_zero_even_if_keys_stay_down(self):
        received = [0]

        def read(frame):
            received[0] += 1
            return frame if received[0] == 1 else None

        self.run_fake_video(
            [set()] + [{"w", "up"}] * 6,
            [-1] * 6 + [ord("q")], receive=read)
        calls = self.targets.update.call_args_list
        self.assertEqual(calls[1].args[0][0], 0.1)
        self.assertEqual(calls[-1].args,
                         (app.ZERO_CHASSIS, app.ZERO_GIMBAL))

    def test_no_video_never_publishes_motion(self):
        with self.assertRaisesRegex(RuntimeError, "5"):
            self.run_fake_video([{"w", "up"}] * 60, [-1] * 60,
                                receive=lambda frame: None)
        for call in self.targets.update.call_args_list:
            self.assertEqual(call.args,
                             (app.ZERO_CHASSIS, app.ZERO_GIMBAL))

    def test_control_worker_error_aborts_video(self):
        sender = MagicMock(error=RuntimeError("send failed"))
        with self.assertRaisesRegex(RuntimeError, "send failed"):
            self.run_fake_video([], [], senders=[sender])
        self.camera.read_cv2_image.assert_not_called()


if __name__ == "__main__":
    unittest.main()
