"""Thread isolation regressions with fake camera data; no SDK connection."""
import queue
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from track_drive import VisionWorker, AsyncRecorder
from lane_follow_vision import LaneDetector
from test_lane_follow_vision import track


class AsyncTrackingTests(unittest.TestCase):
    def test_vision_runs_in_search_and_publishes_only_latest_snapshot(self):
        frames = queue.Queue()
        for number in (1, 2, 3):
            frames.put(np.full((8, 8, 3), number, np.uint8))
        camera = Mock()
        camera.read_cv2_image.side_effect = lambda **kwargs: frames.get(timeout=.01)
        telemetry = Mock()
        telemetry.pose_sample.return_value = (1, (-16, 0, -16, 0))
        stop = threading.Event()
        worker = VisionWorker(camera, telemetry, stop)
        done = threading.Event()
        def analyze(frame, **kwargs):
            if frame[0, 0, 0] == 3:
                done.set()
            return SimpleNamespace(valid=True, junction=False, error=.1)
        worker.detector = Mock()
        worker.detector.analyze.side_effect = analyze
        worker.context(tracking=False)
        worker.start()
        try:
            self.assertTrue(done.wait(2))
        finally:
            stop.set()
            worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.assertIsNone(worker.error)
        sequence, packet = worker.snapshot()
        self.assertEqual(sequence, 3)
        self.assertEqual(packet[2][0, 0, 0], 3)
        self.assertEqual(worker.detector.analyze.call_count, 3)

    def test_full_record_queue_drops_recording_without_blocking_control(self):
        recorder = AsyncRecorder(Path('.'), ('time',))
        frame = np.zeros((8, 8, 3), np.uint8)
        for index in range(100):
            recorder.submit(frame, (index,), index)
        self.assertEqual(recorder.queue.qsize(), 8)
        self.assertEqual(recorder.dropped, 92)

    def test_two_row_continuation_expires_without_refreshing_full_track(self):
        detector = LaneDetector()
        with patch('lane_follow_vision.time.monotonic', return_value=10):
            for _ in range(3):
                full = detector.analyze(track(), 'straight_left')
        self.assertTrue(full.valid)
        missing = track()
        near_start = int(missing.shape[0]*LaneDetector.ROWS[-1])-10
        missing[near_start:, 170:190] = (180, 180, 180)
        missing[near_start:, 450:470] = (180, 180, 180)
        with patch('lane_follow_vision.time.monotonic', return_value=10.1):
            partial = detector.analyze(missing, 'straight_left')
        self.assertTrue(partial.reason.startswith('two-row continuation:'), partial.reason)
        self.assertFalse(partial.valid)
        self.assertIsNotNone(partial.error)
        self.assertEqual(detector._trajectory_time, 10)
        out = missing.copy()
        points = [(index, int(360*row), 180, 460, 320, 280)
                  for index, row in enumerate(LaneDetector.ROWS[:2])]
        with patch('lane_follow_vision.time.monotonic', return_value=10.8):
            self.assertIsNone(detector._continue_partial_trajectory(out, 640, 360, 'normal', points))


if __name__ == '__main__':
    unittest.main()
