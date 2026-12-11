"""EP object recognition, smooth gimbal tracking and one infrared pulse."""

import argparse
import importlib.util
from pathlib import Path
from queue import Empty
import subprocess
import sys
from time import monotonic, sleep
from threading import Event, Lock, Thread

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fruit_live import DEFAULT_MODEL, SDK_PATH

WINDOW = "EP Object Recognition - Gimbal - IR"
TRACK_CLASSES = {
    "tent", "castle", "bridge", "armored vehicle", "tank",
    "pear", "apple", "banana",
}



class SmoothGimbal:
    """Send speed commands at 20 Hz with bounded acceleration."""

    def __init__(self, gimbal):
        self.gimbal = gimbal
        self.lock = Lock()
        self.done = Event()
        self.target = (0.0, 0.0)
        self.speed = (0.0, 0.0)
        self.expires = 0.0
        self.error = None
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def update(self, pitch=0.0, yaw=0.0, observed_at=None):
        with self.lock:
            if self.error:
                raise RuntimeError("Gimbal speed control failed") from self.error
            self.target = (pitch, yaw)
            self.expires = (observed_at if observed_at is not None else monotonic()) + 0.6
            if pitch == 0 and yaw == 0:
                self.speed = (0.0, 0.0)
                self.gimbal.drive_speed(pitch_speed=0, yaw_speed=0)

    def run(self):
        previous_time = monotonic()
        try:
            while not self.done.is_set():
                now = monotonic()
                dt = min(now - previous_time, 0.1)
                previous_time = now
                with self.lock:
                    if now >= self.expires:
                        self.target = self.speed = (0.0, 0.0)
                    else:
                        step = 60 * dt
                        self.speed = tuple(
                            current + max(-step, min(step, desired-current))
                            for current, desired in zip(self.speed, self.target)
                        )
                    self.gimbal.drive_speed(
                        pitch_speed=self.speed[0], yaw_speed=self.speed[1]
                    )
                self.done.wait(0.05)
        except Exception as exc:
            with self.lock:
                self.error = exc
            self.done.set()
        finally:
            self.gimbal.drive_speed(pitch_speed=0, yaw_speed=0)

    def close(self):
        self.done.set()
        self.thread.join()
        self.gimbal.drive_speed(pitch_speed=0, yaw_speed=0)



def recenter_gimbal(gimbal):
    print("Returning gimbal to center...", flush=True)
    action = gimbal.recenter(pitch_speed=20, yaw_speed=20)
    if not action.wait_for_completed(timeout=15):
        raise RuntimeError("Gimbal did not confirm recentering.")
    print("Gimbal centered.", flush=True)



def box_center(box):
    """Return the intersection of the rectangle's diagonals in pixel coordinates."""
    x1, y1, x2, y2 = box[:4]
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def overlap(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right-left) * max(0, bottom-top)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return intersection / max(area_a + area_b - intersection, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--robot-ip", default="192.168.43.14")
    parser.add_argument("--check", action="store_true",
                        help="Check dependencies and model inference without connecting to EP")
    parser.add_argument("--aim-tolerance", type=int, default=4,
                        help="Maximum aiming error on each axis in pixels (default: 4)")
    args = parser.parse_args()
    if args.aim_tolerance < 1:
        parser.error("--aim-tolerance must be at least 1 pixel")
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")

    print(f"Python: {sys.executable}", flush=True)
    print("[1/5] Loading OpenCV and YOLO...", flush=True)
    import cv2
    from ultralytics import YOLO

    sys.path.append(str(SDK_PATH))
    print("[2/5] Loading RoboMaster SDK...", flush=True)
    from robomaster import blaster, config, robot

    print(f"[3/5] Loading model: {args.model}", flush=True)
    model = YOLO(str(args.model))
    trackable_classes = set(name.lower() for name in model.names.values()) & TRACK_CLASSES
    if not trackable_classes:
        parser.error(f"No supported tracking classes in model: {model.names}")
    print(f"Tracking classes: {', '.join(sorted(trackable_classes))}", flush=True)
    # Warm up before opening the robot connection.
    import numpy as np
    model.predict(np.zeros((720, 1280, 3), dtype=np.uint8),
                  device=args.device, verbose=False)
    print("Model inference OK.", flush=True)
    if args.check:
        print("Offline checks passed. No robot connection or motion requested.", flush=True)
        return 0
    config.ROBOT_IP_STR = args.robot_ip
    ep = robot.Robot()
    streaming = False
    connected = False
    controller = None
    try:
        print(f"[4/5] Connecting to EP at {args.robot_ip}...", flush=True)
        if not ep.initialize(conn_type="sta"):
            raise RuntimeError("EP connection failed. Check Wi-Fi and close other EP programs.")
        connected = True
        if not ep.set_robot_mode(mode=robot.FREE):
            raise RuntimeError("Cannot select independent gimbal mode.")
        if not ep.gimbal.get_version() or not ep.blaster.get_version():
            raise RuntimeError("Gimbal or blaster did not respond.")
        recenter_gimbal(ep.gimbal)
        print("[5/5] Opening camera stream...", flush=True)
        streaming = ep.camera.start_video_stream(display=False, resolution="720p")
        if not streaming:
            raise RuntimeError("Cannot start video stream.")

        controller = SmoothGimbal(ep.gimbal)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        print("Press T in the video window to enable tracking and one IR pulse.")
        print("Space pauses tracking. Q or Esc exits. Restart to repeat IR.")
        enabled = False
        triggered = False
        previous = None
        stable_since = None
        stable_frames = 0

        while True:
            try:
                frame = ep.camera.read_cv2_image(strategy="newest", timeout=3)
            except Empty:
                raise RuntimeError("Video timed out.")
            if frame is None:
                raise RuntimeError("Empty video frame.")
            observed_at = monotonic()
            result = model.predict(frame, device=args.device, conf=0.5, verbose=False)[0]
            annotated = result.plot(boxes=True, labels=True, conf=True, line_width=3)
            height, width = frame.shape[:2]
            center = (width // 2, height // 2)
            cv2.drawMarker(annotated, center, (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
            status = "Paused - T enables tracking"
            target = None
            if result.boxes is not None:
                candidates = [
                    row for row in result.boxes.data.cpu().tolist()
                    if result.names[int(row[5])].lower() in trackable_classes
                ]
                if candidates:
                    target = max(candidates, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))

            if monotonic() - observed_at > 0.6:
                target = None

            if target is not None:
                target_x, target_y = box_center(target)
                target_pixel = (round(target_x), round(target_y))
                x1, y1, x2, y2 = (round(value) for value in target[:4])
                cv2.line(annotated, (x1, y1), (x2, y2), (0, 255, 0), 1)
                cv2.line(annotated, (x1, y2), (x2, y1), (0, 255, 0), 1)
                cv2.drawMarker(annotated, target_pixel, (0, 255, 0),
                               cv2.MARKER_CROSS, 20, 2)
                cv2.line(annotated, center, target_pixel, (0, 255, 255), 1)
                error_x = target_x - center[0]
                error_y = target_y - center[1]
                cv2.putText(annotated,
                            f"Error X: {error_x:+.1f}px  Y: {error_y:+.1f}px"
                            f"  tolerance: {args.aim_tolerance}px",
                            (12, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 255), 2)

            if enabled and not triggered:
                if target is None:
                    previous = None
                    stable_since = None
                    stable_frames = 0
                    controller.update()
                    status = "Waiting for target"
                else:
                    same_target = (previous is not None
                                   and target[5] == previous[5]
                                   and overlap(target, previous) >= 0.3)
                    if not same_target:
                        stable_since = None
                        stable_frames = 0
                    previous = target
                    dx = error_x / width
                    dy = error_y / height
                    centered = (abs(error_x) <= args.aim_tolerance
                                and abs(error_y) <= args.aim_tolerance)
                    if centered:
                        controller.update()
                        stable_frames += 1
                        if stable_since is None:
                            stable_since = monotonic()
                        status = "Target centered - confirming"
                        if stable_frames >= 5 and monotonic()-stable_since >= 1:
                            # Acknowledge once per program run, including failed sends.
                            triggered = True
                            enabled = False
                            # Stop the speed worker so zero-speed packets cannot
                            # interrupt the subsequent recenter action.
                            controller.close()
                            controller = None
                            try:
                                accepted = ep.blaster.fire(
                                    fire_type=blaster.INFRARED_FIRE, times=1
                                )
                                print(f"Single IR command acknowledged: {accepted}", flush=True)
                                if accepted:
                                    sleep(0.5)
                            finally:
                                recenter_gimbal(ep.gimbal)
                            status = "IR acknowledged - centered" if accepted else "IR failed - centered"
                    else:
                        stable_since = None
                        stable_frames = 0
                        # Normalized image error -> angular speed (degrees/s).
                        yaw = (max(-20, min(20, dx*50))
                               if abs(error_x) > args.aim_tolerance else 0)
                        pitch = (max(-15, min(15, -dy*40))
                                 if abs(error_y) > args.aim_tolerance else 0)
                        controller.update(pitch, yaw, observed_at=observed_at)
                        status = "Centering target"
            elif triggered:
                status = "Test finished - gimbal centered"

            cv2.putText(annotated, status, (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(annotated, "T enable | Space pause | Q exit", (12, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow(WINDOW, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                return 0
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return 0
            if key == 32:
                if controller is not None:
                    controller.update()
                enabled = False
                stable_since = None
                stable_frames = 0
            if key in (ord("t"), ord("T")) and not triggered:
                enabled = True
                previous = None
                stable_since = None
                stable_frames = 0
    finally:
        try:
            if controller is not None:
                controller.close()
            if connected:
                try:
                    ep.gimbal.drive_speed(pitch_speed=0, yaw_speed=0)
                finally:
                    if streaming:
                        ep.camera.stop_video_stream()
        finally:
            cv2.destroyAllWindows()
            ep.close()


if __name__ == "__main__":
    try:
        print("Starting fruit_gimbal_ir.py...", flush=True)
        interpreter = Path(r"C:\yolo\python.exe")
        if (Path(sys.executable).resolve() != interpreter.resolve()
                and importlib.util.find_spec("ultralytics") is None):
            if not interpreter.is_file():
                raise RuntimeError(f"YOLO Python not found: {interpreter}")
            print(f"Switching to YOLO Python: {interpreter}", flush=True)
            raise SystemExit(subprocess.call(
                [str(interpreter), str(Path(__file__).resolve()), *sys.argv[1:]]
            ))
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        raise SystemExit(130)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"Stopped: {exc}", flush=True)
        raise SystemExit(1)
