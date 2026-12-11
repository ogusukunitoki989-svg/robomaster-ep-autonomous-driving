"""实验性实时识别预览；只读摄像头和遥测，不发送运动或云台控制指令。"""

import argparse
import ipaddress
import math
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "RoboMaster-SDK" / "src"))

import cv2

WINDOW = "EP Lane Preview - NO MOTION"
MAX_AGE = 0.5


class Telemetry:
    """Thread-safe read-only SDK telemetry with monotonic receive timestamps."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pose = self._velocity = None
        self._position = self._attitude = None

    def update_position(self, data):
        self._store('_position', data, 3)

    def update_attitude(self, data):
        self._store('_attitude', data, 3)

    def odometry(self, now):
        with self._lock:
            position, attitude = self._position, self._attitude
        if (position is None or attitude is None or
                not all(0 <= now-entry[0] <= .3 for entry in (position, attitude)) or
                abs(position[0]-attitude[0]) > .15):
            return None
        return (position[1][0], position[1][1], attitude[1][0])

    def update_pose(self, data):
        self._store("_pose", data, 4)

    def update_velocity(self, data):
        self._store("_velocity", data, 6)

    def _store(self, name, data, length):
        try:
            values = tuple(float(value) for value in data)
            if len(values) != length or not all(math.isfinite(x) for x in values):
                return
        except (TypeError, ValueError, OverflowError):
            return
        with self._lock:
            setattr(self, name, (time.monotonic(), values))

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            pose, velocity = self._pose, self._velocity
        def fresh(entry):
            if entry is None or not 0 <= now - entry[0] <= MAX_AGE:
                return None
            return entry[1]
        return fresh(pose), fresh(velocity)

    def pose_sample(self, now=None):
        """Return (receive time, values) only while the pose is fresh."""
        now = time.monotonic() if now is None else now
        with self._lock:
            pose = self._pose
        if pose is None or not 0 <= now - pose[0] <= MAX_AGE:
            return None
        return pose


def ipv4(value):
    try:
        return str(ipaddress.IPv4Address(value))
    except ipaddress.AddressValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--live", action="store_true", help="连接小车，仅预览和读取遥测")
    group.add_argument("--video", help="读取已保存的录像，不连接小车")
    parser.add_argument("--local-ip", type=ipv4, help="电脑 Wi-Fi IPv4")
    parser.add_argument("--robot-ip", type=ipv4, help="小车 IPv4，不填时自动搜索")
    parser.add_argument("--seconds", type=float, default=0, help="预览时长，0 表示手动退出")
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or args.seconds < 0:
        parser.error("--seconds 应为非负有限数字")
    if args.video and (args.local_ip or args.robot_ip):
        parser.error("--video 不使用网络参数")
    return args


def draw_status(frame, result, telemetry):
    """Display estimates as candidates only; do not infer safety or commands."""
    image = result.overlay.copy()
    pose, velocity = telemetry.snapshot()
    if pose is None:
        pose_text = "Gimbal rel: unavailable/stale"
    else:
        pose_text = "Gimbal rel pitch={:.1f} yaw={:.1f} deg".format(pose[0], pose[1])
    if velocity is None:
        velocity_text = "Chassis velocity: unavailable/stale"
    else:
        velocity_text = "Body v x={:.2f} y={:.2f} z={:.2f} m/s".format(*velocity[3:6])
    lane_text = ("CANDIDATE (UNVERIFIED) err={:+.2f}".format(result.error)
                 if result.valid and result.error is not None else "UNCERTAIN / STOP")
    cv2.rectangle(image, (0, 0), (image.shape[1], 92), (0, 0, 0), -1)
    for i, text in enumerate(("PREVIEW ONLY - NO MOTION - Q/ESC EXIT", lane_text,
                              pose_text, velocity_text)):
        cv2.putText(image, text, (5, 18 + i * 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.43, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def preview(get_frame, detector, telemetry, seconds=0):
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    start = last = time.monotonic()
    frames = 0
    while not seconds or time.monotonic() - start < seconds:
        try:
            frame = get_frame()
        except queue.Empty:
            frame = None
        now = time.monotonic()
        if frame is None:
            if now - last > 5:
                raise RuntimeError("连续 5 秒没有新视频帧")
        else:
            last = now
            result = detector.analyze(frame)
            cv2.imshow(WINDOW, draw_status(frame, result, telemetry))
            frames += 1
        key = cv2.waitKey(1) & 0xff
        if key in (ord("q"), ord("Q"), 27):
            break
        try:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
    return frames


def live(args, detector):
    from robomaster import config, conn, robot
    config.LOCAL_IP_STR = args.local_ip
    config.ROBOT_IP_STR = args.robot_ip
    if not args.robot_ip:
        print("正在搜索同一网络的小车……", flush=True)
        config.ROBOT_IP_STR = conn.scan_robot_ip(timeout=3.0)
        if not config.ROBOT_IP_STR:
            raise RuntimeError("未找到小车；请确认组网和其他 SDK 程序已退出")
    ep = robot.Robot()
    pose_subscribed = velocity_subscribed = video_started = False
    telemetry = Telemetry()
    try:
        if not ep.initialize(conn_type=conn.CONNECTION_WIFI_STA):
            raise RuntimeError("连接失败")
        print("[OK] 已连接 {}。仅预览，不控制底盘或云台。".format(ep.ip), flush=True)
        pose_subscribed = bool(ep.gimbal.sub_angle(freq=10, callback=telemetry.update_pose))
        velocity_subscribed = bool(ep.chassis.sub_velocity(freq=10, callback=telemetry.update_velocity))
        if not pose_subscribed or not velocity_subscribed:
            print("[提示] 遥测订阅失败；缺失的数据显示 unavailable。", flush=True)
        # Mark attempted before the call to clean up partially started streams.
        video_started = True
        if not ep.camera.start_video_stream(display=False, resolution="360p"):
            raise RuntimeError("开启视频失败")
        return preview(lambda: ep.camera.read_cv2_image(strategy="newest", timeout=0.05),
                       detector, telemetry, args.seconds)
    finally:
        for label, operation, enabled in (
            ("云台角度取消订阅", lambda: ep.gimbal.unsub_angle(), pose_subscribed),
            ("底盘速度取消订阅", lambda: ep.chassis.unsub_velocity(), velocity_subscribed),
            ("关闭视频", lambda: ep.camera.stop_video_stream(), video_started),
        ):
            if enabled:
                try:
                    operation()
                except Exception as exc:
                    print("[清理异常] {}：{}".format(label, exc), file=sys.stderr)
        ep.close()


def video(args, detector):
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError("无法打开录像：" + args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if math.isfinite(fps) and fps > 0 else 10.0
    try:
        telemetry = Telemetry()
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        start = time.monotonic()
        count = 0
        while not args.seconds or time.monotonic() - start < args.seconds:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow(WINDOW, draw_status(frame, detector.analyze(frame), telemetry))
            count += 1
            key = cv2.waitKey(max(1, int(1000 / fps))) & 0xff
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        return count
    finally:
        cap.release()


def main(argv=None):
    args = parse_args(argv)
    # Imported after argument parsing so --help works before dependencies exist.
    from lane_follow_vision import LaneDetector
    try:
        detector = LaneDetector()
        count = live(args, detector) if args.live else video(args, detector)
        print("[OK] 预览结束，共 {} 帧。未发送底盘或云台控制指令。".format(count))
        return 0
    except KeyboardInterrupt:
        print("[中断] 已退出预览。", file=sys.stderr)
        return 130
    except Exception as exc:
        print("[FAIL] {}".format(exc), file=sys.stderr)
        return 1
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
