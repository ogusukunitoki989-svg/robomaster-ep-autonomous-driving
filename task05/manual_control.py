# -*- coding: utf-8 -*-
"""键盘实时调控 RoboMaster EP 底盘移动与云台姿态（带实时画面、云台角度显示和三档调速）。

按键说明（先点击视频窗口获取焦点）：
- 底盘移动：W/S 前进/后退，A/D 左/右横移，J/L 左/右旋转
- 云台转动：方向键 ↑/↓/←/→（或 I/K/U/O）控制俯仰与偏航
- 云台预设：C 回中(0°, 0°)，T 对齐循迹视角(默认 pitch=-16°, yaw=0°)
- 速度档位：1 微调档，2 标准档(默认)，3 快速档
- 辅助显示：G 开关中心十字与循迹扫描参考线
- 安全退出：松键即停，空格急停，Q / Esc 或关闭窗口退出
"""

import argparse
import ctypes
from ctypes import wintypes
import ipaddress
import math
from pathlib import Path
import queue
import sys
import threading
import time


SDK_ROOT = Path(__file__).resolve().parents[1] / "RoboMaster-SDK"
if (SDK_ROOT / "src").is_dir() and str(SDK_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(SDK_ROOT / "src"))

# 复用本机 robomaster / Python389 环境下的 SDK 依赖（如有）
SDK_DEPENDENCIES = (Path(__file__).resolve().parents[3] / "projectenvironment"
                    / "Python389" / "Lib" / "site-packages")
if SDK_DEPENDENCIES.is_dir() and str(SDK_DEPENDENCIES) not in sys.path:
    sys.path.append(str(SDK_DEPENDENCIES))

WINDOW_NAME = "RoboMaster EP - Keyboard Chassis & Gimbal Control"
CONTROL_INTERVAL = 0.08
INPUT_TIMEOUT = 0.30
VIDEO_FRESH_SECONDS = 0.30
VIDEO_TIMEOUT = 5.0
ZERO_CHASSIS = (0.0, 0.0, 0.0)
ZERO_GIMBAL = (0.0, 0.0)
SCAN_ROW_FRACTIONS = (0.63, 0.73, 0.83)

# (档位名, 平移速度 m/s, 底盘转速 deg/s, 云台转速 deg/s)
SPEED_PRESETS = {
    1: ("FINE", 0.08, 12.0, 8.0),
    2: ("NORMAL", 0.15, 25.0, 18.0),
    3: ("FAST", 0.30, 45.0, 35.0),
}


def wrap_angle(angle):
    """将角度归一化到 (-180, 180]。"""
    return (angle + 180.0) % 360.0 - 180.0


def clip(value, limit):
    return max(-limit, min(limit, value))


def check_result(result, label, allow_none=False):
    """检查 SDK 返回值，兼容异步接口成功返回 None。"""
    if result is False or (result is None and not allow_none):
        raise RuntimeError(label + "失败，请查看 SDK 日志。")


def fix_chassis_push_result(chassis):
    """修正底盘速度 PUSH 协议的本地发送返回值。"""
    from robomaster import protocol

    original = chassis._send_sync_proto

    def send(proto, target=None):
        if not isinstance(proto, protocol.ProtoChassisSpeedMode):
            return original(proto, target)
        client = chassis._client
        connection = client._conn if client is not None else None
        if (client is None or not client._running or connection is None or
                not connection._sock):
            raise RuntimeError("底盘连接未就绪，无法发送速度指令")
        msg = protocol.Msg(client.hostbyte, target or chassis._host, proto)
        if msg._need_ack != 0:
            raise RuntimeError("底盘速度协议需要应答，无法使用此发送方式")
        connection.send(msg.pack())
        return True

    chassis._send_sync_proto = send


def send_gimbal_speed(gimbal, pitch, yaw):
    """连接就绪时发送云台速度指令（SDK 异步返回 None 视为本地发送成功）。"""
    client = getattr(gimbal, "_client", None)
    if client is not None:
        connection = getattr(client, "_conn", None)
        if not getattr(client, "_running", False) or connection is None or not getattr(connection, "_sock", None):
            raise RuntimeError("云台连接未就绪，无法发送速度指令")
    return gimbal.drive_speed(pitch_speed=pitch, yaw_speed=yaw)


class GimbalPoseState:
    """线程安全保存最新云台角度 (pitch, yaw, ground_pitch, ground_yaw)。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.pose = None
        self.updated_at = float("-inf")

    def update(self, angle_info):
        if angle_info is None or len(angle_info) < 4:
            return
        values = tuple(float(v) for v in angle_info[:4])
        if not all(math.isfinite(v) for v in values):
            return
        with self.lock:
            self.pose = values
            self.updated_at = time.monotonic()

    def read(self, max_age=0.5):
        with self.lock:
            if self.pose is None or time.monotonic() - self.updated_at > max_age:
                return None
            return self.pose


class WindowKeyboard:
    """仅当本视频窗口处于前台且无修饰键时，读取当前按住的键集合。"""

    KEY_CODES = {
        "w": 0x57, "s": 0x53, "a": 0x41, "d": 0x44,
        "j": 0x4A, "l": 0x4C,
        "i": 0x49, "k": 0x4B, "u": 0x55, "o": 0x4F,
        "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
        "c": 0x43, "t": 0x54, "g": 0x47,
        "1": 0x31, "2": 0x32, "3": 0x33,
        "space": 0x20, "q": 0x51, "escape": 0x1B,
    }

    def __init__(self, title):
        if sys.platform != "win32":
            raise RuntimeError("键盘实时调控目前仅支持 Windows。")
        self.title = title
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.user32.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        self.user32.FindWindowW.restype = wintypes.HWND
        self.user32.GetForegroundWindow.argtypes = ()
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
        self.user32.GetAsyncKeyState.restype = ctypes.c_short

    def read(self):
        window = self.user32.FindWindowW(None, self.title)
        if not window or self.user32.GetForegroundWindow() != window:
            return None
        modifiers = (0x10, 0x11, 0x12, 0x5B, 0x5C)
        if any(self.user32.GetAsyncKeyState(key) & 0x8000 for key in modifiers):
            return None
        return {key for key, code in self.KEY_CODES.items()
                if self.user32.GetAsyncKeyState(code) & 0x8000}


class ManualController:
    """将按键状态转换为底盘与云台目标速度，支持三档调速与云台预设位闭环。"""

    CHASSIS_KEYS = {"w", "s", "a", "d", "j", "l"}
    GIMBAL_KEYS = {"up", "down", "left", "right", "i", "k", "u", "o"}
    MOTION_KEYS = CHASSIS_KEYS | GIMBAL_KEYS

    def __init__(self, linear_speed=None, turn_speed=None, gimbal_speed=None,
                 track_pitch=-16.0, preset=2):
        self.preset = preset if preset in SPEED_PRESETS else 2
        self.custom_linear = linear_speed
        self.custom_turn = turn_speed
        self.custom_gimbal = gimbal_speed
        self.track_pitch = max(-25.0, min(25.0, float(track_pitch)))
        self.blocked = True
        self.gimbal_target = None  # (target_pitch, target_yaw)
        self.show_guides = True
        self._last_g = False

    def speeds(self):
        name, lin, turn, gimb = SPEED_PRESETS[self.preset]
        if self.custom_linear is not None:
            lin = self.custom_linear
        if self.custom_turn is not None:
            turn = self.custom_turn
        if self.custom_gimbal is not None:
            gimb = self.custom_gimbal
        return name, lin, turn, gimb

    def step(self, keys, video_ready, pose=None):
        """返回 (chassis_vel, gimbal_vel, status_text)。"""
        if keys is None or not video_ready or "space" in keys:
            self.blocked = True
            self.gimbal_target = None
            self._last_g = False
            reason = "SPACE STOP" if (keys is not None and "space" in keys) else (
                "CLICK VIDEO WINDOW" if keys is None else "WAITING VIDEO")
            return ZERO_CHASSIS, ZERO_GIMBAL, reason

        # 辅助线开关（边沿触发）
        g_down = "g" in keys
        if g_down and not self._last_g:
            self.show_guides = not self.show_guides
        self._last_g = g_down

        # 速度档位切换
        for digit in (1, 2, 3):
            if str(digit) in keys:
                self.preset = digit
                self.custom_linear = self.custom_turn = self.custom_gimbal = None

        if self.blocked:
            if not (keys & self.MOTION_KEYS) and "c" not in keys and "t" not in keys:
                self.blocked = False
            return ZERO_CHASSIS, ZERO_GIMBAL, "RELEASE KEYS TO ARM"

        _, lin, turn, gimb = self.speeds()
        chassis = (
            lin * (("w" in keys) - ("s" in keys)),
            lin * (("d" in keys) - ("a" in keys)),
            turn * (("l" in keys) - ("j" in keys)),
        )

        # 手动云台按键优先，随时打断自动回中/预设定位
        pitch_dir = (("up" in keys or "i" in keys) - ("down" in keys or "k" in keys))
        yaw_dir = (("right" in keys or "o" in keys) - ("left" in keys or "u" in keys))
        if pitch_dir or yaw_dir:
            self.gimbal_target = None
            return chassis, (gimb * pitch_dir, gimb * yaw_dir), "MANUAL"

        if "c" in keys:
            self.gimbal_target = (0.0, 0.0)
        elif "t" in keys:
            self.gimbal_target = (self.track_pitch, 0.0)

        if self.gimbal_target is not None:
            if pose is None:
                self.gimbal_target = None
                return chassis, ZERO_GIMBAL, "NO GIMBAL POSE FOR PRESET"
            dp = self.gimbal_target[0] - pose[0]
            dy = wrap_angle(self.gimbal_target[1] - pose[1])
            if abs(dp) <= 0.6 and abs(dy) <= 0.8:
                self.gimbal_target = None
                return chassis, ZERO_GIMBAL, "GIMBAL ALIGNED"
            pitch_cmd = clip(2.8 * dp, max(gimb, 24.0)) if abs(dp) > 0.6 else 0.0
            yaw_cmd = clip(3.2 * dy, max(gimb, 35.0)) if abs(dy) > 0.8 else 0.0
            return chassis, (pitch_cmd, yaw_cmd), "ALIGNING GIMBAL -> ({:+.0f}, {:+.0f})".format(
                self.gimbal_target[0], self.gimbal_target[1])

        return chassis, ZERO_GIMBAL, "READY"


class MotionTargets:
    """线程安全共享最新速度目标，超时自动归零。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.values = (ZERO_CHASSIS, ZERO_GIMBAL)
        self.updated_at = float("-inf")

    def update(self, chassis, gimbal):
        with self.lock:
            self.values = (chassis, gimbal)
            self.updated_at = time.monotonic()

    def read(self, index):
        with self.lock:
            if time.monotonic() - self.updated_at > INPUT_TIMEOUT:
                return (ZERO_CHASSIS, ZERO_GIMBAL)[index]
            return self.values[index]


class SpeedSender(threading.Thread):
    """独立发送底盘或云台速度，避免相互阻塞，退出时保证发零速。"""

    def __init__(self, name, targets, index, send, stop_event, allow_none=False):
        super().__init__(name=name, daemon=True)
        self.targets = targets
        self.index = index
        self.send = send
        self.stop_event = stop_event
        self.allow_none = allow_none
        self.error = None
        self.last_velocity = None
        self.last_sent_at = float("-inf")

    def send_once(self):
        velocity = self.targets.read(self.index)
        now = time.monotonic()
        if velocity != self.last_velocity or now - self.last_sent_at >= CONTROL_INTERVAL:
            check_result(self.send(*velocity), self.name, self.allow_none)
            self.last_velocity = velocity
            self.last_sent_at = now

    def run(self):
        try:
            while not self.stop_event.is_set():
                self.send_once()
                self.stop_event.wait(0.02)
        except Exception as exc:
            self.error = exc
            self.stop_event.set()
        finally:
            zero = (ZERO_CHASSIS, ZERO_GIMBAL)[self.index]
            try:
                check_result(self.send(*zero), self.name + "停止", self.allow_none)
            except Exception as exc:
                if self.error is None:
                    self.error = exc
                self.stop_event.set()


def ipv4(value):
    try:
        return str(ipaddress.IPv4Address(value))
    except ipaddress.AddressValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conn", choices=("sta", "ap", "rndis"), default="sta",
                        help="连接模式，默认 sta")
    parser.add_argument("--local-ip", type=ipv4, help="电脑 Wi-Fi IPv4（多网卡时建议指定）")
    parser.add_argument("--robot-ip", type=ipv4, help="小车 IPv4（留空则自动搜索）")
    parser.add_argument("--sn", help="多台 EP 时指定目标序列号")
    parser.add_argument("--resolution", choices=("360p", "720p"), default="720p",
                        help="视频分辨率，默认 720p（与 task04 一致）")
    parser.add_argument("--speed", type=float, help="自定义平移速度 m/s (0.03-0.60)")
    parser.add_argument("--turn-speed", type=float, help="自定义底盘旋转速度 deg/s (5-90)")
    parser.add_argument("--gimbal-speed", type=float, help="自定义云台转速 deg/s (3-60)")
    parser.add_argument("--track-pitch", type=float, default=-16.0,
                        help="按 T 一键对齐的循迹俯仰角，默认 -16°")
    parser.add_argument("--preset", type=int, choices=(1, 2, 3), default=2,
                        help="初始速度档位：1 微调 / 2 标准(默认) / 3 快速")
    args = parser.parse_args(argv)
    if args.sn and args.robot_ip:
        parser.error("--sn 与 --robot-ip 只选一个")
    if args.speed is not None and not 0.03 <= args.speed <= 0.60:
        parser.error("--speed 需在 0.03 到 0.60 m/s 之间")
    if args.turn_speed is not None and not 5.0 <= args.turn_speed <= 90.0:
        parser.error("--turn-speed 需在 5 到 90 deg/s 之间")
    if args.gimbal_speed is not None and not 3.0 <= args.gimbal_speed <= 60.0:
        parser.error("--gimbal-speed 需在 3 到 60 deg/s 之间")
    if not -25.0 <= args.track_pitch <= 25.0:
        parser.error("--track-pitch 需在 -25 到 25 度之间")
    return args


def draw_overlay(frame, controller, chassis, gimbal, pose, status):
    import cv2

    display = frame.copy()
    h, w = display.shape[:2]
    if controller.show_guides:
        cv2.line(display, (w // 2, 0), (w // 2, h - 1), (255, 160, 0), 1)
        cv2.line(display, (0, h // 2), (w - 1, h // 2), (255, 160, 0), 1)
        for frac in SCAN_ROW_FRACTIONS:
            y = int(h * frac)
            cv2.line(display, (0, y), (w - 1, y), (0, 220, 220), 1)
            cv2.putText(display, "{}%".format(int(frac * 100)), (6, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 220), 1)

    name, lin, turn, gimb = controller.speeds()
    pose_text = ("Pitch {:+.1f} deg | Yaw {:+.1f} deg".format(pose[0], pose[1])
                 if pose is not None else "Pose: WAITING...")
    lines = (
        "W/S Fwd/Back | A/D Strafe | J/L Turn | Arrows or I/K/U/O Gimbal",
        "1/2/3 Speed [{}: {:.2f}m/s {:.0f}/{:.0f}deg/s] | C Center | T Track({:+.0f}) | G Guides".format(
            name, lin, turn, gimb, controller.track_pitch),
        "Chassis: x={:+.2f} y={:+.2f} m/s z={:+.0f} deg/s | Gimbal cmd: p={:+.0f} y={:+.0f} deg/s".format(
            chassis[0], chassis[1], chassis[2], gimbal[0], gimbal[1]),
        "Gimbal Angle: {} | Status: {} | SPACE Stop | Q/ESC Exit".format(pose_text, status),
    )
    cv2.rectangle(display, (0, 0), (w, 104), (0, 0, 0), -1)
    for row, text in enumerate(lines):
        color = (0, 230, 255) if row == 3 else (240, 240, 240)
        cv2.putText(display, text, (8, 22 + row * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1)
    return display


def run(args):
    import cv2
    from robomaster import chassis as rm_chassis, config, conn, robot

    if not hasattr(config, "DEFAULT_CONN_PROTO") and hasattr(config, "DEFAULT_PROTO_TYPE"):
        config.DEFAULT_CONN_PROTO = config.DEFAULT_PROTO_TYPE
    config.LOCAL_IP_STR = args.local_ip
    config.ROBOT_IP_STR = args.robot_ip
    if args.conn == "sta" and not args.robot_ip:
        print("正在搜索同一网络中的 EP……", flush=True)
        config.ROBOT_IP_STR = conn.scan_robot_ip(args.sn, timeout=3.0)
        if not config.ROBOT_IP_STR:
            raise RuntimeError("未找到小车，请确认已连同一网络或显式指定 --robot-ip。")

    conn_type = {
        "sta": conn.CONNECTION_WIFI_STA,
        "ap": conn.CONNECTION_WIFI_AP,
        "rndis": conn.CONNECTION_USB_RNDIS,
    }[args.conn]

    ep = robot.Robot()
    connected = False
    pose_subscribed = False
    video_started = False
    stop_event = threading.Event()
    senders = []
    pose_state = GimbalPoseState()
    targets = MotionTargets()

    try:
        check_result(ep.initialize(conn_type=conn_type, sn=args.sn), "连接机器人")
        connected = True
        check_result(ep.set_robot_mode(mode=robot.FREE), "设置自由模式")
        if isinstance(ep.chassis, rm_chassis.Chassis):
            fix_chassis_push_result(ep.chassis)
        check_result(ep.gimbal.sub_angle(freq=20, callback=pose_state.update), "订阅云台角度")
        pose_subscribed = True
        video_started = True
        check_result(ep.camera.start_video_stream(display=False, resolution=args.resolution),
                     "开启{}视频".format(args.resolution))

        senders = [
            SpeedSender("底盘", targets, 0,
                        lambda x, y, z: ep.chassis.drive_speed(x=x, y=y, z=z, timeout=INPUT_TIMEOUT),
                        stop_event),
            SpeedSender("云台", targets, 1,
                        lambda p, y: send_gimbal_speed(ep.gimbal, p, y),
                        stop_event, allow_none=True),
        ]
        for sender in senders:
            sender.start()

        keyboard = WindowKeyboard(WINDOW_NAME)
        controller = ManualController(
            linear_speed=args.speed,
            turn_speed=args.turn_speed,
            gimbal_speed=args.gimbal_speed,
            track_pitch=args.track_pitch,
            preset=args.preset,
        )
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        print("[OK] 已连接 {}，SDK：{}".format(ep.ip, robot.__file__), flush=True)
        print("[控制] 点击视频窗口获得焦点：W/S/A/D/J/L 控底盘，方向键或 I/K/U/O 控云台。", flush=True)
        print("[快捷] 1/2/3 切换速度档位，C 云台回中，T 对齐循迹视角({:+.0f}°)，G 开关参考线，空格急停，Q/Esc 退出。".format(
            args.track_pitch), flush=True)

        started_at = time.monotonic()
        last_frame_at = started_at
        last_frame = None
        frames = 0
        while True:
            for sender in senders:
                if sender.error is not None:
                    raise RuntimeError("{}发送失败：{}".format(sender.name, sender.error))
            try:
                frame = ep.camera.read_cv2_image(strategy="newest", timeout=0.05)
            except queue.Empty:
                frame = None
            now = time.monotonic()
            if frame is not None:
                last_frame = frame
                last_frame_at = now
                if frames == 0:
                    print("[OK] 收到视频：{} x {}".format(frame.shape[1], frame.shape[0]), flush=True)
                frames += 1

            event_key = cv2.waitKey(1) & 0xFF
            keys = keyboard.read()
            if event_key in (ord("q"), ord("Q"), 27) or (keys is not None and keys & {"q", "escape"}):
                break
            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
            if event_key == 32 and keys is not None:
                keys.add("space")

            video_ready = frames > 0 and (now - last_frame_at <= VIDEO_FRESH_SECONDS)
            pose = pose_state.read()
            chassis_cmd, gimbal_cmd, status = controller.step(keys, video_ready, pose)
            targets.update(chassis_cmd, gimbal_cmd)

            if now - last_frame_at >= VIDEO_TIMEOUT:
                raise RuntimeError("连续 5 秒未收到视频帧，已停止并退出。")
            if last_frame is not None:
                cv2.imshow(WINDOW_NAME, draw_overlay(
                    last_frame, controller, chassis_cmd, gimbal_cmd, pose, status))
    finally:
        targets.update(ZERO_CHASSIS, ZERO_GIMBAL)
        stop_event.set()
        for sender in senders:
            if sender.ident is not None:
                sender.join(timeout=3)
        if connected:
            for label, fn, allow_none in (
                ("底盘停止", lambda: ep.chassis.drive_speed(x=0, y=0, z=0), False),
                ("云台停止", lambda: send_gimbal_speed(ep.gimbal, 0, 0), True),
            ):
                try:
                    check_result(fn(), label, allow_none)
                except Exception as exc:
                    print("[清理警告] {}：{}".format(label, exc), file=sys.stderr)
        if pose_subscribed:
            try:
                ep.gimbal.unsub_angle()
            except Exception as exc:
                print("[清理警告] 取消云台订阅：{}".format(exc), file=sys.stderr)
        if video_started:
            try:
                ep.camera.stop_video_stream()
            except Exception as exc:
                print("[清理警告] 关闭视频：{}".format(exc), file=sys.stderr)
        if connected:
            try:
                ep.close()
            except Exception as exc:
                print("[清理警告] 关闭 SDK：{}".format(exc), file=sys.stderr)
        cv2.destroyAllWindows()


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
        print("[OK] 已停止底盘与云台并安全退出。")
        return 0
    except KeyboardInterrupt:
        print("\n[中断] 已发送停止指令并退出。", file=sys.stderr)
        return 130
    except Exception as exc:
        print("[FAIL] {}".format(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    sys.exit(main())
