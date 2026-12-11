# -*- coding: utf-8 -*-
"""共用一个 EP 连接，显示视频并控制底盘和云台。

基于本 SDK 的原生示例组合：
    examples/02_chassis/03_speed.py
    examples/03_gimbal/02_speed.py
    examples/04_camera/02_video_strategy.py

W/S 前后，A/D 横移，J/L 底盘转向，方向键转动云台。
松键停止，空格停止全部，Q/Esc 退出。只在视频窗口获得焦点时响应。
"""

import argparse
import ctypes
from ctypes import wintypes
from pathlib import Path
import queue
import sys
import threading
import time


# 从任意工作目录启动时，都优先加载这份 SDK 的 src 源码。
SDK_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SDK_ROOT / "src"))

WINDOW_NAME = "RoboMaster EP - Camera + Chassis + Gimbal"
LINEAR_SPEED = 0.1
CHASSIS_TURN_SPEED = 15.0
GIMBAL_SPEED = 10.0
CONTROL_INTERVAL = 0.1
INPUT_TIMEOUT = 0.3
VIDEO_FRESH_SECONDS = 0.3
VIDEO_TIMEOUT = 5.0
ZERO_CHASSIS = (0.0, 0.0, 0.0)
ZERO_GIMBAL = (0.0, 0.0)


def check_result(result, label, allow_none=False):
    """检查接口结果，兼容 SDK 异步接口成功时返回 None。"""
    if result is False or (result is None and not allow_none):
        raise RuntimeError(label + "失败，请查看 SDK 日志。")


def fix_chassis_push_result(chassis):
    """仅修正速度 PUSH 的本地发送结果；该协议没有设备应答。"""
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
        return True  # 仅表示本机发送未报错，并不表示小车已收到。

    chassis._send_sync_proto = send


class WindowKeyboard:
    """读取本视频窗口内实际按住的键，离开窗口时返回 None。"""

    KEY_CODES = {
        "w": 0x57, "s": 0x53, "a": 0x41, "d": 0x44,
        "j": 0x4A, "l": 0x4C, "up": 0x26, "down": 0x28,
        "left": 0x25, "right": 0x27, "space": 0x20,
        "q": 0x51, "escape": 0x1B,
    }

    def __init__(self, title):
        if sys.platform != "win32":
            raise RuntimeError("此示例的键盘控制目前支持 Windows。")
        self.title = title
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.user32.FindWindowW.argtypes = (
            wintypes.LPCWSTR, wintypes.LPCWSTR,
        )
        self.user32.FindWindowW.restype = wintypes.HWND
        self.user32.GetForegroundWindow.argtypes = ()
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
        self.user32.GetAsyncKeyState.restype = ctypes.c_short

    def read(self):
        """返回按键集合；失去焦点或使用修饰键时不接受运动输入。"""
        window = self.user32.FindWindowW(None, self.title)
        if not window or self.user32.GetForegroundWindow() != window:
            return None
        modifiers = (0x10, 0x11, 0x12, 0x5B, 0x5C)
        if any(self.user32.GetAsyncKeyState(key) & 0x8000
               for key in modifiers):
            return None
        return {key for key, code in self.KEY_CODES.items()
                if self.user32.GetAsyncKeyState(code) & 0x8000}


class KeyControls:
    """将按键转换成速度；停止后须先松开运动键才可再次运动。"""

    MOTION_KEYS = {"w", "s", "a", "d", "j", "l",
                   "up", "down", "left", "right"}

    def __init__(self):
        self.blocked = True

    def velocities(self, keys, video_ready):
        """返回底盘 (x, y, z) 和云台 (pitch, yaw) 速度。"""
        if keys is None or not video_ready or "space" in keys:
            self.blocked = True
            return ZERO_CHASSIS, ZERO_GIMBAL
        if self.blocked:
            if not keys & self.MOTION_KEYS:
                self.blocked = False
            return ZERO_CHASSIS, ZERO_GIMBAL
        chassis = (
            LINEAR_SPEED * (("w" in keys) - ("s" in keys)),
            LINEAR_SPEED * (("d" in keys) - ("a" in keys)),
            CHASSIS_TURN_SPEED * (("l" in keys) - ("j" in keys)),
        )
        gimbal = (
            GIMBAL_SPEED * (("up" in keys) - ("down" in keys)),
            GIMBAL_SPEED * (("right" in keys) - ("left" in keys)),
        )
        return chassis, gimbal


class MotionTargets:
    """在画面线程与控制线程之间传递最新速度，过期即归零。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.values = (ZERO_CHASSIS, ZERO_GIMBAL)
        self.updated_at = float("-inf")

    def update(self, chassis, gimbal):
        """发布本次输入。"""
        with self.lock:
            self.values = (chassis, gimbal)
            self.updated_at = time.monotonic()

    def read(self, index):
        """GUI 停顿或退出后，不继续使用旧的运动输入。"""
        with self.lock:
            if time.monotonic() - self.updated_at > INPUT_TIMEOUT:
                return (ZERO_CHASSIS, ZERO_GIMBAL)[index]
            return self.values[index]


class SpeedSender(threading.Thread):
    """独立发送一个模块的速度，避免底盘应答等待阻塞云台停止。"""

    def __init__(self, name, targets, index, send, stop_event,
                 allow_none=False):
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
        """速度变化时立即更新，否则每 0.1 秒更新一次。"""
        velocity = self.targets.read(self.index)
        now = time.monotonic()
        if (velocity != self.last_velocity or
                now - self.last_sent_at >= CONTROL_INTERVAL):
            check_result(self.send(*velocity), self.name, self.allow_none)
            self.last_velocity = velocity
            self.last_sent_at = now

    def run(self):
        """循环发送速度，结束时独立尝试停止本模块。"""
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
                check_result(self.send(*zero), self.name + "停止",
                             self.allow_none)
            except Exception as exc:
                if self.error is None:
                    self.error = exc
                self.stop_event.set()


def video_loop(camera, targets, senders, seconds=0):
    """在主线程显示视频并发布键盘输入，控制线程共用原机器人。"""
    import cv2

    keyboard = WindowKeyboard(WINDOW_NAME)
    controls = KeyControls()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    print("先点击视频画面；W/S 前后，A/D 横移，J/L 底盘转向。")
    print("方向键转动云台；松键停止，空格停止全部，Q/Esc 退出。")
    print("启动后保持静止，不按运动键不会自动移动。", flush=True)
    started_at = time.monotonic()
    last_frame_at = started_at
    last_frame = None
    frames = 0
    while not seconds or time.monotonic() - started_at < seconds:
        for sender in senders:
            if sender.error is not None:
                raise RuntimeError("{}：{}".format(sender.name, sender.error))
        try:
            frame = camera.read_cv2_image(strategy="newest", timeout=0.05)
        except queue.Empty:
            frame = None
        now = time.monotonic()
        if frame is not None:
            last_frame = frame
            last_frame_at = now
            if frames == 0:
                print("[OK] 收到视频：{} x {}".format(
                    frame.shape[1], frame.shape[0]), flush=True)
            frames += 1

        event_key = cv2.waitKey(1) & 0xFF
        keys = keyboard.read()
        if (event_key in (ord("q"), ord("Q"), 27) or
                (keys is not None and keys & {"q", "escape"})):
            break
        try:
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
        if event_key == 32 and keys is not None:
            keys.add("space")
        video_ready = (frames > 0 and
                       now - last_frame_at <= VIDEO_FRESH_SECONDS)
        chassis, gimbal = controls.velocities(keys, video_ready)
        targets.update(chassis, gimbal)
        if now - last_frame_at >= VIDEO_TIMEOUT:
            raise RuntimeError("连续 5 秒无视频，停止控制并退出。")
        if last_frame is None:
            continue
        display = last_frame.copy()
        cv2.rectangle(display, (0, 0), (display.shape[1], 101),
                      (0, 0, 0), -1)
        lines = (
            "W/S: Forward/Back   A/D: Strafe   J/L: Turn",
            "Arrow keys: Gimbal   SPACE: Stop   Q/ESC: Exit",
            "Chassis x={:.2f} y={:.2f} m/s z={:.0f} deg/s".format(
                *chassis),
            "Gimbal pitch={:.0f} yaw={:.0f} deg/s  {}".format(
                *gimbal, "RELEASE KEYS / CLICK VIDEO" if controls.blocked
                else "READY"),
        )
        for row, text in enumerate(lines):
            cv2.putText(display, text, (8, 20 + row * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.47,
                        (255, 255, 255), 1)
        cv2.imshow(WINDOW_NAME, display)
    if not frames:
        raise RuntimeError("没有收到有效的视频帧。")
    return frames


def ipv4(value):
    """验证命令行中的 IPv4 地址。"""
    import ipaddress

    try:
        return str(ipaddress.IPv4Address(value))
    except ipaddress.AddressValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def parse_args(argv=None):
    """默认 STA 自动搜索；--seconds 0 表示持续运行到主动退出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conn", choices=("sta", "ap", "rndis"),
                        default="sta")
    parser.add_argument("--local-ip", type=ipv4, help="电脑的 Wi-Fi IPv4")
    parser.add_argument("--robot-ip", type=ipv4, help="可选，小车 IPv4")
    parser.add_argument("--sn", help="多台 EP 时指定目标序列号")
    parser.add_argument("--seconds", type=int, default=0,
                        help="运行秒数，默认 0 表示持续运行")
    args = parser.parse_args(argv)
    if args.seconds < 0:
        parser.error("--seconds 必须大于或等于 0")
    if args.sn and args.robot_ip:
        parser.error("--sn 与 --robot-ip 只选一个")
    return args


def run(args):
    """建立一次连接，共用底盘、云台、相机对象，最后统一清理。"""
    import cv2
    from robomaster import chassis, config, conn, robot

    config.LOCAL_IP_STR = args.local_ip
    config.ROBOT_IP_STR = args.robot_ip
    if args.conn == "sta" and not args.robot_ip:
        print("正在搜索同一网络中的 EP……", flush=True)
        config.ROBOT_IP_STR = conn.scan_robot_ip(args.sn, timeout=3.0)
        if not config.ROBOT_IP_STR:
            raise RuntimeError("未找到小车；确认同一网络且已结束其他 SDK 程序。")
    connection_type = {
        "sta": conn.CONNECTION_WIFI_STA,
        "ap": conn.CONNECTION_WIFI_AP,
        "rndis": conn.CONNECTION_USB_RNDIS,
    }[args.conn]
    ep_robot = robot.Robot()
    connected = False
    video_attempted = False
    stop_event = threading.Event()
    senders = []
    try:
        check_result(ep_robot.initialize(conn_type=connection_type,
                                         sn=args.sn), "连接机器人")
        connected = True
        check_result(ep_robot.set_robot_mode(mode=robot.FREE), "设置自由模式")
        print("[OK] 已连接 {}，SDK 源码：{}".format(
            ep_robot.ip, robot.__file__), flush=True)
        ep_chassis = ep_robot.chassis
        if isinstance(ep_chassis, chassis.Chassis):
            fix_chassis_push_result(ep_chassis)
        ep_gimbal = ep_robot.gimbal
        ep_camera = ep_robot.camera
        targets = MotionTargets()
        senders = [
            SpeedSender(
                "底盘", targets, 0,
                lambda x, y, z: ep_chassis.drive_speed(
                    x=x, y=y, z=z, timeout=INPUT_TIMEOUT), stop_event),
            SpeedSender(
                "云台", targets, 1,
                lambda pitch, yaw: ep_gimbal.drive_speed(
                    pitch_speed=pitch, yaw_speed=yaw), stop_event,
                allow_none=True),
        ]
        video_attempted = True
        check_result(ep_camera.start_video_stream(
            display=False, resolution="360p"), "开启视频")
        for sender in senders:
            sender.start()
        frames = video_loop(ep_camera, targets, senders, args.seconds)
        print("[OK] 视频控制结束，共读取 {} 帧。".format(frames))
    finally:
        active_error = sys.exc_info()[1]
        cleanup_errors = []
        stop_event.set()
        for sender in senders:
            if sender.ident is not None:
                sender.join(timeout=5)
                if sender.is_alive():
                    cleanup_errors.append(sender.name + "控制线程未退出")
                elif sender.error is not None:
                    cleanup_errors.append(str(sender.error))
        if connected:
            for label, stop, allow_none in (
                ("底盘停止", lambda: ep_robot.chassis.drive_speed(
                    x=0, y=0, z=0), False),
                ("云台停止", lambda: ep_robot.gimbal.drive_speed(
                    pitch_speed=0, yaw_speed=0), True),
            ):
                try:
                    check_result(stop(), label, allow_none)
                except Exception as exc:
                    cleanup_errors.append("{}：{}".format(label, exc))
        if video_attempted:
            try:
                check_result(ep_robot.camera.stop_video_stream(), "关闭视频")
            except Exception as exc:
                cleanup_errors.append(str(exc))
        try:
            ep_robot.close()
        except Exception as exc:
            cleanup_errors.append("关闭 SDK：{}".format(exc))
        cv2.destroyAllWindows()
        if cleanup_errors:
            message = "；".join(cleanup_errors)
            if active_error is not None:
                print("[清理异常] " + message, file=sys.stderr)
            else:
                raise RuntimeError(message)


def main(argv=None):
    """命令行入口。"""
    args = parse_args(argv)
    try:
        run(args)
        print("[OK] 底盘、云台已请求停止，视频和连接已关闭。")
        return 0
    except KeyboardInterrupt:
        print("\n[中断] 已执行停止和退出清理。", file=sys.stderr)
        return 130
    except Exception as exc:
        print("[FAIL] {}".format(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    for output in (sys.stdout, sys.stderr):
        if hasattr(output, "reconfigure"):
            output.reconfigure(encoding="utf-8")
    sys.exit(main())
