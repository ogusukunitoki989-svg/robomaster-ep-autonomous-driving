# -*- coding: utf-8 -*-
"""任务 02：逐项验证 RoboMaster EP。默认只检查环境，不连接机器人。"""

import argparse
from contextlib import contextmanager
import importlib
import ipaddress
import queue
import sys
import time


TESTS = (
    "check", "connect", "camera", "drive-camera",
    "chassis-distance", "chassis-speed", "chassis-wheels",
    "gimbal-angle", "gimbal-speed", "gimbal-power",
)


def require_ok(result, label):
    if not result:
        raise RuntimeError(label + "失败，请查看 SDK 日志。")


def wait_action(action, label):
    if not action.wait_for_completed(timeout=8):
        raise RuntimeError(label + "超时。")
    # SDK 的“完成”也包含失败、拒绝，必须另行检查成功状态。
    if not action.has_succeeded:
        raise RuntimeError("{}失败，状态：{}".format(label, action.state))
    print("[OK] " + label)


def check_environment():
    print("Python: {}\n解释器: {}".format(sys.version.split()[0], sys.executable))
    if not (3, 6) <= sys.version_info[:2] <= (3, 8):
        print("[提示] 本项目按 PPT 使用 Python 3.6～3.8；现有可用环境是 Python 3.8.8。")
    modules = {}
    failures = []
    for name in (
        "robomaster.robot", "robomaster.version", "cv2", "numpy",
        "libmedia_codec", "netifaces", "netaddr",
    ):
        try:
            module = importlib.import_module(name)
            modules[name] = module
            print("[OK] {} {}".format(name, getattr(module, "__version__", "")))
        except Exception as exc:
            failures.append(name)
            print("[FAIL] {}: {}".format(name, exc))
    if failures:
        raise RuntimeError("环境缺少或无法加载：" + ", ".join(failures))

    cv2, np = modules["cv2"], modules["numpy"]
    cv2.cvtColor(np.zeros((4, 4, 3), dtype=np.uint8), cv2.COLOR_BGR2HSV)
    codec = modules["libmedia_codec"]
    codec.H264Decoder()
    codec.OpusDecoder()
    print("[OK] OpenCV / NumPy 图像处理和音视频解码器初始化")
    interfaces = modules["netifaces"]
    print("本机 IPv4（连接多张网卡时，可用 --local-ip 指定）：")
    for interface in interfaces.interfaces():
        for address in interfaces.ifaddresses(interface).get(interfaces.AF_INET, []):
            print("  {}".format(address["addr"]))
    print("[OK] 环境检查通过；本次未连接或控制机器人。")


@contextmanager
def robot_session(args):
    from robomaster import config, conn, robot

    config.LOCAL_IP_STR = args.local_ip
    config.ROBOT_IP_STR = args.robot_ip
    if args.conn == "sta" and not args.robot_ip:
        print("正在搜索同一网络中的 EP……", flush=True)
        discovered_ip = conn.scan_robot_ip(user_sn=args.sn, timeout=3.0)
        if not discovered_ip:
            raise RuntimeError(
                "未收到 EP 广播。确认电脑和小车在同一网络、没有其他 SDK 程序占用连接；"
                "已知小车 IP 时可加 --robot-ip，必要时加 --local-ip。"
            )
        config.ROBOT_IP_STR = discovered_ip

    ep = robot.Robot()
    connected = False
    try:
        # 该版 SDK 用 is 比较连接类型，传入其常量，兼容命令行读取的字符串。
        connection_type = {
            "sta": conn.CONNECTION_WIFI_STA,
            "ap": conn.CONNECTION_WIFI_AP,
            "rndis": conn.CONNECTION_USB_RNDIS,
        }[args.conn]
        try:
            initialized = ep.initialize(conn_type=connection_type, sn=args.sn)
        except Exception as exc:
            raise RuntimeError(
                "建立 SDK 连接失败：{}。确认小车仍开机入网，关闭其他控制程序后重试。".format(exc)
            ) from exc
        require_ok(initialized, "建立 SDK 连接")
        connected = True
        print("[OK] SDK 已连接，机器人 IP：{}".format(ep.ip), flush=True)
        if args.test == "drive-camera" or args.test.startswith(("chassis-", "gimbal-")):
            require_ok(ep.set_robot_mode(mode=robot.FREE), "设置自由模式")
        yield ep
    finally:
        active_error = sys.exc_info()[1]
        cleanup_errors = []
        if connected and (args.test == "drive-camera" or args.test.startswith("chassis-")):
            for label, stop in (
                ("停止底盘", lambda: ep.chassis.drive_speed(x=0, y=0, z=0)),
                ("停止麦轮", lambda: ep.chassis.drive_wheels(w1=0, w2=0, w3=0, w4=0)),
            ):
                try:
                    require_ok(stop(), label)
                except Exception as exc:
                    cleanup_errors.append("{}：{}".format(label, exc))
        if connected and args.test.startswith("gimbal-"):
            try:
                require_ok(ep.gimbal.drive_speed(pitch_speed=0, yaw_speed=0), "停止云台")
            except Exception as exc:
                cleanup_errors.append("停止云台：{}".format(exc))
        try:
            ep.close()
        except Exception as exc:
            cleanup_errors.append("关闭 SDK：{}".format(exc))
        if cleanup_errors:
            message = "；".join(cleanup_errors)
            if active_error is not None:
                print("[清理异常] " + message, file=sys.stderr)
            else:
                raise RuntimeError(message)


def timed_command(send, stop, label):
    print("[执行] " + label, flush=True)
    try:
        require_ok(send(), label)
        time.sleep(0.6)
    finally:
        require_ok(stop(), "停止")
    time.sleep(0.4)


def chassis_distance(ep):
    print("每次平移 0.20 m，旋转 15°。SDK 距离模式的最低平移速度为 0.5 m/s。")
    for label, x, y, z in (
        ("前进", 0.2, 0, 0), ("后退", -0.2, 0, 0),
        ("左移", 0, -0.2, 0), ("右移", 0, 0.2, 0),
        ("旋转 +15°", 0, 0, 15), ("旋转 -15°", 0, 0, -15),
    ):
        wait_action(ep.chassis.move(x=x, y=y, z=z, xy_speed=0.5, z_speed=15), label)
        time.sleep(0.5)


def chassis_speed(ep):
    stop = lambda: ep.chassis.drive_speed(x=0, y=0, z=0)
    for label, x, y, z in (
        ("前进 0.1 m/s", 0.1, 0, 0), ("后退 0.1 m/s", -0.1, 0, 0),
        ("左移 0.1 m/s", 0, -0.1, 0), ("右移 0.1 m/s", 0, 0.1, 0),
        ("旋转 +15°/s", 0, 0, 15), ("旋转 -15°/s", 0, 0, -15),
    ):
        timed_command(
            lambda: ep.chassis.drive_speed(x=x, y=y, z=z, timeout=1.0), stop, label,
        )


def chassis_wheels(ep):
    print("逐轮与差速测试，转速 30 rpm；建议将底盘稳固架起，观察四轮。")
    stop = lambda: ep.chassis.drive_wheels(w1=0, w2=0, w3=0, w4=0)
    for label, wheels in (
        ("右前轮", (30, 0, 0, 0)), ("左前轮", (0, 30, 0, 0)),
        ("左后轮", (0, 0, 30, 0)), ("右后轮", (0, 0, 0, 30)),
        ("四轮同速", (30, 30, 30, 30)),
        ("左右轮差速", (30, 15, 15, 30)),
    ):
        timed_command(
            lambda: ep.chassis.drive_wheels(
                w1=wheels[0], w2=wheels[1], w3=wheels[2], w4=wheels[3], timeout=1.0,
            ), stop, label,
        )


def gimbal_angle(ep):
    for label, pitch, yaw in (
        ("云台回到 0°", 0, 0), ("云台位置 pitch=10°, yaw=20°", 10, 20),
        ("云台位置 pitch=-10°, yaw=-20°", -10, -20), ("云台回到 0°", 0, 0),
    ):
        wait_action(ep.gimbal.moveto(
            pitch=pitch, yaw=yaw, pitch_speed=20, yaw_speed=20,
        ), label)
        time.sleep(0.5)
    wait_action(ep.gimbal.move(pitch=0, yaw=10, yaw_speed=20), "云台相对转动 +10°")
    wait_action(ep.gimbal.move(pitch=0, yaw=-10, yaw_speed=20), "云台相对转动 -10°")


def gimbal_speed(ep):
    stop = lambda: ep.gimbal.drive_speed(pitch_speed=0, yaw_speed=0)
    for label, pitch_speed, yaw_speed in (
        ("云台 yaw +10°/s", 0, 10), ("云台 yaw -10°/s", 0, -10),
        ("云台 pitch +10°/s", 10, 0), ("云台 pitch -10°/s", -10, 0),
    ):
        timed_command(
            lambda: ep.gimbal.drive_speed(pitch_speed=pitch_speed, yaw_speed=yaw_speed),
            stop, label,
        )


def gimbal_power(ep):
    try:
        print("[执行] 云台休眠 2 秒", flush=True)
        require_ok(ep.gimbal.suspend(), "发送云台休眠指令")
        time.sleep(2)
    finally:
        require_ok(ep.gimbal.resume(), "发送云台恢复指令")
        print("[执行] 已发送云台恢复指令", flush=True)
        time.sleep(2)


def camera_preview(ep, seconds):
    import cv2

    camera = ep.camera
    frames = 0
    last_frame_at = time.monotonic()
    try:
        require_ok(camera.start_video_stream(display=False, resolution="360p"), "启动视频流")
        print("视频预览：按 Q / Esc 或关闭窗口退出。", flush=True)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                frame = camera.read_cv2_image(strategy="newest", timeout=1)
            except queue.Empty:
                frame = None
            if frame is None:
                if time.monotonic() - last_frame_at >= 5:
                    raise RuntimeError("连续 5 秒未取得图像，请检查视频流连接或解码器。")
                continue
            last_frame_at = time.monotonic()
            cv2.imshow("EP Camera", frame)
            if frames == 0:
                print("[OK] 收到图像：{} x {}".format(frame.shape[1], frame.shape[0]))
            frames += 1
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty("EP Camera", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        try:
            require_ok(camera.stop_video_stream(), "停止视频流")
        finally:
            cv2.destroyAllWindows()
    if frames == 0:
        raise RuntimeError("没有收到有效视频帧。")
    print("[OK] 视频读取结束，共 {} 帧。".format(frames))


class CameraKeys:
    """读取 Windows 画面窗口中的按键状态，不依赖键盘自动重复。"""

    KEY_CODES = {
        "w": 0x57, "s": 0x53, "a": 0x41, "d": 0x44,
        "j": 0x4A, "l": 0x4C, "space": 0x20,
        "q": 0x51, "escape": 0x1B,
    }

    def __init__(self, window_name):
        if sys.platform != "win32":
            raise RuntimeError("视频键盘控制目前支持 Windows。")
        import ctypes
        from ctypes import wintypes

        self.window_name = window_name
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.user32.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        self.user32.FindWindowW.restype = wintypes.HWND
        self.user32.GetForegroundWindow.argtypes = ()
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.GetAsyncKeyState.argtypes = (ctypes.c_int,)
        self.user32.GetAsyncKeyState.restype = ctypes.c_short

    def read(self):
        window = self.user32.FindWindowW(None, self.window_name)
        if not window or self.user32.GetForegroundWindow() != window:
            return set()
        # 组合快捷键不作为驾驶输入。
        if any(self.user32.GetAsyncKeyState(code) & 0x8000
               for code in (0x10, 0x11, 0x12, 0x5B, 0x5C)):
            return set()
        return {key for key, code in self.KEY_CODES.items()
                if self.user32.GetAsyncKeyState(code) & 0x8000}


def camera_drive_velocity(keys, video_ready):
    """无按键、无新鲜画面或按住空格时，目标速度均为零。"""
    if not video_ready or "space" in keys:
        return (0.0, 0.0, 0.0)
    return (
        0.1 * (("w" in keys) - ("s" in keys)),
        0.1 * (("d" in keys) - ("a" in keys)),
        15.0 * (("l" in keys) - ("j" in keys)),
    )


def drive_camera(ep, seconds):
    """基于 SDK 底盘速度与视频示例，在同一连接中边看边控制。"""
    import cv2

    window_name = "EP Camera + Drive"
    keyboard = CameraKeys(window_name)
    camera = ep.camera
    chassis = ep.chassis
    frames = 0
    last_frame = None
    started_at = time.monotonic()
    last_frame_at = started_at
    last_sent_at = float("-inf")
    previous_velocity = (0.0, 0.0, 0.0)
    try:
        require_ok(chassis.drive_speed(x=0, y=0, z=0), "停止底盘")
        require_ok(camera.start_video_stream(display=False, resolution="360p"), "启动视频流")
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        print(
            "先点击视频画面，再按住 W/S 前后、A/D 横移、J/L 左右转；"
            "松键停止，空格停止，Q/Esc 退出。", flush=True,
        )
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            # 短时间读取，保证画面卡顿时仍能处理松键和退出。
            try:
                frame = camera.read_cv2_image(strategy="newest", timeout=0.05)
            except queue.Empty:
                frame = None
            now = time.monotonic()
            if frame is not None:
                last_frame = frame
                last_frame_at = now
                if frames == 0:
                    print("[OK] 收到图像：{} x {}".format(frame.shape[1], frame.shape[0]))
                frames += 1

            event_key = cv2.waitKey(1) & 0xFF
            keys = keyboard.read()
            if event_key in (ord("q"), ord("Q"), 27) or keys & {"q", "escape"}:
                break
            try:
                visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                break
            if visible < 1:
                break
            # 不允许在首帧到达前或画面停滞时持续驾驶。
            video_ready = frames > 0 and now - last_frame_at <= 0.25
            if event_key == 32:
                keys.add("space")
            velocity = camera_drive_velocity(keys, video_ready)
            if velocity != previous_velocity or now - last_sent_at >= 0.1:
                require_ok(chassis.drive_speed(
                    x=velocity[0], y=velocity[1], z=velocity[2], timeout=0.3,
                ), "更新底盘速度")
                previous_velocity = velocity
                last_sent_at = now
            if now - last_frame_at >= 5:
                raise RuntimeError("连续 5 秒未取得图像，已请求停止底盘。")

            if last_frame is not None:
                display = last_frame.copy()
                cv2.rectangle(display, (0, 0), (display.shape[1], 79), (0, 0, 0), -1)
                for row, text in enumerate((
                    "W/S: Forward/Back  A/D: Strafe  J/L: Turn",
                    "Release: Stop  SPACE: Stop  Q/ESC: Exit",
                    "x={:.2f} m/s  y={:.2f} m/s  z={:.0f} deg/s{}".format(
                        *velocity, "" if video_ready else "  NO VIDEO - STOPPED",
                    ),
                )):
                    cv2.putText(display, text, (8, 21 + row * 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
                cv2.imshow(window_name, display)
    finally:
        try:
            require_ok(chassis.drive_speed(x=0, y=0, z=0), "停止底盘")
        finally:
            try:
                require_ok(camera.stop_video_stream(), "停止视频流")
            finally:
                cv2.destroyAllWindows()
    if frames == 0:
        raise RuntimeError("没有收到有效视频帧。")
    print("[OK] 视频驾驶结束，共 {} 帧，已请求停止底盘。".format(frames))


def ipv4(value):
    try:
        return str(ipaddress.IPv4Address(value))
    except ipaddress.AddressValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", choices=TESTS, default="check", help="默认 check 只检查环境")
    parser.add_argument("--conn", choices=("sta", "ap", "rndis"), default="sta")
    parser.add_argument("--local-ip", type=ipv4, help="电脑连接小车所用网卡的 IPv4")
    parser.add_argument("--robot-ip", type=ipv4, help="小车 IPv4，可跳过 STA 自动搜索")
    parser.add_argument("--sn", help="多台 EP 时指定目标序列号；勿同时指定 --robot-ip")
    parser.add_argument("--seconds", type=int, default=None,
                        help="视频运行秒数，1～120；camera 默认 20，drive-camera 默认 120")
    args = parser.parse_args(argv)
    if args.seconds is None:
        args.seconds = 120 if args.test == "drive-camera" else 20
    if not 1 <= args.seconds <= 120:
        parser.error("--seconds 必须在 1～120 之间")
    if args.sn and args.robot_ip:
        parser.error("--sn 与 --robot-ip 请只选择一个")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.test == "check":
            check_environment()
            return 0
        with robot_session(args) as ep:
            if args.test == "connect":
                version = ep.get_version()
                require_ok(version, "查询机器人固件版本")
                print("[OK] 机器人固件版本：{}".format(version))
            elif args.test == "camera":
                camera_preview(ep, args.seconds)
            elif args.test == "drive-camera":
                drive_camera(ep, args.seconds)
            else:
                {
                    "chassis-distance": chassis_distance,
                    "chassis-speed": chassis_speed,
                    "chassis-wheels": chassis_wheels,
                    "gimbal-angle": gimbal_angle,
                    "gimbal-speed": gimbal_speed,
                    "gimbal-power": gimbal_power,
                }[args.test](ep)
        print("[OK] 本项指令执行完毕，SDK 已关闭；实物效果请现场核对。")
        return 0
    except KeyboardInterrupt:
        print("\n[中断] 已执行退出清理。", file=sys.stderr)
        return 130
    except Exception as exc:
        print("[FAIL] {}".format(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    # PowerShell 管道按 UTF-8 读取输出，避免旧 Python 的中文输出变成乱码。
    for output in (sys.stdout, sys.stderr):
        if hasattr(output, "reconfigure"):
            output.reconfigure(encoding="utf-8")
    sys.exit(main())
