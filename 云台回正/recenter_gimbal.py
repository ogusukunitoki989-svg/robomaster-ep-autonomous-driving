# -*- coding: utf-8 -*-
"""连接 RoboMaster EP 小车，将云台回正后自动断开并退出。"""

import argparse
import ipaddress
import sys
from pathlib import Path

SDK_PATH = Path(__file__).resolve().parent / "sdk"
DEFAULT_ROBOT_IP = "192.168.43.14"


def parse_ipv4(value):
    try:
        return str(ipaddress.IPv4Address(value))
    except ipaddress.AddressValueError as exc:
        raise argparse.ArgumentTypeError(f"无效的 IPv4 地址：{value}") from exc


def load_sdk():
    """加载 RoboMaster SDK（优先使用环境已安装版本，缺失时回退至本地 sdk 目录）。"""
    if SDK_PATH.is_dir() and str(SDK_PATH) not in sys.path:
        sys.path.append(str(SDK_PATH))
    from robomaster import config, conn, robot
    return config, conn, robot


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--conn",
        choices=("sta", "ap", "rndis"),
        default="sta",
        help="连接方式，默认 sta（局域网/热点）",
    )
    parser.add_argument(
        "--robot-ip",
        type=parse_ipv4,
        default=None,
        help=f"指定小车 IP；不指定时先自动搜索，未找到则尝试 {DEFAULT_ROBOT_IP}",
    )
    parser.add_argument(
        "--local-ip",
        type=parse_ipv4,
        default=None,
        help="可选：多网卡时指定本机 Wi-Fi IPv4",
    )
    parser.add_argument(
        "--sn",
        default=None,
        help="可选：多台小车时指定序列号",
    )
    parser.add_argument(
        "--speed",
        type=int,
        default=40,
        help="云台回正速度（度/秒，默认 40）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="等待云台回正完成的超时秒数（默认 15）",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="仅执行离线自检，不连接也不移动小车",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.speed < 1 or args.speed > 360:
        raise SystemExit("--speed 必须在 1~360 之间。")
    if args.timeout <= 0:
        raise SystemExit("--timeout 必须大于 0。")
    if args.sn and args.robot_ip:
        raise SystemExit("--sn 与 --robot-ip 不能同时指定。")

    print(f"Python: {sys.executable}", flush=True)
    config, conn, robot = load_sdk()
    print(f"RoboMaster SDK: {robot.__file__}", flush=True)

    if args.check:
        print("离线自检通过（未连接或移动小车）。", flush=True)
        return 0

    config.LOCAL_IP_STR = args.local_ip
    config.ROBOT_IP_STR = args.robot_ip

    if args.conn == "sta" and not args.robot_ip:
        print("正在搜索同一网络中的 EP 小车...", flush=True)
        discovered_ip = conn.scan_robot_ip(user_sn=args.sn, timeout=2.5)
        if discovered_ip:
            config.ROBOT_IP_STR = discovered_ip
            print(f"已发现小车：{discovered_ip}", flush=True)
        elif not args.sn:
            config.ROBOT_IP_STR = DEFAULT_ROBOT_IP
            print(f"未收到广播，尝试默认地址 {DEFAULT_ROBOT_IP}...", flush=True)
        else:
            raise RuntimeError("未搜索到指定序列号的 EP 小车。")

    # 该版本 SDK 内部使用 `is` 判断连接类型，必须传入 SDK 常量。
    conn_map = {
        "sta": conn.CONNECTION_WIFI_STA,
        "ap": conn.CONNECTION_WIFI_AP,
        "rndis": conn.CONNECTION_USB_RNDIS,
    }
    connection_type = conn_map[args.conn]

    ep = robot.Robot()
    connected = False
    try:
        target_desc = config.ROBOT_IP_STR or args.conn
        print(f"正在连接 EP 小车 ({target_desc})...", flush=True)
        if not ep.initialize(conn_type=connection_type, sn=args.sn):
            raise RuntimeError("连接 EP 小车失败，请检查小车是否开机、是否在同一网络，并关闭其他占用连接的小车程序。")
        connected = True

        if not ep.set_robot_mode(mode=robot.FREE):
            raise RuntimeError("无法切换为自由模式，无法执行云台回正。")

        # 若云台之前处于休眠状态，先恢复再回正。
        ep.gimbal.resume()

        print("正在执行云台回正...", flush=True)
        action = ep.gimbal.recenter(pitch_speed=args.speed, yaw_speed=args.speed)
        if not action.wait_for_completed(timeout=args.timeout):
            raise RuntimeError("等待云台回正超时。")
        if not action.has_succeeded:
            raise RuntimeError(f"云台回正未成功，返回状态：{action.state}")

        print("云台已回正，正在关闭连接...", flush=True)
        return 0
    finally:
        if connected:
            try:
                ep.gimbal.drive_speed(pitch_speed=0, yaw_speed=0)
            except Exception:
                pass
        try:
            ep.close()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已取消。", flush=True)
        raise SystemExit(130)
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
