"""Main live entry: forward-view continuous tracking with automatic recovery."""
import argparse
import csv
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

# The YOLO Python and the installed EP SDK both use Python 3.8 on this PC.
# Reuse SDK-only dependencies while keeping this interpreter's packages first.
SDK_DEPENDENCIES = (Path(__file__).resolve().parents[3] / 'projectenvironment'
                    / 'Python389' / 'Lib' / 'site-packages')
if SDK_DEPENDENCIES.is_dir() and str(SDK_DEPENDENCIES) not in sys.path:
    sys.path.append(str(SDK_DEPENDENCIES))

import cv2
from continuous_follow import ContinuousFollower
from curve_tracking import CurveTracker
from lane_follow_vision import LaneDetector
from live_lane_preview import Telemetry
from auto_pitch import MotionMonitor
from experimental_drive import base, Keyboard
from target_engage import (
    AsyncTargetDetector,
    DEFAULT_TARGET_MODEL,
    StubTargetDetector,
    TargetEngageController,
    YoloTargetDetector,
    target_cn_name,
    target_weight,
)
from track_state import wrap

WINDOW = 'EP continuous follow - click here'


def send_gimbal_speed(gimbal, pitch, yaw):
    # This local SDK's async speed call returns None on a successful local
    # send. Validate connection readiness before accepting that return value.
    client = gimbal._client
    connection = client._conn if client is not None else None
    if (client is None or not client._running or connection is None or
            not connection._sock):
        raise RuntimeError('云台连接未就绪')
    return gimbal.drive_speed(pitch_speed=pitch, yaw_speed=yaw)


class AsyncBlasterFirer:
    """Trigger single EP infrared pulses without stalling the main control loop."""

    def __init__(self, ep_blaster, ir_fire_type):
        self._blaster = ep_blaster
        self._ir_fire_type = ir_fire_type
        self._lock = threading.Lock()
        self._busy = False

    def fire_once(self):
        with self._lock:
            if self._busy:
                return 'BUSY'
            self._busy = True

        def _worker():
            try:
                ack = self._blaster.fire(fire_type=self._ir_fire_type, times=1)
                print('[红外回包] 单发红外发射 {}'.format(
                    '成功 (ACK=True)' if ack else '未确认 (ACK={})'.format(ack)),
                    flush=True)
            except Exception as exc:
                print('[红外异常] 单发红外发射失败: {}'.format(exc),
                      file=sys.stderr, flush=True)
            finally:
                with self._lock:
                    self._busy = False

        threading.Thread(target=_worker, name='blaster-ir-fire', daemon=True).start()
        return 'DISPATCHED'


def _blank_target_result(frame):
    """Lightweight placeholder LaneResult while gimbal is raised on a target."""
    return SimpleNamespace(
        overlay=frame,
        valid=False,
        error=None,
        reason='target engage mode',
        boundary_rows=0,
        boundary_bend=0,
        boundary_bend_strength=0.0,
        straight_boundary_confidence=0.0,
        straight_boundary_side=0,
        sharp_turn=False,
        junction=False,
        junction_left_tip=None,
        finish_bay_seen=False,
        finish_bay_both_outer=False,
        finish_bay_error=None,
        finish_bay_heading=0.0,
        finish_end_wall_y=None,
        finish_bay_near_y=None,
        finish_bay_left_blocked=False,
        finish_bay_right_blocked=False,
        finish_end_wall_slope=None,
        black_line_seen=False,
        black_line_y=None,
        black_line_span=None,
        corner_hint=0,
        search_hint=0,
        front_blocked=False,
        forward_open=False,
        route='normal',
        confidence=0.0,
        heading=0.0,
        curvature=0.0,
        centers=(),
        path_points=(),
    )


class StopFeedback:
    """Cross-check encoder standstill with measured position and heading."""
    def __init__(self):
        self.history = deque(maxlen=16)
        self.last_sample = None

    def update(self, now, odometry, motion):
        wheels, gyro, esc_age, imu_age = motion.diagnostic_sample(now)
        if (odometry is None or esc_age is None or imu_age is None or
                not 0 <= esc_age <= .3 or not 0 <= imu_age <= .3 or gyro is None or
                abs(gyro) > 2 or any(v is None or abs(v) > 15 for v in wheels)):
            self.history.clear()
            return False
        # Polling one pushed sample repeatedly must not count as new feedback.
        sample_time = now-esc_age
        if self.last_sample is None or sample_time > self.last_sample+1e-4:
            self.last_sample = sample_time
            self.history.append((now, odometry))
        recent = [(t, p) for t, p in self.history if now-t <= .5]
        if len(recent) < 4 or recent[-1][0]-recent[0][0] < .25:
            return False
        origin = recent[0][1]
        return all(abs(p[0]-origin[0]) <= .004 and abs(p[1]-origin[1]) <= .004 and
                   abs(wrap(p[2]-origin[2])) <= .5 for _, p in recent)


class RoutePolicy:
    def __init__(self):
        self.mode, self.seen, self.clear = 'start_left', False, 0

    def finish_right(self):
        self.mode, self.seen, self.clear = 'finish_right', False, 0

    def complete_start_left(self):
        if self.mode == 'start_left':
            self.mode, self.seen, self.clear = 'straight_left', False, 0

    def observe(self, result):
        if self.mode == 'straight_left':
            return
        if result.junction and result.error is not None:
            self.seen, self.clear = True, 0
        elif self.seen and result.valid:
            self.clear += 1
            if self.clear >= 5:
                self.mode, self.seen, self.clear = 'straight_left', False, 0
        elif not result.valid:
            self.clear = 0


class VisionWorker(threading.Thread):
    """Capture and recognize continuously; control consumes only the newest result."""
    def __init__(self, camera, telemetry, stop_event):
        super().__init__(name='track-vision', daemon=True)
        self.camera, self.telemetry, self.stop_event = camera, telemetry, stop_event
        self.detector, self.route = LaneDetector(stable_frames=3), RoutePolicy()
        self.lock = threading.Lock()
        self.latest = None
        self.sequence = 0
        self.error = None
        self.tracking = False
        self.searching = False
        self.search_reset_pending = False
        self.finish_requested = False
        self.start_left_done_pending = False
        self.scan_black_line = True
        self.target_engage_active = False
        self.lane_reset_pending = False

    def context(self, tracking, finish=False, searching=False,
                start_left_done=False, scan_black_line=True,
                target_engage_active=False):
        with self.lock:
            self.tracking = tracking
            if searching and not self.searching:
                self.search_reset_pending = True
            self.searching = searching
            self.finish_requested |= finish
            self.start_left_done_pending |= start_left_done
            self.scan_black_line = bool(scan_black_line)
            if self.target_engage_active and not target_engage_active:
                self.lane_reset_pending = True
            self.target_engage_active = bool(target_engage_active)

    def snapshot(self):
        with self.lock:
            return self.sequence, self.latest

    def run(self):
        try:
            while not self.stop_event.is_set():
                try:
                    frame = self.camera.read_cv2_image(strategy='newest', timeout=.05)
                except queue.Empty:
                    continue
                captured = time.monotonic()
                with self.lock:
                    tracking, finish = self.tracking, self.finish_requested
                    self.finish_requested = False
                    reset_search_trial = self.search_reset_pending
                    self.search_reset_pending = False
                    start_left_done = self.start_left_done_pending
                    self.start_left_done_pending = False
                    scan_black_line = self.scan_black_line
                    target_engage_active = self.target_engage_active
                    lane_reset = self.lane_reset_pending
                    self.lane_reset_pending = False
                if reset_search_trial:
                    self.detector.begin_single_boundary_trial()
                if start_left_done:
                    self.route.complete_start_left()
                if finish:
                    self.route.finish_right()
                    self.detector.reset()
                if lane_reset:
                    self.detector.reset(preserve_lane_widths=True)
                if target_engage_active:
                    # While the gimbal is raised to inspect/shoot a target,
                    # skip lane recognition and route updates so background
                    # objects never pollute track/junction memory.
                    result = _blank_target_result(frame)
                else:
                    sample = self.telemetry.pose_sample(captured)
                    pose = sample[1] if sample is not None else None
                    self.detector.set_view(pose, yaw_tolerance=8 if tracking else 1.5,
                                           pitch_tolerance=1.2 if tracking else .8)
                    result = self.detector.analyze(
                        frame, route_policy=self.route.mode,
                        detect_black=scan_black_line)
                    if tracking:
                        self.route.observe(result)
                packet = (captured, time.monotonic(), frame, result, self.route.mode)
                with self.lock:
                    self.sequence += 1
                    self.latest = packet
        except Exception as exc:
            self.error = exc


class AsyncRecorder(threading.Thread):
    """Bounded, lossy recording queue; disk stalls cannot block motion control."""
    def __init__(self, folder, header):
        super().__init__(name='track-recorder', daemon=True)
        self.folder, self.header = folder, header
        self.queue = queue.Queue(maxsize=8)
        self.closed = threading.Event()
        self.error = None
        self.dropped = 0

    def submit(self, frame, row, stamp):
        if self.error is not None:
            return
        try:
            self.queue.put_nowait((frame, row, stamp))
        except queue.Full:
            self.dropped += 1

    def run(self):
        writer = None
        last_record = last_flush = float('-inf')
        try:
            with (self.folder/'states.csv').open('w', newline='', encoding='utf-8') as stream:
                log = csv.writer(stream)
                log.writerow(self.header)
                while not self.closed.is_set() or not self.queue.empty():
                    try:
                        frame, row, stamp = self.queue.get(timeout=.05)
                    except queue.Empty:
                        continue
                    if writer is None:
                        writer = cv2.VideoWriter(str(self.folder/'track.avi'),
                            cv2.VideoWriter_fourcc(*'MJPG'), 10, (frame.shape[1], frame.shape[0]))
                        if not writer.isOpened():
                            raise RuntimeError('无法创建录像')
                    if stamp-last_record >= .1:
                        writer.write(frame)
                        last_record = stamp
                    log.writerow(row)
                    if stamp-last_flush >= .5:
                        stream.flush()
                        last_flush = stamp
        except Exception as exc:
            self.error = exc
        finally:
            if writer is not None:
                writer.release()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drive', action='store_true', help='R starts live robot motion')
    parser.add_argument('--check', action='store_true',
                        help='Check SDK dependencies without connecting to or moving EP')
    parser.add_argument('--robot-ip', type=base.ipv4)
    parser.add_argument('--local-ip', type=base.ipv4)
    parser.add_argument('--speed', type=float, default=.30, help='cruise speed .03 to 1.50 m/s')
    parser.add_argument('--pitch', type=float, default=-16., help='initial pitch -25 to -5 degrees')
    parser.add_argument('--turn-sign', type=int, choices=(-1, 1), default=1)
    parser.add_argument('--tracking-mode', choices=('image', 'ground', 'legacy'), default='image',
                        help='image curve servo (default), calibrated ground pursuit, or previous controller')
    parser.add_argument('--ground-calibration', type=Path,
                        help='Measured image-to-ground JSON; required for ground tracking')
    parser.add_argument('--lookahead', type=float, default=.25,
                        help='Ground pursuit lookahead in metres, .10 to .80 (default: .25)')
    parser.add_argument('--black-line-hold', type=float, default=3.0,
                        help='Seconds to hold stationary at each black stop line; 0 disables (default: 3.0)')
    parser.add_argument('--max-black-line-stops', type=int, default=5,
                        help='Maximum outbound black-line stops per lap (default: 5; return leg skips black lines)')
    parser.add_argument('--black-line-mode', choices=('auto', 'dwell', 'target'), default='auto',
                        help='Action at black line: auto (target if model exists else dwell), target, or dwell')
    parser.add_argument('--target-model', type=Path, default=DEFAULT_TARGET_MODEL,
                        help='Path to trained YOLO target weights (default: task04/models/best.pt)')
    parser.add_argument('--yolo-python', type=Path, default=None,
                        help='Optional Python executable with torch+ultralytics for GPU inference worker')
    parser.add_argument('--target-device', default='auto',
                        help='YOLO inference device: auto (CUDA if available), cuda:0, or cpu')
    parser.add_argument('--target-conf', type=float, default=0.45,
                        help='Target detection confidence threshold (default: 0.45)')
    parser.add_argument('--aim-tolerance', type=float, default=12.0,
                        help='Bullseye lock tolerance per axis in pixels at 720p (default: 12)')
    parser.add_argument('--aim-offset-x', type=float, default=0.0,
                        help='Horizontal aim calibration offset in pixels (default: 0)')
    parser.add_argument('--aim-offset-y', type=float, default=0.0,
                        help='Vertical aim calibration offset in pixels (positive aims lower, default: 0)')
    parser.add_argument('--dry-fire', action='store_true',
                        help='Recognize, print, select and lock targets without firing actual IR pulses')
    args = parser.parse_args(argv)
    if not .03 <= args.speed <= 1.5 or not -25 <= args.pitch <= -5:
        parser.error('speed must be .03 to 1.50; pitch must be -25 to -5')
    if not .10 <= args.lookahead <= .80:
        parser.error('lookahead must be .10 to .80 metres')
    if args.black_line_hold < 0. or args.black_line_hold > 30.:
        parser.error('black-line-hold must be 0 to 30 seconds')
    if not .05 <= args.target_conf <= .95:
        parser.error('target-conf must be .05 to .95')
    if args.aim_tolerance < 2.0 or args.aim_tolerance > 120.0:
        parser.error('aim-tolerance must be 2 to 120 pixels')
    if args.tracking_mode == 'ground' and args.ground_calibration is None:
        parser.error('ground tracking requires --ground-calibration with measured calibration')
    return args


def _resolve_black_line_mode(args):
    mode = getattr(args, 'black_line_mode', 'auto')
    model_path = getattr(args, 'target_model', None)
    if mode == 'auto':
        return 'target' if (model_path is not None and Path(model_path).is_file()) else 'dwell'
    return mode


def run(args):
    from robomaster import blaster, config, conn, robot
    # Some installed 0.1.1.68 builds reference this alias from client.py even
    # though config.py exposes the same UDP/TCP setting as DEFAULT_PROTO_TYPE.
    if (not hasattr(config, 'DEFAULT_CONN_PROTO') and
            hasattr(config, 'DEFAULT_PROTO_TYPE')):
        config.DEFAULT_CONN_PROTO = config.DEFAULT_PROTO_TYPE
    effective_bl_mode = _resolve_black_line_mode(args)
    if getattr(args, 'check', False):
        import netifaces
        import netaddr
        import libmedia_codec
        libmedia_codec.H264Decoder()
        libmedia_codec.OpusDecoder()
        print('Python: {}'.format(sys.executable), flush=True)
        print('SDK: {}'.format(robot.__file__), flush=True)
        print('netifaces: {}'.format(netifaces.__file__), flush=True)
        print('OpenCV, SDK, netifaces, netaddr and decoders OK. No robot connected.', flush=True)
        if effective_bl_mode == 'target':
            model_path = getattr(args, 'target_model', DEFAULT_TARGET_MODEL)
            print('[标靶自检] 正在加载模型: {}'.format(model_path), flush=True)
            det = YoloTargetDetector(
                model_path=str(model_path),
                device=getattr(args, 'target_device', 'auto'),
                conf=getattr(args, 'target_conf', 0.45),
                python_exe=(str(args.yolo_python) if getattr(args, 'yolo_python', None) else None),
            )
            try:
                print('[标靶自检] 后端: {} | 预热: {:.0f} ms | 类别: {}'.format(
                    det.backend_info, det.warmup_ms, det.model_names), flush=True)
            finally:
                det.close()
        return
    config.LOCAL_IP_STR, config.ROBOT_IP_STR = args.local_ip, args.robot_ip
    if not config.ROBOT_IP_STR:
        config.ROBOT_IP_STR = conn.scan_robot_ip(timeout=3)
        if not config.ROBOT_IP_STR:
            raise RuntimeError('未找到小车，请使用 --robot-ip')
    tracking_mode = getattr(args, 'tracking_mode', 'image')
    tracker = (None if tracking_mode == 'legacy' else CurveTracker(
        tracking_mode, getattr(args, 'ground_calibration', None), getattr(args, 'lookahead', .25)))
    follow_pitch = tracker.ground.pitch if tracking_mode == 'ground' else args.pitch
    folder = Path('C:/Users/Administrator/EP_track_recordings') / (
        'continuous_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True, exist_ok=False)
    telemetry, motion, stopped = Telemetry(), MotionMonitor(), StopFeedback()
    ep = robot.Robot()
    targets, stop_event = base.MotionTargets(), threading.Event()
    senders, subscriptions = [], []
    connected = video_started = False
    vision = recorder = None
    target_detector = None
    target_engage = None
    try:
        if effective_bl_mode == 'target':
            model_path = getattr(args, 'target_model', DEFAULT_TARGET_MODEL)
            if model_path is not None and Path(model_path).is_file():
                print('[标靶模型] 正在加载并预热 {} ...'.format(model_path), flush=True)
                raw_detector = YoloTargetDetector(
                    model_path=str(model_path),
                    device=getattr(args, 'target_device', 'auto'),
                    conf=getattr(args, 'target_conf', 0.45),
                    python_exe=(str(args.yolo_python) if getattr(args, 'yolo_python', None) else None),
                )
                target_detector = AsyncTargetDetector(raw_detector)
                print('[标靶模型] 就绪 | 后端: {} | 预热: {:.0f} ms | 类别: {}'.format(
                    target_detector.backend_info, target_detector.warmup_ms,
                    target_detector.model_names), flush=True)
            else:
                print('[标靶模型警告] 未找到权重 {}，将回退为黑线静停 {:.1f}s。'.format(
                    model_path, getattr(args, 'black_line_hold', 3.0)), flush=True)
                target_detector = StubTargetDetector(str(model_path) if model_path else None)
            target_engage = TargetEngageController(
                detector=target_detector,
                fire_fn=None,
                fallback_hold_s=getattr(args, 'black_line_hold', 3.0),
                aim_tolerance_px=getattr(args, 'aim_tolerance', 12.0),
                aim_offset_x_px=getattr(args, 'aim_offset_x', 0.0),
                aim_offset_y_px=getattr(args, 'aim_offset_y', 0.0),
                total_stops=getattr(args, 'max_black_line_stops', 5),
                max_shots=3,
                dry_fire=getattr(args, 'dry_fire', False),
            )
        follower = ContinuousFollower(
            args.speed, follow_pitch, args.turn_sign, tracker,
            black_line_hold_s=getattr(args, 'black_line_hold', 3.0),
            black_line_action=target_engage,
            max_black_line_stops=getattr(args, 'max_black_line_stops', 5))
        base.check_result(ep.initialize(conn_type=conn.CONNECTION_WIFI_STA), '连接小车')
        connected = True
        if args.drive:
            base.check_result(ep.set_robot_mode(mode=robot.CHASSIS_LEAD), '云台跟随底盘模式')
            if ep.get_robot_mode() != robot.CHASSIS_LEAD:
                raise RuntimeError('无法确认机器人模式')
            base.fix_chassis_push_result(ep.chassis)
            if target_engage is not None:
                firer = AsyncBlasterFirer(ep.blaster, blaster.INFRARED_FIRE)
                target_engage.fire_fn = firer.fire_once
                try:
                    ver = ep.blaster.get_version()
                    print('[发射器] 红外发射模块就绪 (version={}) | 模式: {}'.format(
                        ver, '模拟射击(--dry-fire)' if target_engage.dry_fire else '实弹红外射击(上限3发)'),
                        flush=True)
                except Exception as exc:
                    print('[发射器警告] 无法查询发射器版本 ({})，将在射击时直接尝试触发。'.format(exc),
                          flush=True)
        for label, subscribe, unsubscribe, callback in (
            ('云台', ep.gimbal.sub_angle, ep.gimbal.unsub_angle, telemetry.update_pose),
            ('位移', ep.chassis.sub_position, ep.chassis.unsub_position, telemetry.update_position),
            ('航向', ep.chassis.sub_attitude, ep.chassis.unsub_attitude, telemetry.update_attitude),
            ('轮速', ep.chassis.sub_esc, ep.chassis.unsub_esc, motion.esc),
            ('IMU', ep.chassis.sub_imu, ep.chassis.unsub_imu, motion.imu)):
            options = {'freq': 20, 'callback': callback}
            if label == '位移':
                options['cs'] = 1
            base.check_result(subscribe(**options), label+'订阅')
            subscriptions.append((label, unsubscribe))
        video_started = True
        base.check_result(ep.camera.start_video_stream(display=False, resolution='720p'), '开启720p视频')
        if args.drive:
            senders = [
                base.SpeedSender('底盘', targets, 0,
                    lambda x, y, z: ep.chassis.drive_speed(x=x, y=y, z=z, timeout=.3), stop_event),
                base.SpeedSender('云台', targets, 1,
                    lambda p, y: send_gimbal_speed(ep.gimbal, p, y), stop_event,
                    allow_none=True)]
            for sender in senders:
                sender.start()
        keyboard = Keyboard(WINDOW)
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        print('[版本] CONTINUOUS FOLLOW v2.3：自适应图像 PID + 大弯曲线跟踪。', flush=True)
        print('[跟踪模式] {}。图像模式未经地面标定，不代表精确执行米制路径。'.format(tracking_mode), flush=True)
        print('[操作] 点击视频窗口，R 开始；F 设定下一分岔右转；空格停止；Q/Esc 退出。', flush=True)
        print('[路线] 起点先左侧；普通分岔直行优先、其次左转；F 后下一分岔选右侧。', flush=True)
        print('[速度] 巡航上限 {:.2f} m/s；双边界确认大弯目标 0.35-0.65 m/s（再受巡航上限和姿态保护限制）；单边/强制恢复仍低速。'.format(args.speed), flush=True)
        print('[记录] {}'.format(folder), flush=True)
        last_image = None
        last_state = None
        r_down = f_down = False
        last_display = None
        last_render_at = float('-inf')
        event = -1
        began = time.monotonic()
        header = ('monotonic_s', 'state', 'reason', 'route', 'lane_valid', 'lane_error',
                  'vision_reason', 'pitch', 'relative_yaw', 'chassis_yaw',
                  'requested_speed', 'requested_turn', 'pitch_speed', 'yaw_speed', 'stationary',
                  'target_pitch', 'pitch_assist', 'boundary_rows', 'vision_age_s',
                  'recognition_ms', 'record_dropped', 'chassis_x_m', 'chassis_y_m',
                  'wheel1_rpm', 'wheel2_rpm', 'wheel3_rpm', 'wheel4_rpm',
                  'imu_gyro_z', 'esc_age_s', 'imu_age_s',
                  'boundary_bend', 'boundary_bend_strength', 'boundary_pan_target_deg',
                  'straight_boundary_confidence', 'straight_boundary_side',
                  'sharp_turn', 'junction')
        recorder = AsyncRecorder(folder, header)
        recorder.start()
        vision = VisionWorker(ep.camera, telemetry, stop_event)
        vision.start()
        consumed_sequence = 0
        mode = 'start_left'
        record_warning = False
        while True:
            for sender in senders:
                if sender.error is not None:
                    raise RuntimeError('{}发送失败：{}'.format(sender.name, sender.error))
            if vision.error is not None:
                raise RuntimeError('视觉线程失败：{}'.format(vision.error))
            if recorder.error is not None and not record_warning:
                print('[记录警告] {}'.format(recorder.error), file=sys.stderr, flush=True)
                record_warning = True
            keys = keyboard.read()
            if event in (ord('q'), ord('Q'), 27) or keys is not None and keys & {'q', 'escape'}:
                break
            now_r = keys is not None and 'r' in keys or event in (ord('r'), ord('R'))
            now_f = keys is not None and 'f' in keys or event in (ord('f'), ord('F'))
            start = now_r and not r_down
            finish = now_f and not f_down
            user_stop = event == 32 or keys is not None and 'space' in keys
            r_down, f_down = now_r, now_f
            start_left_done = follower.start_left_turn_completed
            if start_left_done:
                follower.start_left_turn_completed = False
                if mode == 'start_left':
                    mode = 'straight_left'
            vision.context(follower.state in ('FOLLOW', 'COAST', 'SEARCH', 'JUNCTION_APPROACH', 'FINISH_APPROACH', 'FINISH_ALIGN', 'BLACK_LINE_STOP'), finish,
                           searching=follower.state == 'SEARCH',
                           start_left_done=start_left_done,
                           scan_black_line=follower.black_line_scan_enabled,
                           target_engage_active=(target_engage is not None and
                                                 follower.state == 'BLACK_LINE_STOP' and
                                                 getattr(target_engage.detector, 'ready', False)))
            sequence, packet = vision.snapshot()
            result = frame = None
            recognition_ms = 0.
            if packet is not None:
                last_image = packet[0]
                mode = packet[4]
                if sequence != consumed_sequence:
                    captured, ready, frame, result, mode = packet
                    consumed_sequence = sequence
                    recognition_ms = (ready-captured)*1000
                    last_display = result.overlay
                    if target_engage is not None and follower.state == 'BLACK_LINE_STOP':
                        target_engage.update_frame(frame)
            now = time.monotonic()
            sample = telemetry.pose_sample(now)
            pose = sample[1] if sample is not None else None
            odometry = telemetry.odometry(now)
            stationary = stopped.update(now, odometry, motion)
            if args.drive:
                chassis, gimbal = follower.update(
                    now, pose, odometry, result, last_image, keys is not None,
                    start=start, stop=user_stop, stationary=stationary,
                    route_policy=mode)
            else:
                chassis, gimbal = (0., 0., 0.), (0., 0.)
                follower.reason = 'PREVIEW ONLY - ADD --drive TO ENABLE R'
            targets.update(chassis, gimbal)
            state_key = (follower.state, follower.reason)
            if state_key != last_state:
                print('[{}] {}'.format(follower.state, follower.reason), flush=True)
                if (target_engage is not None and follower.state == 'FINISH_PARKED' and
                        (last_state is None or last_state[0] != 'FINISH_PARKED')):
                    print(target_engage.format_summary(), flush=True)
                last_state = state_key
            if frame is not None:
                wheels, gyro_z, esc_age, imu_age = motion.diagnostic_sample(now)
                recorder.submit(frame, (round(now, 3), follower.state, follower.reason, mode,
                    result.valid, result.error, result.reason, pose[0] if pose else '',
                    pose[1] if pose else '', odometry[2] if odometry else '',
                    chassis[0], chassis[2], *gimbal, stationary,
                    follower.pitch, follower.pitch_status, result.boundary_rows,
                    now-last_image, recognition_ms, recorder.dropped,
                    *(odometry[:2] if odometry is not None else ('', '')),
                    *wheels, gyro_z, esc_age, imu_age, result.boundary_bend,
                    result.boundary_bend_strength, follower.boundary_pan.target,
                    result.straight_boundary_confidence,
                    result.straight_boundary_side, result.sharp_turn,
                    result.junction), now)
            if last_display is not None and (frame is not None or now-last_render_at >= .05):
                last_render_at = now
                display = last_display.copy()
                cv2.rectangle(display, (0, 0), (display.shape[1], 175), (0, 0, 0), -1)
                if tracker is not None and tracker.target_pixel is not None:
                    tx, ty = tracker.target_pixel
                    cv2.drawMarker(display, (round(tx*display.shape[1]), round(ty*display.shape[0])),
                                   (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
                if result is not None and getattr(result, 'junction_left_tip', None) is not None:
                    lx, ly = result.junction_left_tip
                    px, py = round(lx*display.shape[1]), round(ly*display.shape[0])
                    cv2.circle(display, (px, py), 8, (255, 255, 0), 2)
                    cv2.putText(display, 'L-TIP', (px+10, max(180, py-6)),
                                cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 0), 1)
                if result is not None and getattr(result, 'finish_bay_error', None) is not None:
                    fx = round((0.5 + 0.5*result.finish_bay_error)*display.shape[1])
                    fy = round(0.68*display.shape[0])
                    cv2.drawMarker(display, (fx, fy), (0, 255, 0), cv2.MARKER_DIAMOND, 20, 2)
                    cv2.putText(display, 'FINISH BAY', (max(5, fx-40), max(185, fy-14)),
                                cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1)
                if result is not None and getattr(result, 'finish_end_wall_y', None) is not None:
                    wy = round(result.finish_end_wall_y*display.shape[0])
                    cv2.line(display, (0, wy), (display.shape[1]-1, wy), (0, 255, 0), 2)
                if result is not None and getattr(result, 'black_line_seen', False):
                    span = getattr(result, 'black_line_span', None)
                    if span is not None and len(span) == 4:
                        p0 = (round(span[0]*display.shape[1]), round(span[1]*display.shape[0]))
                        p1 = (round(span[2]*display.shape[1]), round(span[3]*display.shape[0]))
                        cv2.line(display, p0, p1, (0, 0, 255), 4)
                        cv2.putText(display, 'BLACK LINE', (max(5, p0[0]), max(185, min(p0[1], p1[1])-10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 2)
                if target_engage is not None and follower.state == 'BLACK_LINE_STOP':
                    h_d, w_d = display.shape[:2]
                    ax_n, ay_n = target_engage.aim_point_norm
                    aim_pt = (round(ax_n * w_d), round(ay_n * h_d))
                    tol_px = round(target_engage.aim_tolerance_px)
                    cv2.drawMarker(display, aim_pt, (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
                    cv2.rectangle(display, (aim_pt[0] - tol_px, aim_pt[1] - tol_px),
                                  (aim_pt[0] + tol_px, aim_pt[1] + tol_px), (0, 220, 255), 1)
                    det = target_engage.latest_detection
                    if det.found and det.bbox is not None:
                        x0, y0, x1, y1 = det.bbox
                        p_tl = (round(x0 * w_d), round(y0 * h_d))
                        p_br = (round(x1 * w_d), round(y1 * h_d))
                        t_pt = (round(det.cx * w_d), round(det.cy * h_d))
                        cv2.rectangle(display, p_tl, p_br, (0, 255, 0), 2)
                        cv2.drawMarker(display, t_pt, (255, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
                        cv2.line(display, aim_pt, t_pt, (0, 255, 255), 1)
                        ex_px = (det.cx - ax_n) * w_d
                        ey_px = (det.cy - ay_n) * h_d
                        tag = '{} W={} {:.2f} ({:+.0f},{:+.0f}px)'.format(
                            det.label or 'TARGET', target_weight(det.label),
                            det.confidence, ex_px, ey_px)
                        cv2.putText(display, tag,
                                    (max(5, p_tl[0]), max(190, p_tl[1] - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 255, 0), 2)
                bend_label = follower.boundary_pan.status
                if (result is not None and
                        result.reason.startswith(('single-boundary curve:',
                                                   'dense-boundary curve:')) and
                        result.boundary_bend in (-1, 1) and
                        result.boundary_bend_strength >= .55):
                    bend_label = 'DENSE BEND '+(
                        'RIGHT' if result.boundary_bend > 0 else 'LEFT')
                elif (result is not None and
                      result.straight_boundary_confidence >= .72):
                    bend_label = 'STRAIGHT EDGE {:.2f} / SIDE {:+d}'.format(
                        result.straight_boundary_confidence,
                        result.straight_boundary_side)
                bl_tag = 'BL {}/{} {}'.format(
                    follower.black_line_stop_count, follower.max_black_line_stops,
                    'SCAN' if follower.black_line_scan_enabled else 'OFF')
                if target_engage is not None:
                    bl_tag += ' | SHOTS {}/{} {}'.format(
                        target_engage.fire_count, target_engage.max_shots, target_engage.phase)
                lines = ('CONTINUOUS v2.3 | '+follower.state+' | '+bl_tag,
                         follower.reason, 'R START | F RIGHT | SPACE STOP | Q EXIT',
                         'SPEED {:.2f} | STRAFE {:+.2f} m/s | YAW {:+.1f} deg/s | {}'.format(
                             chassis[0], chassis[1], chassis[2], mode),
                         'PITCH {:+.1f} | CAMERA YAW {:+.1f}'.format(pose[0], pose[1]) if pose else 'WAITING FOR POSE',
                         'AUTO PITCH {:+.1f} | {}'.format(follower.pitch, follower.pitch_status),
                         tracker.status if tracker is not None else 'LEGACY ERROR / HEADING CONTROL',
                         '{} | PAN {:+.1f} deg'.format(bend_label,
                                                     follower.boundary_pan.target))
                for index, text in enumerate(lines):
                    cv2.putText(display, text, (5, 20+index*21), cv2.FONT_HERSHEY_SIMPLEX,
                                .43, (0, 220, 255) if index == 0 else (230, 230, 230), 1)
                cv2.imshow(WINDOW, display)
            event = cv2.waitKey(10) & 0xff
            if event == 32:
                follower.stop()
                targets.update((0., 0., 0.), (0., 0.))
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if now-(last_image if last_image is not None else began) > 5:
                raise RuntimeError('连续 5 秒没有摄像头图像')
    finally:
        targets.update((0., 0., 0.), (0., 0.))
        stop_event.set()
        if target_detector is not None:
            try:
                target_detector.close()
            except Exception as exc:
                print('[关闭标靶模型] {}'.format(exc), file=sys.stderr)
        if target_engage is not None and target_engage.station_records:
            print(target_engage.format_summary(), flush=True)
        if vision is not None and vision.ident is not None:
            vision.join(timeout=2)
        if recorder is not None:
            recorder.closed.set()
            if recorder.ident is not None:
                recorder.join(timeout=2)
        for sender in senders:
            if sender.ident is not None:
                sender.join(timeout=3)
        if connected and args.drive:
            for label, send in (
                ('底盘', lambda: ep.chassis.drive_speed(x=0, y=0, z=0)),
                ('云台', lambda: ep.gimbal.drive_speed(pitch_speed=0, yaw_speed=0))):
                try:
                    base.check_result(send(), label+'停止', allow_none=(label == '云台'))
                except Exception as exc:
                    print('[停止反馈] {}: {}'.format(label, exc), file=sys.stderr)
        for label, unsubscribe in reversed(subscriptions):
            try:
                unsubscribe()
            except Exception as exc:
                print('[取消订阅] {}: {}'.format(label, exc), file=sys.stderr)
        if video_started:
            try:
                ep.camera.stop_video_stream()
            except Exception as exc:
                print('[关闭视频] {}'.format(exc), file=sys.stderr)
        if connected:
            ep.close()
        cv2.destroyAllWindows()


def main():
    try:
        run(parse_args())
        return 0
    except KeyboardInterrupt:
        print('已请求停止并退出。', file=sys.stderr)
        return 130
    except Exception as exc:
        print('[FAIL] {}'.format(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
