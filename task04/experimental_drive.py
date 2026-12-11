"""Experimental line-following: preview by default; --drive enables low-speed output.

No obstacle avoidance, sharp-corner maneuver, target handling, or automatic finish recognition is provided.
Must only be tested under direct supervision on an unobstructed track.
"""
import argparse
import csv
import importlib.util
import math
import queue
import sys
import threading
import time
from pathlib import Path
from datetime import datetime

import cv2
from lane_follow_vision import LaneDetector
from live_lane_preview import Telemetry
from auto_pitch import AutoPitch, MotionMonitor
from track_state import MotionWindow, GroundPath, blocked
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'RoboMaster-SDK' / 'examples' / '04_camera' / '06_video_chassis_gimbal.py'
spec = importlib.util.spec_from_file_location('ep_base', str(SOURCE))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
WINDOW = 'EP experimental follow - click here'
ZERO = (0.0, 0.0, 0.0)
MAX_FRAME_AGE = 0.25
MAX_INVALID_FRAMES_BEFORE_SEARCH = 3
BASE_FORWARD_SPEED = 0.30
MAX_CHASSIS_TURN_RATE = 22.0
STEERING_DEADBAND = 0.04
MAX_TURN_ACCEL = 85.0
CHASSIS_STEER_P = 12.0
CHASSIS_STEER_D = 0.3
MAX_FORWARD_ACCEL = 0.55
CANDIDATE_LOCK_MAX_FRAMES = 12
CANDIDATE_LOCK_SECONDS = 1.0
MEMORY_FOLLOW_SPEED = 0.12


def wrap_angle(value):
    return (value + 180.0) % 360.0 - 180.0


def camera_forward(pose):
    """Reject a clearly side-facing camera; the accepted pose becomes reference."""
    return pose is not None and abs((pose[1] + 180) % 360 - 180) <= 20


def view_yaw_direction(result):
    """Choose an initial search side from a reliable visible center offset."""
    if (result is None or getattr(result, 'sharp_turn', False) or
            getattr(result, 'confidence', 0.0) < .6):
        return 0
    error = getattr(result, 'error', None)
    if error is None or not math.isfinite(error) or abs(error) <= .04:
        return 0
    return -1 if error < 0 else 1


class GimbalGuard:
    """Compare fresh chassis-relative pose with the operator-approved starting view."""
    def __init__(self, tolerance=12.0):
        self.reference = None
        self.tolerance = tolerance

    def check(self, pose, calibrate=False):
        if pose is None:
            return False
        if self.reference is None:
            if not calibrate:
                return False
            self.reference = pose[:2]
        pitch, yaw = pose[:2]
        yaw_diff = (yaw - self.reference[1] + 180) % 360 - 180
        return (abs(pitch - self.reference[0]) <= self.tolerance and
                abs(yaw_diff) <= self.tolerance)


class GimbalAssist:
    """Calibrate image-error compensation for the chassis-following gimbal view.

    The live drive loop does not issue independent gimbal actions while moving.
    """
    MAX_PAN_DEG = 3.0
    GIMBAL_FOLLOW_SPEED_DPS = 40
    MAX_TRACKED_ABS_YAW_DEG = 40.0
    # A stable, current three-point lane supports a little extrapolation beyond
    # the stationary calibration. Keep it bounded by the physical search range.
    TRACKED_VIEW_YAW_MARGIN_DEG = 8.0
    TRACKED_VIEW_PITCH_MARGIN_DEG = 2.0
    PAN_FRACTION = 0.45
    MAX_PITCH_OFFSET_DEG = 1.0
    PITCH_STEP_DEG = 0.5
    LOW_CONFIDENCE = 1.0
    LOW_CONFIDENCE_FRAMES = 8
    GOOD_CONFIDENCE = 1.0
    GOOD_CONFIDENCE_FRAMES = 10
    ACTION_TIMEOUT = 2.5

    def __init__(self):
        self.calibration_yaw = None
        self.calibration_pitch = None
        self.calibration_bounds = None
        self.calibration_route = None
        self.calibration_time = None
        self.yaw_gain = None
        self.pitch_center = None
        self.pitch_direction = 0
        self.pitch_offset = 0.0
        self.low_confidence_frames = 0
        self.good_confidence_frames = 0
        self.action = None
        self.action_started = 0.0
        self.action_completed = None
        self.goal_pitch = None
        self.goal_yaw = None
        self.fault = None

    @property
    def busy(self):
        return self.action is not None

    def configure(self, search, now=None):
        self.calibration_yaw = search.start_yaw
        self.calibration_pitch = search.yaw_calibration_pitch
        self.calibration_bounds = search.yaw_calibration_bounds
        self.calibration_route = search.yaw_calibration_route
        self.calibration_time = time.monotonic() if now is None else now
        self.yaw_gain = search.yaw_gain
        self.pitch_center = search.selected_pitch
        self.pitch_direction = search.pitch_direction
        self.pitch_offset = 0.0
        self.low_confidence_frames = 0
        self.good_confidence_frames = 0
        self.action = None
        self.action_completed = None
        self.goal_pitch = None
        self.goal_yaw = None
        self.fault = None

    def _pose_in_calibration_range(self, pose, tracked_lane=False):
        if (pose is None or self.calibration_yaw is None or
                self.calibration_pitch is None or self.calibration_bounds is None or
                self.yaw_gain is None or not math.isfinite(self.yaw_gain)):
            return False
        low, high = self.calibration_bounds
        yaw_margin = self.TRACKED_VIEW_YAW_MARGIN_DEG if tracked_lane else .5
        pitch_margin = self.TRACKED_VIEW_PITCH_MARGIN_DEG if tracked_lane else .8
        zero_offset = wrap_angle(-self.calibration_yaw)
        offset = wrap_angle(pose[1]-self.calibration_yaw)
        return (abs(wrap_angle(pose[1])) <= self.MAX_TRACKED_ABS_YAW_DEG and
                abs(pose[0]-self.calibration_pitch) <= pitch_margin and
                low-.2 <= zero_offset <= high+.2 and
                low-yaw_margin <= offset <= high+yaw_margin)

    def body_error(self, image_error, pose, tracked_lane=False):
        if (image_error is None or pose is None or self.yaw_gain is None or
                self.calibration_yaw is None or self.calibration_pitch is None or
                self.calibration_bounds is None or
                not all(math.isfinite(v) for v in (image_error, pose[0], pose[1], self.yaw_gain))):
            return image_error
        if not self._pose_in_calibration_range(pose, tracked_lane):
            return image_error if abs(wrap_angle(pose[1])) <= 1.5 else None
        # yaw is relative to the chassis; zero must correspond to the
        # physically verified forward-facing camera installation.
        corrected = image_error - self.yaw_gain * wrap_angle(pose[1])
        return max(-1.0, min(1.0, corrected))

    def can_steer_from_pose(self, pose, tracked_lane=False):
        if pose is None or not all(math.isfinite(v) for v in pose[:2]):
            return False
        yaw = wrap_angle(pose[1])
        if abs(yaw) <= 1.5:
            return True
        if self.yaw_gain is None:
            return abs(yaw) <= 1.5
        if (self.calibration_yaw is None or self.calibration_pitch is None or
                self.calibration_bounds is None or not math.isfinite(self.yaw_gain)):
            return False
        return self._pose_in_calibration_range(pose, tracked_lane)

    def can_reuse_view(self, pose):
        """Only reuse a measured yaw mapping close to its calibrated pose."""
        return (pose is not None and self.calibration_yaw is not None and
                self.yaw_gain is not None and self.calibration_pitch is not None and
                all(math.isfinite(v) for v in (pose[0], pose[1], self.yaw_gain)) and
                abs(pose[0]-self.calibration_pitch) <= 0.5 and
                abs(wrap_angle(pose[1]-self.calibration_yaw)) <= 0.5)

    def reusable_calibration(self, now=None):
        """Return only a range actually measured for one pitch and route."""
        if (self.calibration_yaw is None or self.calibration_pitch is None or
                self.yaw_gain is None or self.calibration_bounds is None or
                self.calibration_route is None or getattr(self, 'calibration_time', None) is None):
            return None
        now = time.monotonic() if now is None else now
        if not 0 <= now-self.calibration_time <= 10.0:
            return None
        low, high = self.calibration_bounds
        if (not all(math.isfinite(v) for v in
                    (self.calibration_yaw, self.calibration_pitch, self.yaw_gain, low, high)) or
                not .002 <= abs(self.yaw_gain) <= .15 or low > high or
                not low-.2 <= wrap_angle(-self.calibration_yaw) <= high+.2):
            return None
        return (self.calibration_yaw, self.calibration_pitch, self.yaw_gain,
                low, high, self.calibration_route, self.calibration_time)

    def update(self, now, pose, pose_time, result, move):
        """Service one relative gimbal action and track the visible lane center."""
        if self.fault is not None:
            return self.fault
        if self.action is not None:
            if now - self.action_started > self.ACTION_TIMEOUT:
                self.fault = 'GIMBAL PAN ACTION TIMEOUT; STOP AND CHECK GIMBAL'
                return self.fault
            if not self.action.is_completed:
                return None
            if not self.action.has_succeeded:
                self.fault = 'GIMBAL PAN ACTION FAILED; STOP AND CHECK GIMBAL'
                return self.fault
            if self.action_completed is None:
                self.action_completed = now
                return None
            if pose is None or pose_time is None or pose_time <= self.action_completed:
                return None
            if (abs(pose[0] - self.goal_pitch) > .8 or
                    abs(wrap_angle(pose[1] - self.goal_yaw)) > .8):
                return None
            self.action = None
            self.action_completed = None
            self.goal_pitch = None
            self.goal_yaw = None
        if (pose is None or pose_time is None or result is None or
                not result.valid or result.sharp_turn or result.error is None):
            return None

        target_yaw = pose[1]
        if self.yaw_gain is not None and self.calibration_yaw is not None:
            body_error = self.body_error(result.error, pose)
            target_delta = -self.PAN_FRACTION * body_error / self.yaw_gain
            target_delta = max(-self.MAX_PAN_DEG,
                               min(self.MAX_PAN_DEG, target_delta))
            target_yaw = self.calibration_yaw + target_delta
        current_delta = wrap_angle(target_yaw - pose[1])
        if abs(current_delta) < .65:
            current_delta = 0.0

        confidence = float(getattr(result, 'confidence', 0.0))
        if result.junction:
            # Branch ambiguity is handled by the route policy. Don't perturb
            # pitch while the detector is choosing between corridors.
            self.low_confidence_frames = 0
            self.good_confidence_frames = 0
        elif confidence < self.LOW_CONFIDENCE:
            self.low_confidence_frames += 1
            self.good_confidence_frames = 0
        elif confidence >= self.GOOD_CONFIDENCE:
            self.good_confidence_frames += 1
            self.low_confidence_frames = 0
        else:
            self.low_confidence_frames = 0
            self.good_confidence_frames = 0

        target_pitch = self.pitch_center if self.pitch_center is not None else pose[0]
        if (self.pitch_direction and
                self.low_confidence_frames >= self.LOW_CONFIDENCE_FRAMES):
            proposed = self.pitch_offset + self.pitch_direction * self.PITCH_STEP_DEG
            self.pitch_offset = max(-self.MAX_PITCH_OFFSET_DEG,
                                    min(self.MAX_PITCH_OFFSET_DEG, proposed))
            self.low_confidence_frames = 0
            self.good_confidence_frames = 0
        elif (self.pitch_offset and
              self.good_confidence_frames >= self.GOOD_CONFIDENCE_FRAMES):
            self.pitch_offset = 0.0
            self.good_confidence_frames = 0
        target_pitch += self.pitch_offset
        pitch_delta = target_pitch - pose[0]
        if abs(pitch_delta) < .35:
            pitch_delta = 0.0

        if abs(current_delta) < .01 and abs(pitch_delta) < .01:
            return None
        try:
            self.action = move(pitch=pitch_delta, yaw=current_delta,
                               pitch_speed=self.GIMBAL_FOLLOW_SPEED_DPS,
                               yaw_speed=self.GIMBAL_FOLLOW_SPEED_DPS)
        except Exception:
            self.fault = 'GIMBAL PAN COMMAND FAILED; STOP AND CHECK GIMBAL'
            return self.fault
        if self.action is None:
            self.fault = 'NO GIMBAL PAN ACTION; STOP AND CHECK GIMBAL'
            return self.fault
        self.action_started = now
        self.action_completed = None
        self.goal_pitch = pose[0] + pitch_delta
        self.goal_yaw = pose[1] + current_delta
        return None


class Keyboard(base.WindowKeyboard):
    KEY_CODES = {'r': 0x52, 'f': 0x46, 'space': 0x20, 'q': 0x51, 'escape': 0x1B}

    def read(self):
        """Read held keys and brief key presses while the video window is active."""
        window = self.user32.FindWindowW(None, self.title)
        if not window or self.user32.GetForegroundWindow() != window:
            return None
        modifiers = (0x10, 0x11, 0x12, 0x5B, 0x5C)
        if any(self.user32.GetAsyncKeyState(key) & 0x8000 for key in modifiers):
            return None
        keys = set()
        for key, code in self.KEY_CODES.items():
            state = self.user32.GetAsyncKeyState(code)
            # The low bit retains a short press that falls between video frames.
            if state & 0x8000 or state & 0x0001:
                keys.add(key)
        return keys


class Follow:
    """Outputs speed requests only; acceptance is not proof of real movement."""
    def __init__(self, enabled=False, turn_sign=1):
        if turn_sign not in (-1, 1):
            raise ValueError('turn_sign must be -1 or 1')
        self.enabled = enabled
        self.turn_sign = turn_sign
        self.armed = False
        self.pending_arm_until = None
        self.r_was_down = True  # require an initial release
        self.prev_error = self.prev_time = None
        self.prev_yaw = 0.0
        self.prev_speed = 0.0
        self.locked_candidate = None
        self.lock_motion = MotionWindow()
        self.filtered_error = self.filtered_heading = self.filtered_curve = None
        self.last_control_frame = None
        self.control_route = None
        self.reason = 'PREVIEW ONLY' if not enabled else 'RELEASE R; PRESS R TO START'

    def stop(self, reason):
        self.armed = False
        self.pending_arm_until = None
        self.prev_error = self.prev_time = None
        self.prev_yaw = 0.0
        self.prev_speed = 0.0
        self.locked_candidate = None
        self.filtered_error = self.filtered_heading = self.filtered_curve = None
        self.last_control_frame = None
        self.control_route = None
        self.reason = reason
        return ZERO

    def latch_candidate(self, error, now, confidence, route='normal',
                        odometry=None, pose=None):
        """Hold a one-frame gimbal-search route briefly while live vision settles."""
        if (error is None or not math.isfinite(error) or abs(error) > 1 or
                not math.isfinite(confidence) or confidence < .6):
            return False
        self.locked_candidate = {
            'error': float(error),
            'confidence': float(confidence),
            'route': route,
            'until': now + CANDIDATE_LOCK_SECONDS,
            'frames': 0,
            'last_frame_time': None,
        }
        self.lock_motion.begin(odometry, pose)
        return True

    def lock_available(self, now, result=None, odometry=None, pose=None):
        lock = self.locked_candidate
        if lock is None:
            return False
        if (blocked(result) or now > lock['until'] or
                lock['frames'] >= CANDIDATE_LOCK_MAX_FRAMES or
                (pose is not None and not self.lock_motion.observe(odometry, pose))):
            self.locked_candidate = None
            return False
        return True

    @staticmethod
    def has_path(result):
        if result is None or blocked(result):
            return False
        error = getattr(result, 'error', None)
        if error is None or not math.isfinite(error) or abs(error) > 1:
            return False
        if result.valid:
            return True
        reason = getattr(result, 'reason', '')
        if getattr(result, 'confidence', 0.0) < .6:
            return False
        if reason.startswith('trajectory memory:'):
            return getattr(result, 'route', 'normal') == 'normal' and not result.junction
        return not reason.startswith(('repaired gap:', 'interpolated gap:'))

    def update(self, keys, result, now, fresh, steering_error=None, frame_time=None,
               odometry=None, pose=None, path_geometry=None):
        """Return a target, or None to leave a still-fresh request unchanged."""
        r_down = keys is not None and 'r' in keys
        r_edge = r_down and not self.r_was_down
        # On focus loss require release before a future arm.
        self.r_was_down = True if keys is None else r_down
        if not self.enabled:
            return self.stop('PREVIEW ONLY')
        if keys is None:
            self.pending_arm_until = None
            return self.stop('FOCUS LOST: RELEASE R THEN PRESS R')
        if 'space' in keys:
            self.pending_arm_until = None
            return self.stop('STOPPED: RELEASE R THEN PRESS R')
        if not self.armed and r_edge:
            # Latch the explicit start request until Space or a safety stop.
            self.pending_arm_until = float('inf')
        if self.pending_arm_until is not None and now > self.pending_arm_until:
            self.pending_arm_until = None
        if not fresh:
            if self.pending_arm_until is not None:
                self.reason = 'R REQUESTED; WAITING FOR FRESH VIDEO'
                return ZERO
            return self.stop('VIDEO STALE: RELEASE R THEN PRESS R')
        inferred = (result is not None and
                    getattr(result, 'reason', '').startswith(('repaired gap:', 'interpolated gap:')))
        trajectory_memory = (result is not None and
                             getattr(result, 'reason', '').startswith('trajectory memory:'))
        reason = getattr(result, 'reason', '') if result is not None else ''
        live_stable = (result is not None and result.valid and
                       not result.sharp_turn and not inferred and
                       not trajectory_memory and result.error is not None and
                       math.isfinite(result.error) and
                       getattr(result, 'confidence', 0.0) >= .6 and
                       not reason.startswith(('junction candidate pending stability:',
                                              'junction ambiguous')))
        self.lock_available(now, result, odometry, pose)
        lock = self.locked_candidate
        locked_fallback = False
        if lock is not None and live_stable:
            # The live three-point trajectory has stabilized; transfer control
            # back to current vision instead of the one-frame handoff.
            self.locked_candidate = None
            lock = None
        if lock is not None:
            ambiguous = (result is not None and
                         (result.sharp_turn or
                          reason.startswith(('junction candidate pending stability:',
                                             'junction ambiguous'))))
            if ambiguous or now > lock['until']:
                self.locked_candidate = None
                lock = None
            else:
                stamp = now if frame_time is None else frame_time
                if (frame_time is None or lock['last_frame_time'] is None or
                        stamp > lock['last_frame_time']):
                    lock['frames'] += 1
                    lock['last_frame_time'] = stamp
                if lock['frames'] <= CANDIDATE_LOCK_MAX_FRAMES:
                    locked_fallback = True
                else:
                    self.locked_candidate = None
                    lock = None
        error = (lock['error'] if locked_fallback else
                 steering_error if steering_error is not None else
                 getattr(result, 'error', None))
        provisional = (result is not None and not result.valid and
                       error is not None and not result.sharp_turn and
                       getattr(result, 'confidence', 0.0) >= 0.6 and
                       not inferred and
                       (not trajectory_memory or
                        (getattr(result, 'route', 'normal') == 'normal' and
                         not getattr(result, 'junction', False))))
        provisional = provisional or locked_fallback
        if result is not None and ((not self.has_path(result) and not locked_fallback) or
                                   blocked(result) or
                                   error is None or not math.isfinite(error) or
                                   abs(error) > 1):
            if not self.armed and self.pending_arm_until is not None:
                self.reason = 'R REQUESTED; WAITING FOR STABLE LANE'
                return ZERO
            if self.armed:
                self.prev_error = self.prev_time = None
                self.prev_yaw = 0.0
                self.prev_speed = 0.0
                self.reason = ('AUTO PAUSED: SHARP TURN' if result.sharp_turn
                               else 'AUTO PAUSED: LANE UNCERTAIN')
                return ZERO
            return self.stop('LANE UNCERTAIN: RELEASE R THEN PRESS R')
        if not self.armed:
            if self.pending_arm_until is None:
                return self.stop('PRESS R ON VALID FRAME')
            can_start_on_current_candidate = (locked_fallback or
                                               provisional and not trajectory_memory)
            if ((result is None and not locked_fallback) or
                    not ((result is not None and result.valid) or
                         can_start_on_current_candidate)):
                self.reason = 'R REQUESTED; WAITING FOR LANE FRAME'
                return ZERO
            self.armed = True
            self.pending_arm_until = None
            self.prev_error = self.prev_time = None
            self.prev_yaw = 0.0
        if result is None and not locked_fallback:
            if self.prev_time is not None:
                # A read timeout is not a new image with missing boundaries.
                # Leave the expiring request alone until video becomes stale;
                # do not repeatedly zero or advance control on the same frame.
                return None
            self.prev_error = self.prev_time = None
            self.prev_yaw = self.prev_speed = 0.0
            self.reason = 'AUTO PAUSED: WAITING FOR LIVE LANE'
            return ZERO
        # Repeated processing of the same image cannot accelerate or steer the
        # robot again. Return the current request without advancing filters.
        if frame_time is not None and frame_time == self.last_control_frame:
            return (self.prev_speed, 0.0, self.prev_yaw)
        self.last_control_frame = frame_time
        route = (self.locked_candidate['route'] if locked_fallback else
                 getattr(result, 'route', 'normal'))
        if self.control_route is not None and route != self.control_route:
            self.filtered_error = self.filtered_heading = self.filtered_curve = None
            self.prev_error = self.prev_time = None
        self.control_route = route
        heading = getattr(result, 'heading', 0.0) if result is not None else 0.0
        curve = getattr(result, 'curvature', 0.0) if result is not None else 0.0
        if path_geometry is not None and not locked_fallback:
            error, heading, curve = path_geometry
        elif pose is not None and abs(wrap_angle(pose[1])) > 1.5:
            # Image-space tangent/curvature is not a body-space heading when
            # the camera is panned. Only the calibrated scalar error is used.
            heading = curve = 0.0
        if locked_fallback:
            heading = curve = 0.0
        alpha = .65
        if self.filtered_error is not None:
            error = alpha*error + (1-alpha)*self.filtered_error
            heading = alpha*heading + (1-alpha)*self.filtered_heading
            curve = alpha*curve + (1-alpha)*self.filtered_curve
        self.filtered_error, self.filtered_heading, self.filtered_curve = error, heading, curve
        derivative = 0.0
        control_dt = 0.05
        if result is not None and result.valid and self.prev_time is not None:
            dt = now - self.prev_time
            if 0 < dt <= MAX_FRAME_AGE:
                control_dt = min(dt, 0.2)
                derivative = (error - self.prev_error) / max(dt, 0.05)
        self.prev_error, self.prev_time = error, now
        adjusted_error = math.copysign(max(0.0, abs(error)-STEERING_DEADBAND), error)
        yaw_target = (self.turn_sign * (CHASSIS_STEER_P * adjusted_error +
                                        CHASSIS_STEER_D * derivative +
                                        5.0*heading + 3.0*curve))
        yaw_target = max(-MAX_CHASSIS_TURN_RATE, min(MAX_CHASSIS_TURN_RATE, yaw_target))
        max_step = MAX_TURN_ACCEL * control_dt
        yaw = max(self.prev_yaw-max_step, min(self.prev_yaw+max_step, yaw_target))
        self.prev_yaw = yaw
        target_speed = BASE_FORWARD_SPEED * max(
            0.4, 1.0 - abs(yaw) / MAX_CHASSIS_TURN_RATE)
        target_speed *= max(.45, 1.0-.8*abs(curve)-.4*abs(heading))
        if locked_fallback or trajectory_memory:
            target_speed = min(target_speed, MEMORY_FOLLOW_SPEED)
        elif provisional:
            # A geometric lane candidate awaiting stability confirmation can
            # continue at crawl speed rather than repeatedly stopping.
            target_speed = min(target_speed, 0.03)
        if getattr(result, 'reason', '').startswith('repaired gap:'):
            # A repaired line contains inferred pixels; proceed at crawl speed.
            target_speed = min(target_speed, 0.03)
        elif inferred:
            target_speed = min(target_speed, 0.05)
        if getattr(result, 'junction', False):
            target_speed = min(target_speed, 0.05)
        # Ramp up to the faster cruise speed; safety reductions and explicit
        # stop requests still apply immediately.
        speed = min(target_speed, self.prev_speed + MAX_FORWARD_ACCEL * control_dt)
        self.prev_speed = speed
        self.reason = ('LOCKED FRAME: CRAWL UNTIL STABLE' if locked_fallback else
                       'FOLLOWING RECENT PATH: CRAWL' if trajectory_memory else
                       'LOW SPEED: CONFIRMING LANE' if provisional else
                       'EXPERIMENTAL DRIVE - SPACE TO STOP')
        return (speed, 0.0, yaw)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drive', action='store_true', help='允许 R 键启动实验性移动')
    parser.add_argument('--local-ip', type=base.ipv4, help='电脑 Wi-Fi IPv4')
    parser.add_argument('--robot-ip', type=base.ipv4, help='小车 IPv4')
    parser.add_argument('--turn-sign', type=int, choices=(-1, 1), default=1,
                        help='偏差转向符号，必须现场验证')
    parser.add_argument('--ground-calibration', help='实测像素到地面米制坐标 JSON 标定')
    return parser.parse_args(argv)


def run(args):
    from robomaster import config, conn, robot
    config.LOCAL_IP_STR, config.ROBOT_IP_STR = args.local_ip, args.robot_ip
    if not config.ROBOT_IP_STR:
        print('正在搜索小车……', flush=True)
        config.ROBOT_IP_STR = conn.scan_robot_ip(timeout=3.0)
        if not config.ROBOT_IP_STR:
            raise RuntimeError('未找到小车')
    ep = robot.Robot()
    connected = video_attempted = pose_subscribed = esc_subscribed = imu_subscribed = False
    position_subscribed = attitude_subscribed = False
    ground_path = GroundPath(args.ground_calibration) if args.ground_calibration else None
    memory_motion = MotionWindow()
    targets, stop_event = base.MotionTargets(), threading.Event()
    sender = None
    telemetry, guard = Telemetry(), GimbalGuard()
    motion, pitch_search = MotionMonitor(), AutoPitch()
    gimbal_assist = GimbalAssist()
    pending_pitch_until = None
    recovery_mode = False
    recovery_count = 0
    lost_lane_frames = 0
    last_yaw_hint, last_yaw_hint_at = 0, None
    folder = Path('C:/Users/Administrator/EP_track_recordings') / ('auto_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True, exist_ok=False)
    log_file = (folder / 'states.csv').open('w', newline='', encoding='utf-8')
    log = csv.writer(log_file)
    log.writerow(('monotonic_s', 'lane_valid', 'lane_error', 'sharp_warning', 'pitch', 'yaw',
                  'requested_x', 'requested_yaw', 'state', 'window_focused', 'pose_fresh',
                  'stationary', 'stationary_reason', 'yaw_image_gain', 'recovery_mode',
                  'route_candidate', 'junction_candidate', 'pitch_assist_direction',
                  'pitch_assist_offset', 'esc_1_rpm', 'esc_2_rpm', 'esc_3_rpm',
                  'esc_4_rpm', 'imu_gyro_z', 'esc_age_s', 'imu_age_s',
                  'search_state', 'goal_pitch', 'goal_yaw', 'action_state',
                  'action_percent', 'action_completed', 'action_succeeded',
                  'action_age_s', 'pose_age_s', 'chassis_x_m', 'chassis_y_m',
                  'chassis_yaw_deg', 'filtered_error', 'filtered_heading',
                  'filtered_curvature', 'lock_active', 'ground_geometry_active'))
    writer = None
    last_record = float('-inf')
    print('[采集] 保存目录：{}'.format(folder), flush=True)
    try:
        base.check_result(ep.initialize(conn_type=conn.CONNECTION_WIFI_STA), '连接小车')
        connected = True
        if args.drive:
            print('[提示] 切换云台跟随底盘模式，切换期间云台可能运动，请留出空间。', flush=True)
            base.check_result(ep.set_robot_mode(mode=robot.CHASSIS_LEAD), '设置云台跟随底盘')
            if ep.get_robot_mode() != robot.CHASSIS_LEAD:
                raise RuntimeError('无法确认云台跟随底盘模式')
            pose_subscribed = bool(ep.gimbal.sub_angle(freq=10, callback=telemetry.update_pose))
            if not pose_subscribed:
                raise RuntimeError('无法订阅云台角度，禁止行驶')
            esc_subscribed = bool(ep.chassis.sub_esc(freq=10, callback=motion.esc))
            imu_subscribed = bool(ep.chassis.sub_imu(freq=10, callback=motion.imu))
            if not esc_subscribed or not imu_subscribed:
                raise RuntimeError('无法订阅轮速或IMU，禁止自动俯仰和行驶')
            position_subscribed = bool(ep.chassis.sub_position(
                cs=1, freq=20, callback=telemetry.update_position))
            attitude_subscribed = bool(ep.chassis.sub_attitude(
                freq=20, callback=telemetry.update_attitude))
            if not position_subscribed or not attitude_subscribed:
                raise RuntimeError('无法订阅底盘位移或航向，禁止历史轨迹续行')
            base.fix_chassis_push_result(ep.chassis)
        video_attempted = True
        base.check_result(ep.camera.start_video_stream(display=False, resolution='360p'), '开启视频')
        if args.drive:
            sender = base.SpeedSender('底盘', targets, 0,
                       lambda x, y, z: ep.chassis.drive_speed(x=x, y=y, z=z,
                                                              timeout=base.INPUT_TIMEOUT), stop_event)
            sender.start()
        detector, entry_detector = LaneDetector(), LaneDetector()
        controller = Follow(args.drive, args.turn_sign)
        entry_route_active = bool(args.drive)
        start_left_seen = False
        start_left_clear_frames = 0
        finish_right_active = False
        finish_junction_seen = False
        finish_clear_frames = 0
        f_was_down = False
        keyboard = Keyboard(WINDOW)
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        print('[提示] 点击画面后按一次 R：视角校准通过后自动低速循迹；空格停止；Q/Esc 退出。', flush=True)
        print('[提示] 暂不处理直角急弯、障碍和终点停车；确认相机朝前并现场看守。', flush=True)
        if args.drive:
            print('[路线] 起点第一个分岔优先走左侧；普通分岔直行优先，否则左转。', flush=True)
            print('[路线] 看到终点分岔前在视频窗口按 F，程序将该分岔设为右侧进入终点。', flush=True)
        print('[提示] R 只需按一次；启动时停车校准云台视角，通过后自动开始。', flush=True)
        print('[提示] 行驶时云台跟随车身，不发送独立云台动作；连续丢线后先停车，再快速搜索视角并恢复循迹。', flush=True)
        print('[提示] 请事先确认摄像头朝向车头；调整和行驶都需有人现场看守。', flush=True)
        last_frame_at = None
        last_display = None
        started = time.monotonic()
        while True:
            if sender is not None and sender.error is not None:
                raise RuntimeError('底盘发送错误: {}'.format(sender.error))
            keys = keyboard.read()
            if keys is not None and keys & {'q', 'escape'}:
                break
            f_down = keys is not None and 'f' in keys
            f_edge = f_down and not f_was_down
            f_was_down = f_down
            if args.drive and f_edge:
                entry_route_active = False
                finish_right_active = True
                finish_junction_seen = False
                finish_clear_frames = 0
                print('[路线] 已启用下一处分岔右转进入终点。', flush=True)
            try:
                frame = ep.camera.read_cv2_image(strategy='newest', timeout=0.05)
            except queue.Empty:
                frame = None
            now = time.monotonic()
            result = None
            if frame is not None:
                last_frame_at = now
                view_sample = telemetry.pose_sample(now) if args.drive else None
                if args.drive:
                    view_pose = view_sample[1] if view_sample is not None else None
                    detector.set_view(view_pose)
                    entry_detector.set_view(view_pose)
                normal_policy = 'finish_right' if finish_right_active else 'straight_left'
                normal_result = detector.analyze(frame, route_policy=normal_policy)
                if entry_route_active:
                    entry_result = entry_detector.analyze(frame, route_policy='start_left')
                    result = entry_result
                    if (entry_result.valid and entry_result.junction and
                            entry_result.route.startswith('start_left_')):
                        start_left_seen = True
                        start_left_clear_frames = 0
                    elif start_left_seen and entry_result.valid and not entry_result.junction:
                        start_left_clear_frames += 1
                    elif start_left_seen and not entry_result.valid:
                        start_left_clear_frames = 0
                    if start_left_seen and start_left_clear_frames >= 5:
                        entry_route_active = False
                        entry_detector.reset()
                        result = normal_result
                        print('[OK] 起点左侧通道已通过，改用直行优先规则。', flush=True)
                else:
                    result = normal_result
                    if finish_right_active:
                        if normal_result.junction:
                            finish_junction_seen = True
                            finish_clear_frames = 0
                        elif finish_junction_seen and normal_result.valid:
                            finish_clear_frames += 1
                        elif not normal_result.valid:
                            finish_clear_frames = 0
                        if finish_junction_seen and finish_clear_frames >= 5:
                            finish_right_active = False
                            finish_junction_seen = False
                            finish_clear_frames = 0
                            print('[OK] 终点右侧通道已通过，恢复直行优先规则。', flush=True)
                last_display = result.overlay
            # Detection itself may stall: old data must not refresh the target.
            now = time.monotonic()
            fresh = last_frame_at is not None and now - last_frame_at <= MAX_FRAME_AGE
            pose_sample = telemetry.pose_sample(now)
            pose_time, pose = pose_sample if pose_sample is not None else (None, None)
            odometry = telemetry.odometry(now)
            path_geometry = None
            if result is not None and args.drive and pitch_search.state == 'READY':
                is_memory = result.reason.startswith('trajectory memory:')
                observed_normal = (result.valid and not result.sharp_turn and
                    result.route == 'normal' and not result.junction and
                    not result.reason.startswith(('repaired gap:', 'interpolated gap:')))
                if observed_normal:
                    memory_motion.begin(odometry, pose)
                    if ground_path is not None:
                        ground_path.remember(result.centers, pose, odometry, now,
                                             (frame.shape[1], frame.shape[0]))
                elif is_memory and not memory_motion.observe(odometry, pose):
                    result = replace(result, valid=False, error=None, confidence=0.0,
                                     reason='memory expired: motion or camera view changed')
                    detector.reset(preserve_lane_widths=True)
                    entry_detector.reset(preserve_lane_widths=True)
                    is_memory = False
                if ground_path is not None and (observed_normal or is_memory):
                    path_geometry = ground_path.current(pose, odometry, now)
                    if path_geometry is None:
                        result = replace(result, valid=False, error=None, confidence=0.0,
                                         reason='ground calibration unavailable at current view')
            window_focused = keys is not None
            stationary, stationary_reason = motion.stationary_status(now)
            if frame is not None and fresh and result is not None and result.valid:
                visible_hint = view_yaw_direction(result)
                if visible_hint:
                    last_yaw_hint, last_yaw_hint_at = visible_hint, now
            if (args.drive and pitch_search.state == 'READY' and controller.armed and
                    frame is not None and fresh):
                has_observed_candidate = controller.has_path(result)
                lock_active = controller.lock_available(now, result, odometry, pose)
                if has_observed_candidate or lock_active:
                    lost_lane_frames = 0
                else:
                    lost_lane_frames += 1
                if (lost_lane_frames >= MAX_INVALID_FRAMES_BEFORE_SEARCH and
                        not recovery_mode):
                    lost_lane_frames = 0
                    recovery_mode = True
                    recovery_count += 1
                    pitch_search = AutoPitch()
                    pitch_search.reason = 'LANE LOST: STOPPING BEFORE GIMBAL SEARCH'
                    print('[提示] 连续丢线 {} 帧，底盘先停车，再搜索云台视角。'.format(
                        MAX_INVALID_FRAMES_BEFORE_SEARCH), flush=True)
            r_edge = keys is not None and 'r' in keys and not controller.r_was_down
            if args.drive and pitch_search.state in ('IDLE', 'WAIT_RETRY') and r_edge:
                if pose is None:
                    pending_pitch_until = now + 3.0
                    pitch_search.reason = 'R REQUESTED; WAITING FOR GIMBAL ANGLE'
                elif not camera_forward(pose):
                    pitch_search.reason = 'CAMERA YAW TOO FAR OFF FRONT: CHECK CAMERA'
                elif not stationary:
                    pending_pitch_until = now + 3.0
                    pitch_search.reason = stationary_reason
                elif not fresh:
                    pending_pitch_until = now + 3.0
                    pitch_search.reason = 'R REQUESTED; WAITING FOR FRESH VIDEO'
                elif result is None:
                    pending_pitch_until = now + 3.0
                    pitch_search.reason = 'R REQUESTED; WAITING FOR VIDEO FRAME'
                else:
                    # An uncertain initial crossing must not block the view
                    # search that could make the lane visible. R is the
                    # operator's explicit authorization; the chassis remains
                    # stopped for the complete bounded scan.
                    if pitch_search.start(pose, now, True, scan_on_uncertain=True,
                                          yaw_direction_hint=view_yaw_direction(result)):
                        pending_pitch_until = None
            if pending_pitch_until is not None:
                if keys is not None and 'space' in keys:
                    pending_pitch_until = None
                    pitch_search.reason = 'REQUEST CANCELLED BY SPACE'
                elif now > pending_pitch_until:
                    pending_pitch_until = None
                    pitch_search.reason = 'START REQUEST TIMED OUT; CHECK VIDEO/STOP FEEDBACK; PRESS R'
                elif keys is None:
                    pitch_search.reason = 'R SAVED; CLICK VIDEO TO CONTINUE'
                elif pose is None:
                    pitch_search.reason = 'R SAVED; WAITING FOR GIMBAL ANGLE'
                elif not camera_forward(pose):
                    pending_pitch_until = None
                    pitch_search.reason = 'CAMERA YAW TOO FAR OFF FRONT: CHECK CAMERA'
                elif not stationary:
                    pitch_search.reason = stationary_reason
                elif not fresh or result is None:
                    pitch_search.reason = 'R SAVED; WAITING FOR FRESH VIDEO'
                else:
                    if pitch_search.start(pose, now, True, scan_on_uncertain=True,
                                          yaw_direction_hint=view_yaw_direction(result)):
                        pending_pitch_until = None
            if (args.drive and recovery_mode and pitch_search.state == 'IDLE'):
                if pose is None:
                    pitch_search.reason = 'WAITING FOR FRESH GIMBAL ANGLE'
                elif not stationary:
                    pitch_search.reason = stationary_reason
                elif not fresh:
                    pitch_search.reason = 'WAITING FOR FRESH VIDEO BEFORE SEARCH'
                elif pitch_search.start(
                        pose, now, True, scan_on_uncertain=True, quick_recovery=True,
                        pitch_direction_hint=gimbal_assist.pitch_direction,
                        baseline_only=(gimbal_assist.reusable_calibration(now) is not None and
                                       gimbal_assist.can_reuse_view(pose)),
                        prior_calibration=gimbal_assist.reusable_calibration(now),
                        yaw_direction_hint=(view_yaw_direction(result) or
                            (last_yaw_hint if last_yaw_hint_at is not None and
                             now-last_yaw_hint_at <= 2.0 else 0) or
                            (-1 if recovery_count % 2 else 1))):
                    print('[提示] 已确认停车，开始快速局部视角搜索。', flush=True)
            searching = args.drive and pitch_search.state != 'READY'
            if searching:
                # Keep the chassis stopped throughout the search, even if an action times out.
                targets.update(ZERO, base.ZERO_GIMBAL)
                controller.r_was_down = True if keys is None else 'r' in keys
                if keys is not None and 'space' in keys:
                    recovery_mode = False
                    pending_pitch_until = None
                    if pitch_search.state in ('IDLE', 'WAIT_RETRY'):
                        pitch_search.fault('USER STOPPED VIEW SEARCH')
                if recovery_mode and not (keys is not None and 'space' in keys):
                    controller.prev_error = controller.prev_time = None
                    controller.prev_yaw = 0.0
                    controller.reason = pitch_search.reason
                else:
                    controller.stop('STOPPED BY USER' if keys is not None and 'space' in keys
                                     else pitch_search.reason)
                old_pitch_state = pitch_search.state
                completed = pitch_search.update(now, pose, pose_time, stationary,
                                                frame is not None and fresh, result,
                                                window_focused, ep.gimbal.move, stationary_reason,
                                                stop_requested=(keys is not None and
                                                                'space' in keys))
                if pitch_search.state == 'FAULT' and old_pitch_state != 'FAULT':
                    print('[故障] {}'.format(pitch_search.reason), flush=True)
                    print('[云台诊断] 状态/目标俯仰/目标水平/SDK状态/进度/完成/成功/动作秒数/姿态延迟: {}'.format(
                        pitch_search.diagnostic_snapshot(now, pose_time)), flush=True)
                controller.reason = pitch_search.reason
                if completed:
                    guard.reference = (pose[0], pitch_search.selected_yaw)
                    early_track_handoff = pitch_search.reason.startswith(
                        'ONE-FRAME TRACK LOCK; CRAWL UNTIL STABLE')
                    if recovery_mode:
                        recovery_mode = False
                        lost_lane_frames = 0
                        controller.reason = ('TRACK CANDIDATE; STARTING AT CRAWL'
                                             if early_track_handoff else
                                             'LANE VIEW RECOVERED; RESUMING ON STABLE TRACK')
                    else:
                        controller.pending_arm_until = float('inf')
                        controller.reason = ('TRACK CANDIDATE; STARTING AT CRAWL'
                                             if early_track_handoff else
                                             'GIMBAL READY; AUTO STARTING ON VALID LANE')
                    if not pitch_search.baseline_only and not pitch_search.uses_prior_calibration:
                        gimbal_assist.configure(pitch_search, now)
                    if (early_track_handoff and
                            pitch_search.handoff_error is not None):
                        controller.latch_candidate(
                            pitch_search.handoff_error, now,
                            pitch_search.handoff_confidence,
                            pitch_search.handoff_route or 'normal',
                            odometry=odometry, pose=pose)
                    if early_track_handoff and entry_route_active:
                        detector.reset()
                    elif early_track_handoff:
                        entry_detector.reset()
                    else:
                        detector.reset()
                        entry_detector.reset()
                velocity = ZERO
            elif not (not args.drive or guard.check(pose)):
                # Consume key state while preventing an R held during loss from rearming.
                controller.r_was_down = True if keys is None else 'r' in keys
                velocity = controller.stop('GIMBAL UNCONFIRMED OR STALE')
            elif args.drive and path_geometry is None and not gimbal_assist.can_steer_from_pose(
                    pose, tracked_lane=(controller.has_path(result) or
                                        controller.lock_available(now, result, odometry, pose))):
                controller.r_was_down = True if keys is None else 'r' in keys
                velocity = controller.stop('GIMBAL CALIBRATION NOT VALID FOR CURRENT POSE')
            else:
                tracked_lane = (result is not None and result.error is not None and
                                not result.sharp_turn and result.confidence >= .6)
                steering_error = (gimbal_assist.body_error(
                    result.error, pose, tracked_lane=tracked_lane)
                                  if result is not None and result.error is not None else None)
                velocity = controller.update(
                    keys, result, now, fresh, steering_error,
                    frame_time=last_frame_at, odometry=odometry, pose=pose,
                    path_geometry=path_geometry)
            if velocity is not None:
                targets.update(velocity, base.ZERO_GIMBAL)
            if frame is not None and result is not None:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(folder / 'track.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 10.0, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError('无法创建录像文件')
                if now - last_record >= 0.1:
                    writer.write(frame)
                    last_record = now
                wheels, gyro_z, esc_age, imu_age = motion.diagnostic_sample(now)
                log.writerow((round(now, 3), result.valid, result.error, result.sharp_turn,
                              pose[0] if pose else '', pose[1] if pose else '',
                              velocity[0] if velocity is not None else '',
                              velocity[2] if velocity is not None else '', controller.reason,
                              window_focused, pose is not None, stationary, stationary_reason,
                              gimbal_assist.yaw_gain if gimbal_assist.yaw_gain is not None else '',
                              recovery_mode, result.route, result.junction,
                              gimbal_assist.pitch_direction, gimbal_assist.pitch_offset,
                              *wheels, gyro_z, esc_age, imu_age,
                              *pitch_search.diagnostic_snapshot(now, pose_time),
                              *(odometry if odometry is not None else ('', '', '')),
                              controller.filtered_error, controller.filtered_heading,
                              controller.filtered_curve, controller.locked_candidate is not None,
                              path_geometry is not None))
            if last_display is not None:
                display = last_display.copy()
                cv2.rectangle(display, (0, 32), (display.shape[1], 118), (0, 0, 0), -1)
                cv2.putText(display, controller.reason, (4, 52), cv2.FONT_HERSHEY_SIMPLEX,
                            0.40, (255, 255, 255), 1)
                cv2.putText(display, 'R START | F FINISH-RIGHT | SPACE STOP | Q EXIT', (4, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
                pan_text = ('GIMBAL BODY FOLLOW; YAW COMP {:.3f}'.format(
                                gimbal_assist.yaw_gain)
                            if gimbal_assist.yaw_gain is not None else
                            'GIMBAL BODY FOLLOW; YAW COMP OFF')
                cv2.putText(display, pan_text, (4, 89), cv2.FONT_HERSHEY_SIMPLEX,
                            0.38, (255, 220, 120), 1)
                route_text = ('ROUTE: FINISH RIGHT' if finish_right_active else
                              'ROUTE: START LEFT' if entry_route_active else
                              'ROUTE: STRAIGHT FIRST, LEFT TIE-BREAK')
                cv2.putText(display, route_text, (4, 108), cv2.FONT_HERSHEY_SIMPLEX,
                            0.38, (180, 240, 180), 1)
                vision_text = 'VISION: {}'.format(getattr(result, 'reason', 'NO CURRENT FRAME'))
                cv2.putText(display, vision_text[:72], (4, 132),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1)
                cv2.imshow(WINDOW, display)
            event = cv2.waitKey(1) & 0xff
            if event in (ord('q'), ord('Q'), 27):
                break
            if event == 32:
                controller.stop('STOPPED')
                pending_pitch_until = None
                recovery_mode = False
                if pitch_search.state not in ('READY', 'FAULT'):
                    pitch_search.fault('USER STOPPED VIEW SEARCH; CHECK GIMBAL')
                targets.update(ZERO, base.ZERO_GIMBAL)
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
            if now - (last_frame_at if last_frame_at is not None else started) > 5:
                raise RuntimeError('连续 5 秒无视频')
    finally:
        targets.update(ZERO, base.ZERO_GIMBAL)
        stop_event.set()
        if sender is not None:
            sender.join(timeout=5)
            if sender.is_alive():
                print('[警告] 底盘发送线程未退出，停止未确认', file=sys.stderr)
        if connected and args.drive:
            try:
                base.check_result(ep.chassis.drive_speed(x=0, y=0, z=0), '底盘停止')
            except Exception as exc:
                print('[警告] 底盘停止发送失败: {}'.format(exc), file=sys.stderr)
        if pose_subscribed:
            try:
                ep.gimbal.unsub_angle()
            except Exception as exc:
                print('[警告] 云台角度取消订阅失败: {}'.format(exc), file=sys.stderr)
        if connected and args.drive:
            for label, active, unsubscribe in (('轮速', esc_subscribed, ep.chassis.unsub_esc),
                                               ('IMU', imu_subscribed, ep.chassis.unsub_imu),
                                               ('位移', position_subscribed, ep.chassis.unsub_position),
                                               ('航向', attitude_subscribed, ep.chassis.unsub_attitude)):
                if active:
                    try:
                        unsubscribe()
                    except Exception as exc:
                        print('[警告] {}取消订阅失败: {}'.format(label, exc), file=sys.stderr)
        if video_attempted:
            try:
                ep.camera.stop_video_stream()
            except Exception as exc:
                print('[警告] 关闭视频失败: {}'.format(exc), file=sys.stderr)
        if writer is not None:
            writer.release()
        log_file.close()
        print('[采集] 数据已写入：{}'.format(folder), flush=True)
        ep.close()
        cv2.destroyAllWindows()


def legacy_main():
    args = parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        print('已请求退出。', file=sys.stderr)
        return 130
    except Exception as exc:
        print('[FAIL] {}'.format(exc), file=sys.stderr)
        return 1
    return 0


def main():
    # Keep the established VS Code command, route live runs to the unified
    # controller. Historical classes remain importable for offline comparisons.
    from track_drive import main as continuous_main
    return continuous_main()


if __name__ == '__main__':
    sys.exit(main())
