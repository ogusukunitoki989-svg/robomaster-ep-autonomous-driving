"""Experimental, supervised stationary camera-view search; not a safety system."""
import math
import statistics
import threading
import time

ESC_STILL_LIMIT_RPM = 8.0
ESC_HISTORY_SIZE = 5
ESC_SPIKE_LIMIT_RPM = 15.0
STOP_FEEDBACK_GRACE_S = 3.0
MAX_VIEW_SAMPLES = 12


class MotionMonitor:
    """Require distinct, recent ESC and IMU readings showing no body motion."""
    def __init__(self):
        self.lock = threading.Lock()
        self.esc_time = self.imu_time = 0.0
        self.esc_count = self.imu_count = 0
        self.esc_speeds = None
        self.imu_gyro_z = None
        self.esc_history = []

    def esc(self, data):
        try:
            speeds = tuple(float(x) for x in data[0])
            valid = len(speeds) == 4 and all(math.isfinite(x) for x in speeds)
        except (ValueError, TypeError, IndexError):
            speeds = None
            valid = False
        with self.lock:
            self.esc_time = time.monotonic()
            self.esc_speeds = speeds
            if valid:
                self.esc_history.append(speeds)
                self.esc_history = self.esc_history[-ESC_HISTORY_SIZE:]
            else:
                self.esc_history.clear()
            self.esc_count = len(self.esc_history)

    def imu(self, data):
        try:
            vals = tuple(float(x) for x in data)
            ok = len(vals) == 6 and all(math.isfinite(x) for x in vals) and abs(vals[5]) <= 2
            gyro_z = vals[5] if len(vals) == 6 and math.isfinite(vals[5]) else None
        except (ValueError, TypeError):
            gyro_z = None
            ok = False
        with self.lock:
            self.imu_time = time.monotonic()
            self.imu_gyro_z = gyro_z
            self.imu_count = min(3, self.imu_count + 1) if ok else 0

    def stationary_status(self, now):
        with self.lock:
            esc_age, imu_age = now - self.esc_time, now - self.imu_time
            if not 0 <= esc_age <= .5:
                return False, 'STOP NOT CONFIRMED: ESC FEEDBACK STALE'
            if self.esc_count < ESC_HISTORY_SIZE:
                if (self.esc_speeds is None or len(self.esc_speeds) != 4 or
                        not all(math.isfinite(x) for x in self.esc_speeds)):
                    return False, 'STOP NOT CONFIRMED: INVALID ESC DATA'
                return False, 'WAITING FOR WHEEL SPEED SAMPLES ({}/{})'.format(
                    self.esc_count, ESC_HISTORY_SIZE)
            if any(max(abs(speed) for speed in sample) > ESC_SPIKE_LIMIT_RPM
                   for sample in self.esc_history):
                return False, 'CHASSIS NOT STILL: WHEEL SPEED SPIKE'
            wheel_medians = tuple(
                statistics.median(abs(sample[index]) for sample in self.esc_history)
                for index in range(4)
            )
            median_speed = max(wheel_medians)
            if median_speed > ESC_STILL_LIMIT_RPM:
                return False, 'CHASSIS NOT STILL: WHEEL MEDIAN {:.0f} RPM'.format(
                    median_speed)
            if not 0 <= imu_age <= .5:
                return False, 'STOP NOT CONFIRMED: IMU FEEDBACK STALE'
            if self.imu_count < 3:
                if self.imu_gyro_z is None:
                    return False, 'STOP NOT CONFIRMED: INVALID IMU DATA'
                if abs(self.imu_gyro_z) > 2:
                    return False, 'CHASSIS ROTATING: IMU Z {:.1f} DEG/S'.format(self.imu_gyro_z)
                return False, 'WAITING FOR IMU STOP SAMPLES ({}/3)'.format(self.imu_count)
            return True, 'STOP FEEDBACK OK'

    def stationary(self, now):
        return self.stationary_status(now)[0]

    def diagnostic_sample(self, now):
        """Snapshot raw feedback and ages for post-run diagnosis."""
        with self.lock:
            speeds = self.esc_speeds
            return (tuple(speeds) if speeds is not None else (None,) * 4,
                    self.imu_gyro_z,
                    now - self.esc_time if self.esc_time else None,
                    now - self.imu_time if self.imu_time else None)


class AutoPitch:
    """Choose among bounded pitch/yaw camera views while the chassis is stopped.

    Scores measure only visual lane-candidate consistency, not driving safety.
    A motion fault is latched. Action timeout never implies cancellation or physical stop.
    An uncertain initial view can be retried explicitly before any action has begun.
    """
    MAX_PITCH_STEP_DEG = 13.0
    MAX_YAW_STEP_DEG = 21.0
    MAX_PITCH_SEARCH_OFFSET_DEG = 14.0
    WIDE_YAW_LIMIT_DEG = 40.0
    WIDE_PITCH_STEP_DEG = 14.0
    SEARCH_GIMBAL_SPEED_DPS = 40
    MICRO_GIMBAL_SPEED_DPS = 24
    MIN_PITCH_DEG = -19.0
    MAX_PITCH_DEG = 20.0
    MAX_ABS_YAW_DEG = 40.0
    ALIGN_MIN_PITCH_DEG = -22.0
    ALIGN_TARGET_PITCH_DEG = -16.0
    EARLY_TRACK_FRAMES = 1
    SIDE_BIAS_DEG = 1.5
    # Keep a one-frame observation through the active gimbal segment and its
    # fresh-pose confirmation. Follow's post-handoff lock is shorter.
    CANDIDATE_LOCK_SECONDS = 4.5

    def __init__(self):
        self.state = 'IDLE'
        self.reference = None
        self.yaw = None
        self.start_pitch = None
        self.start_yaw = None
        self.selected_yaw = None
        self.selected_pitch = None
        self.yaw_gain = None
        self.yaw_calibration_bounds = None
        self.yaw_calibration_pitch = None
        self.yaw_calibration_route = None
        self.prior_calibration = None
        self.uses_prior_calibration = False
        self.yaw_direction_hint = 0
        self.pitch_direction = 0
        self.scan_on_uncertain = False
        self.quick_recovery = False
        self.baseline_only = False
        self.sample_count_target = 6
        self.positions = []
        self.scores = []
        self.error_means = []
        self.route_modes = []
        self.samples = []
        self.error_samples = []
        self.route_samples = []
        self.action = None
        self.action_started = 0.0
        self.action_completed = None
        self.goal = None
        self.sample_started = 0.0
        self.stationary_lost_at = None
        self.index = 0
        self.expanded_search = False
        self.align_yaw = None
        self.micro_adjustments = 0
        self._move_valid_frames = 0
        self._track_seen_during_move = False
        self._saw_single_edge_during_move = False
        self._dual_after_single_edge = False
        self._side_bias_done = False
        self._latched_candidate = None
        self.handoff_error = None
        self.handoff_confidence = 0.0
        self.handoff_route = None
        self.reason = 'PRESS R TO START GIMBAL SEARCH'
        self.recenter_first = False

    def fault(self, reason):
        self.state = 'FAULT'
        self.reason = reason

    @staticmethod
    def _executable_candidate(result):
        if (result is None or getattr(result, 'sharp_turn', True) or
                getattr(result, 'confidence', 0.0) < .6):
            return False
        error = getattr(result, 'error', None)
        reason = getattr(result, 'reason', '')
        return (error is not None and math.isfinite(error) and abs(error) <= 1 and
                not reason.startswith(('repaired gap:', 'interpolated gap:',
                                       'trajectory memory:',
                                       'junction candidate pending stability:',
                                       'junction ambiguous')))

    @staticmethod
    def _is_inferred_boundary(result):
        return (result is not None and
                getattr(result, 'reason', '').startswith((
                    'single-edge estimate:', 'single-boundary estimate:',
                    'single-boundary curve:', 'dense-boundary curve:')))

    def _remember_candidate(self, result, yaw, now, pitch=None):
        if not self._executable_candidate(result) or self._is_inferred_boundary(result):
            return
        self._latched_candidate = {
            'error': float(result.error),
            'confidence': float(result.confidence),
            'route': getattr(result, 'route', 'normal'),
            'yaw': float(yaw),
            'time': float(now),
            'pitch': pitch,
        }

    def _candidate_for_handoff(self, result, yaw, now, pitch=None):
        if self._executable_candidate(result) and not self._is_inferred_boundary(result):
            self._remember_candidate(result, yaw, now, pitch)
            return self._latched_candidate
        candidate = self._latched_candidate
        if (candidate is None or
                now - candidate['time'] > self.CANDIDATE_LOCK_SECONDS or
                (pitch is not None and candidate.get('pitch') is not None and
                 abs(pitch-candidate['pitch']) > .8)):
            return None
        return candidate

    def _start_side_bias(self, pitch, yaw, result, now, move):
        """After a single-edge view opens to two edges, nudge toward the lane."""
        if not self._dual_after_single_edge or self._side_bias_done:
            return False
        self._side_bias_done = True
        candidate = self._candidate_for_handoff(result, yaw, now, pitch)
        if candidate is None or abs(candidate['error']) <= .04:
            return False
        route = candidate['route']
        direction = 1.0 if candidate['error'] > 0 else -1.0
        gain = self._fit_yaw_gain()
        camera_yaw = (yaw + 180) % 360 - 180
        delta = direction * self.SIDE_BIAS_DEG
        target_yaw = (yaw + delta + 180) % 360 - 180
        if abs(target_yaw) > self.MAX_ABS_YAW_DEG:
            return False
        if gain is not None:
            if (self.yaw_calibration_route != route or
                    self.yaw_calibration_pitch is None or
                    abs(pitch-self.yaw_calibration_pitch) > .5):
                return False
            low, high = self.yaw_calibration_bounds
            current_offset = (yaw-self.start_yaw+180) % 360-180
            target_offset = max(low, min(high, current_offset + delta))
            delta = target_offset-current_offset
            target_yaw = (yaw + delta + 180) % 360 - 180
            if abs(delta) < .25:
                return False
        else:
            # Without pan calibration, use only the remaining small forward
            # range; if the nudge points back toward center, it may use the
            # full step to bring the view closer to forward.
            if direction * camera_yaw >= 0:
                delta = direction * min(
                    self.SIDE_BIAS_DEG, max(0.0, 1.5-abs(camera_yaw)))
            target_yaw = (yaw + delta + 180) % 360 - 180
            if abs(delta) < .25 or abs(target_yaw) > 1.5:
                return False
        try:
            action = move(pitch=0, yaw=delta,
                          pitch_speed=self.MICRO_GIMBAL_SPEED_DPS,
                          yaw_speed=self.MICRO_GIMBAL_SPEED_DPS)
        except Exception:
            self.fault('GIMBAL SIDE BIAS FAILED; CHECK GIMBAL')
            return True
        if action is None:
            self.fault('NO GIMBAL SIDE BIAS ACTION; CHECK GIMBAL')
            return True
        self.action = action
        self.action_started, self.action_completed = now, None
        self.goal = (pitch, target_yaw)
        self.state = 'MICRO_MOVE'
        self._track_seen_during_move = True
        self._move_valid_frames = 0
        self.reason = 'BOTH EDGES FOUND; BIASING GIMBAL TOWARD TRACK'
        return True

    def _early_track_handoff(self, pitch, yaw, result, fresh_frame, now,
                             track_seen, track_frames):
        """Resume on one latched two-edge frame after the gimbal settles."""
        if not fresh_frame or (track_frames < self.EARLY_TRACK_FRAMES and
                               not track_seen):
            return False
        candidate = self._candidate_for_handoff(result, yaw, now, pitch)
        if candidate is None:
            return False
        route = candidate['route']
        gain = self._fit_yaw_gain()
        camera_yaw = (yaw + 180) % 360 - 180
        if abs(camera_yaw) > 1.5:
            if (gain is None or self.yaw_calibration_route != route or
                    self.yaw_calibration_pitch is None or
                    abs(pitch-self.yaw_calibration_pitch) > .5):
                return False
            self.yaw_gain = gain
            candidate_yaw = (candidate['yaw'] + 180) % 360 - 180
            self.handoff_error = max(-1.0, min(1.0,
                candidate['error'] - gain*candidate_yaw))
        else:
            # A forward-facing view needs no pan compensation.
            candidate_yaw = (candidate['yaw'] + 180) % 360 - 180
            if abs(candidate_yaw) > 1.5:
                return False
            self.yaw_gain = None
            self.handoff_error = candidate['error']
        self.handoff_confidence = candidate['confidence']
        self.handoff_route = route
        self.selected_pitch, self.selected_yaw = pitch, yaw
        self.state = 'READY'
        self.reason = 'ONE-FRAME TRACK LOCK; CRAWL UNTIL STABLE'
        return True

    def diagnostic_snapshot(self, now, pose_time):
        """Return the current action target and feedback without changing it."""
        action = self.action
        return (self.state,
                self.goal[0] if self.goal else None,
                self.goal[1] if self.goal else None,
                getattr(action, 'state', None) if action else None,
                getattr(action, '_percent', None) if action else None,
                getattr(action, 'is_completed', None) if action else None,
                getattr(action, 'has_succeeded', None) if action else None,
                now-self.action_started if action else None,
                now-pose_time if pose_time is not None else None)

    def _prior_can_use(self, now, pitch, yaw, route, image_error):
        if self.prior_calibration is None or len(self.prior_calibration) != 7:
            return False
        reference_yaw, reference_pitch, gain, low, high, old_route, calibrated_at = self.prior_calibration
        if not all(math.isfinite(v) for v in (now, pitch, yaw, reference_yaw,
                                               reference_pitch, gain, low, high,
                                               calibrated_at, image_error)):
            return False
        offset = (yaw-reference_yaw+180) % 360-180
        zero_offset = (-reference_yaw+180) % 360-180
        corrected = image_error - gain*((yaw+180) % 360-180)
        return (0 <= now-calibrated_at <= 10.0 and .002 <= abs(gain) <= .15 and
                low <= high and low-.2 <= zero_offset <= high+.2 and
                abs(pitch-reference_pitch) <= .5 and low <= offset <= high and
                route == old_route and abs(corrected) <= .35)

    def start(self, pose, now, stationary, scan_on_uncertain=False,
              quick_recovery=False, pitch_direction_hint=0, baseline_only=False,
              prior_calibration=None, yaw_direction_hint=0, recenter_first=False):
        if self.state not in ('IDLE', 'WAIT_RETRY') or pose is None or not stationary:
            return False
        pitch, yaw = pose[:2]
        self.recenter_first = bool(recenter_first)
        if (not all(math.isfinite(v) for v in (pitch, yaw)) or
                not self.ALIGN_MIN_PITCH_DEG <= pitch <= self.MAX_PITCH_DEG or
                abs((yaw + 180) % 360 - 180) > self.MAX_ABS_YAW_DEG):
            self.fault('GIMBAL OUTSIDE SAFE SEARCH RANGE')
            return False
        if pitch < self.MIN_PITCH_DEG:
            # Start only a small upward correction after explicit R and stop
            # confirmation; validate completion and fresh pose before scanning.
            self.quick_recovery = bool(quick_recovery)
            self.baseline_only = False
            self.pitch_direction = pitch_direction_hint
            self.scan_on_uncertain = bool(scan_on_uncertain)
            self.prior_calibration = prior_calibration if quick_recovery else None
            self.uses_prior_calibration = False
            self.yaw_direction_hint = yaw_direction_hint if yaw_direction_hint in (-1, 1) else 0
            self.align_yaw = yaw
            self.stationary_lost_at = None
            self.state = 'ALIGN_START'
            self.reason = 'PITCH LOW: ADJUSTING UP WHILE STOPPED'
            return True
        self.reference, self.yaw = pitch, yaw
        self.start_pitch, self.start_yaw = pitch, yaw
        self.selected_pitch, self.selected_yaw = pitch, yaw
        self.yaw_gain = None
        self.yaw_calibration_bounds = None
        self.yaw_calibration_pitch = None
        self.yaw_calibration_route = None
        self.prior_calibration = prior_calibration if quick_recovery else None
        self.uses_prior_calibration = False
        self.yaw_direction_hint = yaw_direction_hint if yaw_direction_hint in (-1, 1) else 0
        self.quick_recovery = bool(quick_recovery)
        self.baseline_only = bool(baseline_only and self.quick_recovery)
        self.sample_count_target = 4
        self.expanded_search = False
        self.micro_adjustments = 0
        self._move_valid_frames = 0
        self._track_seen_during_move = False
        self._saw_single_edge_during_move = False
        self._dual_after_single_edge = False
        self._side_bias_done = False
        self._latched_candidate = None
        self.handoff_error = None
        self.handoff_confidence = 0.0
        self.handoff_route = None
        self.pitch_direction = (pitch_direction_hint if self.quick_recovery and
                                pitch_direction_hint in (-1, 1) else 0)
        self.scan_on_uncertain = bool(scan_on_uncertain)
        self.positions = [(pitch, yaw)]
        pitch_step = 5.0 if self.quick_recovery else 6.0
        directions = ((self.pitch_direction, -self.pitch_direction)
                      if self.quick_recovery and self.pitch_direction else (1, -1))
        if not self.baseline_only:
            yaw_candidates = []
            first = self.yaw_direction_hint or 1
            for delta in (first*10.0, -first*10.0):
                candidate_yaw = max(-self.WIDE_YAW_LIMIT_DEG,
                                    min(self.WIDE_YAW_LIMIT_DEG, yaw + delta))
                if (candidate_yaw-yaw)*delta >= abs(delta):
                    yaw_candidates.append((pitch, candidate_yaw))
            if (abs((yaw+180) % 360-180) > 1.5 and
                    not any(abs(candidate_yaw) <= .5 for _, candidate_yaw in yaw_candidates)):
                yaw_candidates.append((pitch, 0.0))
            if (len(yaw_candidates) >= 2 and
                    abs(yaw_candidates[1][1]-yaw_candidates[0][1]) > 10.0):
                # Return through the starting view instead of sweeping directly
                # from one side to the other in a single long pan.
                yaw_candidates.insert(1, (pitch, yaw))
            # Recovery checks both horizontal views before changing pitch.
            if self.quick_recovery:
                self.positions.extend(yaw_candidates)
            for direction in directions:
                candidate = pitch + direction * pitch_step
                if self.MIN_PITCH_DEG <= candidate <= self.MAX_PITCH_DEG:
                    self.positions.append((candidate, yaw))
            if not self.quick_recovery:
                self.positions.extend(yaw_candidates)
        self.scores, self.error_means, self.route_modes = [], [], []
        self.samples, self.error_samples, self.route_samples, self.index = [], [], [], 0
        self.sample_started = now
        self.stationary_lost_at = None
        self.state = 'SAMPLE'
        self.reason = 'SCANNING GIMBAL VIEW: KEEP ROBOT STILL'
        if self.recenter_first and abs(self._wrap_angle(yaw)) > 1.5:
            self.state = 'RECENTER_START'
            self.reason = 'POSE RECOVERY: ALIGNING CAMERA WITH CHASSIS'
        return True

    def _fit_yaw_gain(self):
        """Estimate normalized image-error change per gimbal yaw degree.

        Use only stationary samples at the starting pitch. This local estimate
        lets the steering controller compensate for a camera pan while driving.
        """
        observations = []
        for index, ((pitch, yaw), mean_error, route) in enumerate(
                zip(self.positions, self.error_means, self.route_modes)):
            if (mean_error is not None and self.scores[index] >= .5 and
                    abs(pitch - self.start_pitch) <= .25 and route is not None):
                observations.append((yaw, mean_error, route))
        if len(observations) < 3:
            return None
        if len({item[2] for item in observations}) != 1:
            return None
        mean_yaw = sum(item[0] for item in observations) / len(observations)
        mean_error = sum(item[1] for item in observations) / len(observations)
        denominator = sum((yaw - mean_yaw) ** 2 for yaw, _, _ in observations)
        if denominator < 1.0:
            return None
        slope = sum((yaw - mean_yaw) * (error - mean_error)
                    for yaw, error, _ in observations) / denominator
        if not math.isfinite(slope) or not .002 <= abs(slope) <= .15:
            return None
        residuals = [abs(error - (mean_error + slope*(yaw-mean_yaw)))
                     for yaw, error, _ in observations]
        if max(residuals, default=1.0) > .12:
            return None
        offsets = [(yaw-self.start_yaw+180) % 360-180 for yaw, _, _ in observations]
        zero_offset = (0.0-self.start_yaw+180) % 360-180
        if not min(offsets)-.2 <= zero_offset <= max(offsets)+.2:
            return None
        self.yaw_calibration_bounds = (min(offsets), max(offsets))
        self.yaw_calibration_pitch = self.start_pitch
        self.yaw_calibration_route = observations[0][2]
        return slope

    def _append_wide_search(self, pitch, yaw):
        """Add one stopped, bounded second-stage sweep beyond the first scan."""
        if self.expanded_search:
            return False

        def same_pose(a, b):
            return (abs(a[0]-b[0]) < .75 and
                    abs(self._wrap_angle(a[1]-b[1])) < .75)

        center = (self.start_pitch, 0.0)
        first_side = self.yaw_direction_hint or 1
        yaw_targets = []
        for side in (first_side, -first_side):
            for magnitude in (14.0, 24.0, 32.0, self.WIDE_YAW_LIMIT_DEG):
                target = (self.start_pitch, side*magnitude)
                if (abs(target[1]) <= self.MAX_ABS_YAW_DEG and
                        not any(same_pose(target, old)
                                for old in self.positions + yaw_targets)):
                    yaw_targets.append(target)

        pitch_targets = []
        first_pitch = self.pitch_direction or 1
        for direction in (first_pitch, -first_pitch):
            for magnitude in (10.0, self.WIDE_PITCH_STEP_DEG):
                target_pitch = max(self.MIN_PITCH_DEG, min(
                    self.MAX_PITCH_DEG, self.start_pitch + direction*magnitude))
                target = (target_pitch, 0.0)
                if (abs(target_pitch-self.start_pitch) <= self.MAX_PITCH_SEARCH_OFFSET_DEG and
                        abs(target_pitch-self.start_pitch) >= .75 and
                        not any(same_pose(target, old)
                                for old in self.positions + pitch_targets)):
                    pitch_targets.append(target)

        if not yaw_targets and not pitch_targets:
            self.expanded_search = True
            return False

        extension = []
        cursor = (pitch, yaw)

        def append_waypoint(target):
            nonlocal cursor
            yaw_delta = self._wrap_angle(target[1]-cursor[1])
            pitch_delta = target[0]-cursor[0]
            steps = max(1, int(math.ceil(abs(yaw_delta)/self.MAX_YAW_STEP_DEG)),
                        int(math.ceil(abs(pitch_delta)/self.MAX_PITCH_STEP_DEG)))
            start_pitch, start_yaw = cursor
            for step in range(1, steps+1):
                waypoint = (start_pitch + pitch_delta*step/steps,
                            self._wrap_angle(start_yaw + yaw_delta*step/steps))
                if not same_pose(cursor, waypoint):
                    extension.append(waypoint)
                    cursor = waypoint

        # Route both extremes through chassis-forward so no single pan exceeds
        # the SDK action step, even when the starting yaw is already off-center.
        append_waypoint(center)
        for target in yaw_targets:
            append_waypoint(target)
            append_waypoint(center)
        for target in pitch_targets:
            append_waypoint(center)
            append_waypoint(target)
            append_waypoint(center)

        if not extension:
            self.expanded_search = True
            return False
        self.expanded_search = True
        self.positions.extend(extension)
        self.reason = 'NO TRACK IN INITIAL SEARCH; EXPANDING GIMBAL RANGE'
        return True

    @staticmethod
    def _wrap_angle(value):
        return (value + 180.0) % 360.0 - 180.0

    def _search_waypoints(self, pitch, yaw, target_pitch, target_yaw):
        """Split any search transition from measured pose, with feedback margin."""
        pitch_delta = target_pitch-pitch
        yaw_delta = self._wrap_angle(target_yaw-yaw)
        steps = max(1,
                    int(math.ceil(abs(pitch_delta)/(self.MAX_PITCH_STEP_DEG-1))),
                    int(math.ceil(abs(yaw_delta)/(self.MAX_YAW_STEP_DEG-1))))
        return [(pitch + pitch_delta*step/steps,
                 self._wrap_angle(yaw + yaw_delta*step/steps))
                for step in range(1, steps+1)]

    def _try_lock_stable_view(self, now, pitch, yaw, result, focused, move):
        """Lock the first stable usable view; allow at most one tiny pan."""
        if (not focused or result is None or not result.valid or result.sharp_turn or
                not self.error_means or self.error_means[-1] is None or
                not self.route_modes or self.route_modes[-1] is None or
                not self.scores or self.scores[-1] < .75 or
                self.route_modes[-1] != getattr(result, 'route', 'normal')):
            return None

        image_error = self.error_means[-1]
        route = self.route_modes[-1]
        gain = None
        reference_yaw = self.start_yaw
        low = high = None
        calibrated = False
        if (self.quick_recovery and self.prior_calibration is not None and
                self._prior_can_use(now, pitch, yaw, route, image_error)):
            reference_yaw, _, gain, low, high, _, _ = self.prior_calibration
            self.uses_prior_calibration = True
            calibrated = True
        else:
            candidate_gain = self._fit_yaw_gain()
            if candidate_gain is not None:
                offset = self._wrap_angle(yaw-self.start_yaw)
                corrected = image_error-candidate_gain*self._wrap_angle(yaw)
                if (abs(pitch-self.start_pitch) <= .5 and
                        self.yaw_calibration_bounds[0]-.2 <= offset <=
                        self.yaw_calibration_bounds[1]+.2 and abs(corrected) <= .35):
                    gain = candidate_gain
                    low, high = self.yaw_calibration_bounds
                    calibrated = True
            if not calibrated and abs(self._wrap_angle(yaw)) <= 1.5:
                # At chassis-forward yaw, no pan compensation is needed.
                self.yaw_gain = None
            elif not calibrated:
                return None

        if calibrated:
            self.yaw_gain = gain
            self.yaw_calibration_bounds = (low, high)
            if self.uses_prior_calibration:
                self.yaw_calibration_pitch = self.prior_calibration[1]
                self.yaw_calibration_route = self.prior_calibration[5]
            else:
                self.yaw_calibration_pitch = self.start_pitch
                self.yaw_calibration_route = route

            corrected = image_error-gain*self._wrap_angle(yaw)
            if (not getattr(result, 'junction', False) and
                    self.micro_adjustments == 0 and abs(corrected) > .10):
                delta = max(-1.25, min(1.25, -.35*corrected/gain))
                current_offset = self._wrap_angle(yaw-reference_yaw)
                target_offset = current_offset+delta
                bounded_offset = max(low, min(high, target_offset))
                delta = bounded_offset-current_offset
                target_yaw = self._wrap_angle(yaw+delta)
                if abs(delta) >= .45 and abs(target_yaw) <= self.MAX_ABS_YAW_DEG:
                    try:
                        action = move(pitch=0, yaw=delta,
                                      pitch_speed=self.MICRO_GIMBAL_SPEED_DPS,
                                      yaw_speed=self.MICRO_GIMBAL_SPEED_DPS)
                    except Exception:
                        self.fault('GIMBAL MICRO-ALIGN FAILED; CHECK GIMBAL')
                        return 'moving'
                    if action is None:
                        self.fault('NO GIMBAL MICRO-ALIGN ACTION; CHECK GIMBAL')
                        return 'moving'
                    self.positions[self.index] = (pitch, target_yaw)
                    self.scores = self.scores[:self.index]
                    self.error_means = self.error_means[:self.index]
                    self.route_modes = self.route_modes[:self.index]
                    self.samples, self.error_samples, self.route_samples = [], [], []
                    self.micro_adjustments = 1
                    self.action = action
                    self.action_started, self.action_completed = now, None
                    self.goal = (pitch, target_yaw)
                    self.state = 'MICRO_MOVE'
                    self._move_valid_frames = 0
                    self._track_seen_during_move = False
                    self.reason = 'TRACK FOUND; ONE SMALL GIMBAL ALIGNMENT'
                    return 'moving'

        self.selected_pitch, self.selected_yaw = pitch, yaw
        self.state, self.reason = 'READY', 'STABLE TRACK LOCKED; AUTO RESUMING'
        return 'ready'

    def update(self, now, pose, pose_time, stationary, fresh_frame, result, focused, move,
               stationary_reason=None, stop_requested=False):
        """Return True only once a best view is confirmed. `move` must be async."""
        if self.state in ('IDLE', 'WAIT_RETRY', 'READY', 'FAULT'):
            return self.state == 'READY'
        if stop_requested:
            self.fault('USER STOPPED PITCH SEARCH; CHECK GIMBAL')
            return False
        if not focused:
            # This bounded view search keeps the chassis commanded at zero.
            # Follow.update still requires window focus before any drive output.
            self.reason = 'GIMBAL SEARCH; CHASSIS HELD STOPPED'
            if self.state == 'ALIGN_START':
                return False
        if pose is None:
            self.fault('GIMBAL ANGLE FEEDBACK STALE; CHECK CONNECTION')
            return False
        if not stationary:
            if self.state in ('MOVE', 'FINAL_MOVE', 'MICRO_MOVE', 'ALIGN_MOVE', 'RECENTER_MOVE') and now-self.action_started > 4:
                self.fault('GIMBAL ACTION TIMEOUT; MAY STILL BE MOVING')
                return False
            if self.stationary_lost_at is None:
                self.stationary_lost_at = now
            if now - self.stationary_lost_at <= STOP_FEEDBACK_GRACE_S:
                if self.state == 'SAMPLE':
                    self.sample_started = now
                    self.samples, self.error_samples, self.route_samples = [], [], []
                self.reason = stationary_reason or 'WAITING FOR STOP FEEDBACK'
                return False
            self.fault(stationary_reason or 'CHASSIS STOP NOT CONFIRMED')
            return False
        self.stationary_lost_at = None
        pitch, yaw = pose[:2]
        if self.state in ('ALIGN_START', 'ALIGN_MOVE'):
            yaw_delta = (yaw-self.align_yaw+180) % 360-180
            if (not math.isfinite(pitch) or not math.isfinite(yaw) or
                    not self.ALIGN_MIN_PITCH_DEG-1 <= pitch <= self.ALIGN_TARGET_PITCH_DEG+1 or
                    abs(yaw_delta) > 2 or
                    abs((yaw+180) % 360-180) > self.MAX_ABS_YAW_DEG):
                self.fault('GIMBAL OUTSIDE ALIGNMENT RANGE')
                return False
            if self.state == 'ALIGN_START':
                try:
                    self.action = move(pitch=self.ALIGN_TARGET_PITCH_DEG-pitch,
                                       yaw=0,
                                       pitch_speed=self.MICRO_GIMBAL_SPEED_DPS,
                                       yaw_speed=self.MICRO_GIMBAL_SPEED_DPS)
                except Exception:
                    self.fault('GIMBAL ALIGN COMMAND FAILED; CHECK GIMBAL')
                    return False
                if self.action is None:
                    self.fault('NO GIMBAL ALIGN ACTION; CHECK GIMBAL')
                    return False
                self.action_started, self.action_completed = now, None
                self.goal = (self.ALIGN_TARGET_PITCH_DEG, yaw)
                self.state = 'ALIGN_MOVE'
                return False
            if now-self.action_started > 4:
                self.fault('GIMBAL ACTION TIMEOUT; MAY STILL BE MOVING')
                return False
            self.reason = 'GIMBAL ALIGN: WAITING FOR ACTION FEEDBACK'
            if not self.action.is_completed:
                return False
            if not self.action.has_succeeded:
                if (getattr(self.action, 'has_failed', False) or
                        getattr(self.action, 'state', '') in ('action_failed', 'action_exception', 'action_rejected')):
                    self.fault('GIMBAL ALIGN ACTION FAILED; CHECK GIMBAL')
                else:
                    self.reason = 'GIMBAL ALIGN: WAITING FOR ACTION SUCCESS'
                return False
            if self.action_completed is None:
                self.action_completed = now
                return False
            if (pose_time is None or pose_time <= self.action_completed or
                    abs(pitch-self.ALIGN_TARGET_PITCH_DEG) > 1):
                self.reason = 'GIMBAL ALIGN: WAITING FOR TARGET POSE'
                return False
            self.action = None
            self.state = 'IDLE'
            self.start(pose, now, True, self.scan_on_uncertain,
                       self.quick_recovery, self.pitch_direction,
                       prior_calibration=self.prior_calibration,
                       yaw_direction_hint=self.yaw_direction_hint,
                       recenter_first=self.recenter_first)
            return False
        if self.state in ('RECENTER_START', 'RECENTER_MOVE'):
            if (not all(math.isfinite(v) for v in (pitch, yaw)) or
                    not self.MIN_PITCH_DEG-1 <= pitch <= self.MAX_PITCH_DEG+1 or
                    abs(self._wrap_angle(yaw)) > self.MAX_ABS_YAW_DEG+1):
                self.fault('GIMBAL OUTSIDE RECENTER LIMIT')
                return False
            if self.state == 'RECENTER_START':
                if not focused:
                    self.reason = 'CLICK VIDEO TO CONTINUE CAMERA ALIGNMENT'
                    return False
                goal_pitch, goal_yaw = self._search_waypoints(pitch, yaw, pitch, 0.0)[0]
                try:
                    self.action = move(pitch=0, yaw=self._wrap_angle(goal_yaw-yaw),
                                       pitch_speed=self.SEARCH_GIMBAL_SPEED_DPS,
                                       yaw_speed=self.SEARCH_GIMBAL_SPEED_DPS)
                except Exception:
                    self.fault('GIMBAL RECENTER COMMAND FAILED')
                    return False
                if self.action is None:
                    self.fault('NO GIMBAL RECENTER ACTION')
                    return False
                self.goal = (goal_pitch, goal_yaw)
                self.action_started, self.action_completed = now, None
                self.state = 'RECENTER_MOVE'
                self.reason = 'POSE RECOVERY: CENTERING CAMERA; CHASSIS STOPPED'
                return False
            if now-self.action_started > 4:
                self.fault('GIMBAL RECENTER TIMEOUT; MAY STILL BE MOVING')
                return False
            if not self.action.is_completed:
                return False
            if not self.action.has_succeeded:
                if (getattr(self.action, 'has_failed', False) or
                        getattr(self.action, 'state', '') in
                        ('action_failed', 'action_exception', 'action_rejected')):
                    self.fault('GIMBAL RECENTER FAILED')
                return False
            if self.action_completed is None:
                self.action_completed = now
                return False
            if (pose_time is None or pose_time <= self.action_completed or
                    abs(pitch-self.goal[0]) > 1 or
                    abs(self._wrap_angle(yaw-self.goal[1])) > 1):
                self.reason = 'POSE RECOVERY: WAITING FOR CONFIRMED TARGET POSE'
                return False
            self.action = None
            if abs(self._wrap_angle(yaw)) > 1.5:
                self.state = 'RECENTER_START'
                return False
            self.state = 'IDLE'
            self.start(pose, now, True, scan_on_uncertain=True,
                       quick_recovery=True, prior_calibration=self.prior_calibration,
                       yaw_direction_hint=self.yaw_direction_hint)
            return False
        # Compare with the last confirmed waypoint, not the search-start yaw.
        # Wide sweeps intentionally move farther than one action from start;
        # each individual command is already bounded by MAX_YAW_STEP_DEG.
        yaw_delta = (yaw-self.yaw+180) % 360-180
        if (not math.isfinite(pitch) or not math.isfinite(yaw) or
                pitch < self.MIN_PITCH_DEG - 1 or pitch > self.MAX_PITCH_DEG + 1 or
                abs(pitch-self.reference) > self.MAX_PITCH_SEARCH_OFFSET_DEG + 1.0 or
                abs(yaw_delta) > self.MAX_YAW_STEP_DEG + 4.0 or
                abs((yaw + 180) % 360 - 180) > self.MAX_ABS_YAW_DEG + 1):
            self.fault('GIMBAL OUTSIDE SEARCH LIMIT')
            return False
        if self.state in ('MOVE', 'FINAL_MOVE', 'MICRO_MOVE'):
            if now-self.action_started > 4:
                self.fault('GIMBAL ACTION TIMEOUT; MAY STILL BE MOVING')
                return False
            if focused and fresh_frame and self._is_single_edge(result):
                self._saw_single_edge_during_move = True
                self._move_valid_frames = 0
            elif (focused and fresh_frame and
                  self._executable_candidate(result)):
                self._remember_candidate(result, yaw, now, pitch)
                if self._saw_single_edge_during_move:
                    self._dual_after_single_edge = True
                self._move_valid_frames += 1
                if self._move_valid_frames >= self.EARLY_TRACK_FRAMES:
                    self._track_seen_during_move = True
            else:
                self._move_valid_frames = 0
            if self._track_seen_during_move and self.action is not None:
                self.reason = 'TRACK CANDIDATE SEEN; FINISHING SHORT GIMBAL MOVE'
            else:
                self.reason = ('WIDE GIMBAL SEARCH: WAITING FOR ACTION FEEDBACK'
                               if self.expanded_search else
                               'GIMBAL SEARCH: WAITING FOR ACTION FEEDBACK')
            if not self.action.is_completed:
                if self._track_seen_during_move:
                    self.reason = 'TRACK CANDIDATE SEEN; FINISHING SHORT GIMBAL MOVE'
                return False
            if not self.action.has_succeeded:
                if (getattr(self.action, 'has_failed', False) or
                        getattr(self.action, 'state', '') in ('action_failed', 'action_exception', 'action_rejected')):
                    self.fault('GIMBAL ACTION FAILED; CHECK GIMBAL')
                else:
                    self.reason = 'GIMBAL SEARCH: WAITING FOR ACTION SUCCESS'
                return False
            if self.action_completed is None:
                self.action_completed = now
                return False
            if pose_time is None or pose_time <= self.action_completed:
                self.reason = 'GIMBAL SEARCH: WAITING FOR FRESH POSE'
                return False
            goal_pitch, goal_yaw = self.goal
            goal_yaw_error = (yaw-goal_yaw+180) % 360-180
            if abs(pitch-goal_pitch) > 1.0 or abs(goal_yaw_error) > 1.0:
                self.reason = 'GIMBAL SEARCH: WAITING FOR TARGET POSE'
                return False  # wait for observed angle until timeout
            if self._track_seen_during_move and not fresh_frame:
                self.reason = 'TRACK FRAME LATCHED; WAITING FOR FRESH POST-MOVE IMAGE'
                return False
            completed_state = self.state
            # The next segment's safety check is relative to this reached
            # waypoint. Without advancing this reference, a legal wide scan
            # falsely faults once cumulative yaw exceeds one segment.
            self.yaw = yaw
            track_seen = self._track_seen_during_move
            track_frames = self._move_valid_frames
            self.action = None
            self._track_seen_during_move = False
            self._move_valid_frames = 0
            if (completed_state != 'MICRO_MOVE' and
                    self._dual_after_single_edge and not self._side_bias_done and
                    self._start_side_bias(pitch, yaw, result, now, move)):
                return False
            if completed_state == 'FINAL_MOVE':
                if self._early_track_handoff(pitch, yaw, result, fresh_frame,
                                             now, track_seen, track_frames):
                    return True
                self.selected_pitch = self.goal[0]
                self.selected_yaw = goal_yaw
                self.state = 'READY'
                self.reason = 'GIMBAL READY; AUTO STARTING'
                return True
            if completed_state == 'MICRO_MOVE' or track_seen:
                if self._early_track_handoff(pitch, yaw, result, fresh_frame,
                                             now, track_seen, track_frames):
                    return True
                self.positions[self.index] = (pitch, yaw)
                self.state = 'SAMPLE'
                self.samples, self.error_samples, self.route_samples = [], [], []
                self.sample_started = now
                self.reason = ('MICRO-ALIGN COMPLETE; CONFIRMING TRACK'
                               if completed_state == 'MICRO_MOVE' else
                               'TRACK FOUND; STOPPING SEARCH AND CONFIRMING')
                return False
            self.state, self.samples, self.error_samples, self.route_samples, self.sample_started = (
                'SAMPLE', [], [], [], now)
            return False
        if self.state == 'SAMPLE':
            if not focused:
                self.sample_started = now
                self.samples, self.error_samples, self.route_samples = [], [], []
                self.reason = 'CLICK VIDEO TO CONTINUE VIEW SEARCH'
                return False
            if now-self.sample_started > 4:
                self.state = 'WAIT_RETRY'
                self.reason = 'INSUFFICIENT NEW VIDEO FRAMES; STOPPED; PRESS R'
                return False
            if not fresh_frame or result is None:
                return False
            usable = result.valid and not result.sharp_turn
            self.samples.append(result.confidence if usable else 0.0)
            image_error = getattr(result, 'error', None)
            self.error_samples.append(
                float(image_error) if usable and image_error is not None and
                math.isfinite(image_error) else None)
            self.route_samples.append(getattr(result, 'route', 'normal') if usable else None)
            if len(self.samples) < self.sample_count_target:
                return False
            window_samples = self.samples[-self.sample_count_target:]
            stable = [v for v in window_samples if v > 0]
            if len(stable) < 3 and len(self.samples) < MAX_VIEW_SAMPLES:
                self.reason = 'WAITING FOR STABLE VIEW'
                return False
            self.scores.append(sum(stable)/len(window_samples) if len(stable) >= 3 else 0.0)
            errors = [value for value in self.error_samples[-self.sample_count_target:] if value is not None]
            self.error_means.append(sum(errors)/len(errors) if len(errors) >= 3 else None)
            routes = [value for value in self.route_samples[-self.sample_count_target:] if value is not None]
            dominant_route = max(set(routes), key=routes.count) if routes else None
            self.route_modes.append(
                dominant_route if routes.count(dominant_route) >= 3 else None)
            if (self.baseline_only and (self.scores[0] < .6 or
                    self.error_means[0] is None or self.route_modes[0] is None or
                    getattr(result, 'junction', False) or not self._prior_can_use(
                        now, pitch, yaw, self.route_modes[0], self.error_means[0]))):
                # The previous calibrated pose no longer sees a stable lane.
                # Fall back to the normal bounded search while still stopped.
                self.state = 'IDLE'
                self.start(pose, now, True, scan_on_uncertain=True,
                           quick_recovery=True, pitch_direction_hint=self.pitch_direction,
                           prior_calibration=self.prior_calibration,
                           yaw_direction_hint=self.yaw_direction_hint)
                self.reason = 'BASELINE NOT STABLE; SCANNING GIMBAL VIEW'
                return False
            lock_decision = self._try_lock_stable_view(
                now, pitch, yaw, result, focused, move)
            if lock_decision == 'ready':
                return True
            if lock_decision == 'moving':
                return False
            if self.baseline_only:
                # A stable baseline already covered by a fresh prior calibration
                # needs no second sweep. Restore that measured mapping and resume.
                (_, reference_pitch, gain, low, high, route, _) = self.prior_calibration
                self.yaw_gain = gain
                self.yaw_calibration_bounds = (low, high)
                self.yaw_calibration_pitch = reference_pitch
                self.yaw_calibration_route = route
                self.selected_pitch, self.selected_yaw = pitch, yaw
                self.uses_prior_calibration = True
                self.state, self.reason = 'READY', 'STABLE CALIBRATED BASELINE; AUTO RESUMING'
                return True
            if (self.index == 0 and self.scores[0] <= 0 and
                    not self.scan_on_uncertain):
                # No gimbal command has been issued at the baseline. Require an
                # explicit new key press; never restart or move automatically.
                self.state = 'WAIT_RETRY'
                self.reason = 'VIEW UNCERTAIN: CHECK VIEW; RELEASE AND PRESS R TO RETRY'
                return False
            self.index += 1
            if self.index < len(self.positions):
                goal_pitch, goal_yaw = self.positions[self.index]
                next_state = 'MOVE'
            else:
                best = None
                self.yaw_gain = self._fit_yaw_gain()
                if self.yaw_gain is None:
                    # Steering from a yawed camera needs a measured angle-to-image
                    # mapping. Without one, only accept views at the start yaw.
                    centered = [i for i, (_, candidate_yaw) in enumerate(self.positions)
                                if abs((candidate_yaw+180) % 360-180) <= 1.5
                                and self.scores[i] > 0]
                    if not centered:
                        if self._append_wide_search(pitch, yaw):
                            goal_pitch, goal_yaw = self.positions[self.index]
                            next_state = 'MOVE'
                        else:
                            # The expanded sweep is also finite. Wait for an
                            # explicit retry instead of repeating the same scan.
                            self.state = 'WAIT_RETRY'
                            self.reason = 'NO TRACK IN WIDE SEARCH; STOPPED; PRESS R TO RETRY'
                            return False
                    else:
                        best = max(centered, key=lambda i: self.scores[i])
                else:
                    usable_views = [i for i, (candidate_pitch, candidate_yaw) in
                                    enumerate(self.positions) if self.scores[i] > 0 and
                                    (abs((candidate_yaw+180) % 360-180) <= 1.5 or
                                     (abs(candidate_pitch-self.start_pitch) <= .5 and
                                      self.yaw_calibration_bounds[0]-.2 <=
                                      (candidate_yaw-self.start_yaw+180) % 360-180 <=
                                      self.yaw_calibration_bounds[1]+.2))]
                    if not usable_views:
                        self.fault('NO VALID CALIBRATED VIEW; CHECK CAMERA')
                        return False
                    best = max(usable_views, key=lambda i: self.scores[i])
                if best is not None and self.scores[best] <= 0:
                    self.fault('NO RELIABLE VIEW; MANUAL CHECK REQUIRED')
                    return False
                if best is not None and not self.quick_recovery:
                    pitch_indices = [i for i, (candidate_pitch, candidate_yaw) in
                                     enumerate(self.positions)
                                     if abs((candidate_yaw-self.start_yaw+180) % 360-180) <= .25]
                    pitch_best = max(pitch_indices, key=lambda i: self.scores[i])
                    offset = self.positions[pitch_best][0] - self.start_pitch
                    self.pitch_direction = (1 if offset > 0 else -1) if (
                        offset and self.scores[pitch_best] > self.scores[0] + .05) else 0
                if best is not None:
                    goal_pitch, goal_yaw = self.positions[best]
                    goal_yaw_error = (goal_yaw-yaw+180) % 360-180
                    if abs(goal_pitch-pitch) <= 1.0 and abs(goal_yaw_error) <= 1.0:
                        self.selected_pitch, self.selected_yaw = goal_pitch, goal_yaw
                        self.state, self.reason = 'READY', 'GIMBAL READY; AUTO STARTING'
                        return True
                    # The best view may be on the far side of the expanded
                    # sweep. Return through bounded intermediate poses instead
                    # of issuing one long pan that the safety check rejects.
                    pitch_delta = goal_pitch-pitch
                    yaw_delta = (goal_yaw-yaw+180) % 360-180
                    steps = max(1,
                                int(math.ceil(abs(yaw_delta)/self.MAX_YAW_STEP_DEG)),
                                int(math.ceil(abs(pitch_delta)/self.MAX_PITCH_STEP_DEG)))
                    if steps > 1:
                        waypoints = []
                        for step in range(1, steps+1):
                            waypoints.append((
                                pitch + pitch_delta*step/steps,
                                self._wrap_angle(yaw + yaw_delta*step/steps)))
                        self.positions.extend(waypoints)
                        goal_pitch, goal_yaw = waypoints[0]
                        next_state = 'MOVE'
                    else:
                        next_state = 'FINAL_MOVE'
            if not self.MIN_PITCH_DEG <= goal_pitch <= self.MAX_PITCH_DEG:
                self.fault('GIMBAL PITCH TARGET OUTSIDE SEARCH LIMIT')
                return False
            if (abs(self._wrap_angle(goal_yaw)) > self.MAX_ABS_YAW_DEG or
                    abs(goal_pitch-self.reference) > self.MAX_PITCH_SEARCH_OFFSET_DEG):
                self.fault('GIMBAL TARGET OUTSIDE SEARCH LIMIT')
                return False
            # All paths (initial scan, expanded scan, selected-view return)
            # pass this dispatch point. Recompute from fresh measured angles;
            # precomputed waypoints alone do not account for pose tolerance.
            waypoints = self._search_waypoints(pitch, yaw, goal_pitch, goal_yaw)
            if len(waypoints) > 1:
                if next_state == 'FINAL_MOVE':
                    self.positions[self.index:self.index] = waypoints
                else:
                    self.positions[self.index:self.index] = waypoints[:-1]
                goal_pitch, goal_yaw = waypoints[0]
                next_state = 'MOVE'
            delta_pitch = goal_pitch-pitch
            delta_yaw = self._wrap_angle(goal_yaw-yaw)
            if abs(delta_pitch) > self.MAX_PITCH_STEP_DEG:
                self.fault('GIMBAL PITCH STEP OUTSIDE SEARCH LIMIT')
                return False
            if abs(delta_yaw) > self.MAX_YAW_STEP_DEG:
                self.fault('GIMBAL YAW STEP OUTSIDE SEARCH LIMIT')
                return False
            try:
                self.action = move(pitch=delta_pitch, yaw=delta_yaw,
                                   pitch_speed=self.SEARCH_GIMBAL_SPEED_DPS,
                                   yaw_speed=self.SEARCH_GIMBAL_SPEED_DPS)
            except Exception:
                self.fault('GIMBAL COMMAND FAILED; CHECK GIMBAL')
                return False
            if self.action is None:
                self.fault('NO GIMBAL ACTION; CHECK GIMBAL')
                return False
            goal = (goal_pitch, goal_yaw)
            self.action_started, self.action_completed, self.goal, self.state = now, None, goal, next_state
        return False
