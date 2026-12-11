"""Continuous follow state machine. No SDK, GUI, or network calls."""
import math
from collections import deque
from track_state import wrap, blocked
from boundary_bend import BoundaryPan

def clip(value, limit):
    return max(-limit, min(limit, value))

class ContinuousFollower:
    """Keep forward camera geometry while driving; search only when stopped."""
    def __init__(self, speed=.30, pitch=-16.0, turn_sign=1, path_tracker=None,
                 black_line_hold_s=3.0, black_line_action=None,
                 max_black_line_stops=5, black_line_max_distance_m=11.0):
        if not .03 <= speed <= 1.5 or not -25 <= pitch <= -5 or turn_sign not in (-1, 1):
            raise ValueError('invalid follow settings')
        self.speed, self.pitch, self.turn_sign = speed, pitch, turn_sign
        self.path_tracker = path_tracker
        self.black_line_hold_s = max(0., float(black_line_hold_s))
        self.black_line_action = black_line_action
        self.max_black_line_stops = max(0, int(max_black_line_stops))
        self.black_line_max_distance_m = max(0., float(black_line_max_distance_m))
        self.boundary_pan = BoundaryPan()
        self.active = False
        self.state = 'STOPPED'
        self.reason = 'CLICK VIDEO AND PRESS R'
        self.last_tick = None
        self.output = (0., 0., 0.)
        self.last_good = None
        self.filtered_error = None
        self.last_visual_time = None
        self.last_steer = 0.
        self.started = 0.
        self.target_world_yaw = None
        self.target_body_yaw = None
        self.target_world_pitch = None
        self.stop_since = None
        self.waypoints = []
        self.scan_index = 0
        self.waypoint_since = 0.
        self.pose_progress_time = None
        self.pose_progress = None
        self.preferred_side = 1
        self.bend_history = deque(maxlen=5)
        self.search_hint_history = deque(maxlen=5)
        self.small_search_count = 0
        self.search_inferred_count = 0
        self.search_inferred_direction = 0
        self.search_pending_result = None
        self.search_pending_time = None
        self.straight_candidate_count = 0
        self.straight_candidate_side = 0
        self.straight_recovery_origin = None
        self.straight_recovery_started = None
        self.straight_recovery_side = 0
        self.memory_distance = 0.
        self.memory_rotation = 0.
        self.last_odom = None
        self.feedback_lost_at = None
        self.pitch_trial = None
        self.pitch_hint = 0
        self.pitch_hint_frames = 0
        self.pitch_next_trial = 0.
        self.pitch_settle_until = 0.
        self.pitch_status = 'HOLD'
        self.view_drift_since = None
        self.search_origin = None
        self.acquired = None
        self.last_gimbal_pose = None
        self.last_gimbal_sample_time = None
        self.gimbal_rates = (0., 0., 0., 0.)
        self.forced_turn_count = 0
        self.forced_turn_last_time = None
        self.forced_turn_direction = 0
        self.forced_turn_started = None
        self.forced_turn_until = 0.
        self.forced_turn_cooldown_until = 0.
        self.forced_turn_yaw_origin = None
        self.turn_command_history = deque(maxlen=8)
        self.turn_continuation = None
        self.corner_votes = deque(maxlen=5)
        self.corner_direction = 0
        self.corner_last_seen = None
        self.corner_target_yaw = None
        self.corner_origin = None
        self.corner_blocked_count = 0
        self.corner_approach_origin = None
        self.corner_approach_started = None
        self.junction_straight_seen = False
        self.junction_left_votes = deque(maxlen=5)
        self.junction_tip_samples = deque(maxlen=8)
        self.junction_straight_heading = None
        self.junction_uncertain_since = None
        self.post_junction_left_origin = None
        self.post_junction_left_started = None
        self.corner_exit_origin = None
        self.corner_exit_started = None
        self.last_corner_turn_done = None
        self.last_corner_turn_origin = None
        self.route_policy = 'straight_left'
        self.recent_junction_time = None
        self.junction_left_approach_mode = None
        self.search_left_phase_end = 0
        self.search_side_edge_count = 0
        self.search_side_edge_sign = 0
        self.search_verify_since = None
        self.search_verify_block_index = -1
        self.align_initial_angle = 0.
        self.start_left_turn_completed = False
        self.launched_from_start = False
        self.straight_junction_pass_until = 0.
        self.start_yaw = None
        self.total_distance_m = 0.0
        self.prev_odom_xy = None
        self.finish_bay_hits = 0
        self.finish_origin = None
        self.finish_heading = None
        self.finish_target_yaw = None
        self.finish_align_origin_yaw = None
        self.finish_align_started = None
        self.finish_align_good_hits = 0
        self.finish_fb_err_filtered = None
        self.finish_lat_speed = 0.0
        self.finish_started = None
        self.finish_wall_hits = 0
        self.finish_wall_seen_hits = 0
        self.finish_wall_anchor_traveled = None
        self.finish_blocked_hits = 0
        self.black_line_hits = 0
        self.black_line_stop_started = None
        self.black_line_stop_origin = None
        self.last_black_line_done = None
        self.last_black_line_origin = None
        self.black_line_stop_count = 0
        self.last_stationary = False

    @property
    def black_line_scan_enabled(self):
        """Scan for black stop-lines only on the outbound leg (up to 5 stops)."""
        if self.black_line_hold_s <= 0. and self.black_line_action is None:
            return False
        if self.black_line_stop_count >= self.max_black_line_stops:
            return False
        if self.route_policy == 'finish_right':
            return False
        if (self.black_line_max_distance_m > 0. and
                self.total_distance_m >= self.black_line_max_distance_m):
            return False
        if self.state in ('FINISH_APPROACH', 'FINISH_ALIGN', 'FINISH_PARKED'):
            return False
        return True

    def _black_line_cooldown_active(self, now, odometry):
        """Prevent re-triggering on the same black tape right after resuming."""
        if self.last_black_line_done is None:
            return False
        elapsed = now - self.last_black_line_done
        if elapsed < 2.0:
            return True
        if (self.last_black_line_origin is not None and odometry is not None and
                elapsed < 8.0):
            dist = math.hypot(odometry[0] - self.last_black_line_origin[0],
                              odometry[1] - self.last_black_line_origin[1])
            if dist < .70:
                return True
        return False

    def _step_black_line_task(self, now, pose, odometry, result):
        """Run the stationary task at a black line.

        Default behavior holds stationary for ``black_line_hold_s`` seconds.
        When a target-aiming/firing hook is later supplied via
        ``black_line_action``, it can command gimbal pan/pitch and fire while
        keeping the chassis stopped, returning ``(done, gimbal_cmd, reason)``.
        """
        if self.black_line_action is not None:
            return self.black_line_action(self, now, pose, odometry, result)
        started = now if self.black_line_stop_started is None else self.black_line_stop_started
        elapsed = max(0., now - started)
        remaining = max(0., self.black_line_hold_s - elapsed)
        done = elapsed >= self.black_line_hold_s
        reason = 'BLACK LINE #{} - HOLD {:.1f}S'.format(
            self.black_line_stop_count, remaining)
        return done, self._servo(pose, self.pitch, 0.), reason

    def _left_junction_priority(self, now):
        """Return True only inside an active non-finish_right junction context.

        Regular straight/curved driving and right-angle corners outside a
        junction are never constrained by this flag.
        """
        if self.route_policy == 'finish_right':
            return False
        recent_junction = (self.recent_junction_time is not None and
                           0 <= now-self.recent_junction_time <= 3.0)
        return (recent_junction or
                self.post_junction_left_origin is not None or
                self.corner_exit_origin is not None)

    @staticmethod
    def usable(result, observed_only=False):
        if result is None or blocked(result):
            return False
        error = getattr(result, 'error', None)
        if (error is None or not math.isfinite(error) or abs(error) > 1 or
                getattr(result, 'confidence', 0.) < .6):
            return False
        reason = getattr(result, 'reason', '')
        inferred = reason.startswith(('single-edge estimate:',
                                      'single-boundary estimate:',
                                      'single-boundary curve:',
                                      'dense-boundary curve:',
                                      'repaired gap:',
                                      'interpolated gap:', 'trajectory memory:',
                                      'two-row continuation:'))
        if observed_only:
            return not inferred
        return result.valid or not reason.startswith(('repaired gap:', 'interpolated gap:'))

    def _searchable_single_boundary_curve(self, result, pose=None):
        if (self.path_tracker is not None and self.path_tracker.mode == 'ground'):
            return False
        if result is None or (self.route_policy != 'finish_right' and
                              getattr(result, 'front_blocked', False)):
            # Never reacquire a forward-blocked view from SEARCH, or the
            # controller immediately brakes on the next FOLLOW tick and loops.
            return False
        if (pose is not None and
                getattr(result, 'straight_boundary_confidence', 0.) >= .72 and
                not getattr(result, 'sharp_turn', False) and
                abs(wrap(pose[1])) > 5):
            # A straight edge seen during a yaw sweep is not a chassis turn
            # target. Return the camera to the forward view before resuming.
            return False
        sharp_boundary_supported = (
            getattr(result, 'sharp_turn', False) and
            getattr(result, 'boundary_bend', 0) in (-1, 1) and
            getattr(result, 'boundary_bend_strength', 0.) >= .55 and
            getattr(result, 'error', None) is not None and
            math.isfinite(result.error) and abs(result.error) <= 1)
        return (getattr(result, 'reason', '').startswith(
                    ('single-boundary curve:', 'dense-boundary curve:')) and
                getattr(result, 'confidence', 0.) >= .72 and
                len(getattr(result, 'centers', ())) == 3 and
                (self.usable(result) or sharp_boundary_supported))

    def _searchable_straight_boundary(self, result, pose):
        if (self.path_tracker is not None and self.path_tracker.mode == 'ground'):
            return False
        if result is None or (self.route_policy != 'finish_right' and
                              getattr(result, 'front_blocked', False)):
            return False
        route = getattr(result, 'route', 'normal')
        route_is_straight = route in ('normal', 'straight',
                                      'start_left_straight',
                                      'finish_right_straight')
        return (not result.valid and not blocked(result) and
                not getattr(result, 'junction', False) and
                not getattr(result, 'sharp_turn', False) and
                route_is_straight and
                getattr(result, 'straight_boundary_confidence', 0.) >= .72 and
                getattr(result, 'straight_boundary_side', 0) in (-1, 1) and
                abs(wrap(pose[1])) <= 5)

    def stop(self, reason='STOPPED - PRESS R TO START'):
        self.boundary_pan.reset()
        if self.path_tracker is not None:
            self.path_tracker.reset()
        if self.pitch_trial is not None:
            self.pitch = self.pitch_trial['previous']
        self.active = False
        self.state, self.reason = 'STOPPED', reason
        self.output = (0., 0., 0.)
        self.last_good = self.filtered_error = self.last_visual_time = None
        self.target_body_yaw = self.target_world_yaw = None
        self.feedback_lost_at = None
        self.pitch_trial = None
        self.pitch_hint = self.pitch_hint_frames = 0
        self.pitch_status = 'HOLD'
        self.view_drift_since = None
        self.acquired = None
        self.bend_history.clear()
        self.search_hint_history.clear()
        self.search_inferred_count = 0
        self.search_inferred_direction = 0
        self.search_pending_result = None
        self.search_pending_time = None
        self.straight_candidate_count = 0
        self.straight_candidate_side = 0
        self.straight_recovery_origin = None
        self.straight_recovery_started = None
        self.straight_recovery_side = 0
        self.preferred_side = 1
        self.forced_turn_count = 0
        self.forced_turn_last_time = None
        self.forced_turn_direction = 0
        self.forced_turn_started = None
        self.forced_turn_until = 0.
        self.forced_turn_cooldown_until = 0.
        self.forced_turn_yaw_origin = None
        self.turn_command_history.clear()
        self.turn_continuation = None
        self.corner_votes.clear()
        self.corner_direction = 0
        self.corner_last_seen = None
        self.corner_target_yaw = self.corner_origin = None
        self.corner_blocked_count = 0
        self.corner_approach_origin = None
        self.corner_approach_started = None
        self.junction_straight_seen = False
        self.junction_left_votes.clear()
        self.junction_tip_samples.clear()
        self.junction_straight_heading = None
        self.junction_uncertain_since = None
        self.post_junction_left_origin = None
        self.post_junction_left_started = None
        self.corner_exit_origin = None
        self.corner_exit_started = None
        self.last_corner_turn_done = None
        self.last_corner_turn_origin = None
        self.recent_junction_time = None
        self.junction_left_approach_mode = None
        self.search_left_phase_end = 0
        self.search_side_edge_count = 0
        self.search_side_edge_sign = 0
        self.search_verify_since = None
        self.search_verify_block_index = -1
        self.align_initial_angle = 0.
        self.start_left_turn_completed = False
        self.launched_from_start = False
        self.straight_junction_pass_until = 0.
        self.start_yaw = None
        self.total_distance_m = 0.0
        self.prev_odom_xy = None
        self.finish_bay_hits = 0
        self.finish_origin = None
        self.finish_heading = None
        self.finish_target_yaw = None
        self.finish_align_origin_yaw = None
        self.finish_align_started = None
        self.finish_align_good_hits = 0
        self.finish_fb_err_filtered = None
        self.finish_lat_speed = 0.0
        self.finish_started = None
        self.finish_wall_hits = 0
        self.finish_wall_seen_hits = 0
        self.finish_wall_anchor_traveled = None
        self.finish_blocked_hits = 0
        self.black_line_hits = 0
        self.black_line_stop_started = None
        self.black_line_stop_origin = None
        self.last_black_line_done = None
        self.last_black_line_origin = None
        self.black_line_stop_count = 0
        self.last_stationary = False
        if self.black_line_action is not None and hasattr(self.black_line_action, 'reset'):
            self.black_line_action.reset()
        return self.output, (0., 0.)

    def _set_state(self, state, now, reason):
        self.state, self.started, self.reason = state, now, reason
        # Each state starts a fresh gimbal-progress window. A pose timestamp
        # left over from alignment can otherwise make SEARCH report a stall
        # before its first command has had a chance to move the gimbal.
        self.pose_progress = self.pose_progress_time = None

    def _forced_turn_assist(self, result, now, odometry):
        """Briefly assist a clearly measured large bend; never guess direction."""
        if result is None or result.junction:
            self.forced_turn_count = 0
            self.forced_turn_last_time = None
            self.forced_turn_direction = 0
            self.forced_turn_started = None
            self.forced_turn_until = 0.
            return 0

        boundary_direction = getattr(result, 'boundary_bend', 0)
        boundary_strength = getattr(result, 'boundary_bend_strength', 0.)
        boundary_strong = (boundary_direction in (-1, 1) and
                           math.isfinite(boundary_strength) and
                           boundary_strength >= .55)
        observed_valid = (result.valid and
                          self.usable(result, observed_only=True))
        if ((getattr(result, 'sharp_turn', False) and not boundary_strong) or
                (not observed_valid and not boundary_strong)):
            self.forced_turn_count = 0
            self.forced_turn_last_time = None
            self.forced_turn_direction = 0
            self.forced_turn_started = None
            self.forced_turn_until = 0.
            return 0

        centers = getattr(result, 'centers', ())
        if len(centers) != 3:
            geometry_direction = 0
            geometry_strong = False
        else:
            far, middle, near = centers
            first, second = middle-far, near-middle
            same_side = first*second > 0
            geometry_direction = (1 if far > near else -1) if same_side else 0
            height, width = result.overlay.shape[:2]
            lateral = abs(near-far)*width
            forward = .20*height
            angle = math.atan2(lateral, max(1., forward))
            geometry_strong = (same_side and lateral >= width*.10 and
                               angle >= math.radians(24) and
                               (getattr(result, 'far_scan_adaptive', False) or
                                abs(getattr(result, 'curvature', 0.)) >= .20))
        if (geometry_direction and boundary_strong and
                boundary_direction != geometry_direction):
            direction = 0
        elif boundary_strong:
            direction = boundary_direction
        elif observed_valid and geometry_strong:
            direction = geometry_direction
        else:
            direction = 0

        if direction == 0:
            self.forced_turn_count = 0
            self.forced_turn_last_time = None
            self.forced_turn_until = 0.
            self.forced_turn_started = None
            self.forced_turn_yaw_origin = None
            return 0

        if (self.forced_turn_last_time is None or
                now-self.forced_turn_last_time > .25 or
                direction != self.forced_turn_direction):
            self.forced_turn_count = 1
            self.forced_turn_until = 0.
            self.forced_turn_direction = direction
            self.forced_turn_started = None
        else:
            self.forced_turn_count += 1
        self.forced_turn_last_time = now

        if (self.forced_turn_count >= 2 and now >= self.forced_turn_cooldown_until):
            if self.forced_turn_started is None:
                self.forced_turn_started = now
                self.forced_turn_yaw_origin = odometry[2]
            rotation = abs(wrap(odometry[2]-self.forced_turn_yaw_origin))
            if now-self.forced_turn_started <= 4.0 and rotation <= 105:
                self.forced_turn_until = now+.20
            else:
                self.forced_turn_until = 0.
                self.forced_turn_cooldown_until = now+2.0
                self.forced_turn_started = None
                self.forced_turn_yaw_origin = None
                self.forced_turn_count = 0
                return 0
        return self.forced_turn_direction if now <= self.forced_turn_until else 0

    def _servo(self, pose, pitch, yaw):
        micro = self.state in ('FOLLOW', 'COAST')
        yaw_cap = 50 if self.state == 'SEARCH' else 40
        return (clip(2.8*(pitch-pose[0])-.18*self.gimbal_rates[0], 8 if micro else 24)
                if abs(pitch-pose[0]) > (.2 if micro else .5) else 0.,
                clip(4*wrap(yaw-pose[1])-.2*self.gimbal_rates[1], yaw_cap)
                if abs(wrap(yaw-pose[1])) > 1 else 0.)

    def _gimbal_feedback(self, now, pose):
        if self.last_gimbal_pose is None:
            self.last_gimbal_pose, self.last_gimbal_sample_time = tuple(pose), now
            return
        if tuple(pose) != self.last_gimbal_pose:
            dt = max(.02, min(.2, now-self.last_gimbal_sample_time))
            deltas = [pose[i]-self.last_gimbal_pose[i] if i in (0, 2) else
                      wrap(pose[i]-self.last_gimbal_pose[i]) for i in range(4)]
            self.gimbal_rates = tuple(.5*old+.5*clip(delta/dt, 100)
                                      for old, delta in zip(self.gimbal_rates, deltas))
            self.last_gimbal_pose, self.last_gimbal_sample_time = tuple(pose), now
        elif now-self.last_gimbal_sample_time > .15:
            self.gimbal_rates = tuple(rate*.6 for rate in self.gimbal_rates)

    def _ramp(self, target_speed, target_yaw, dt, speed_accel_limit=.6):
        # Routine visual-confidence changes use bounded acceleration AND
        # deceleration. Explicit stops/faults still bypass this ramp.
        speed = self.output[0]+clip(target_speed-self.output[0],
                                   (speed_accel_limit if target_speed > self.output[0] else .8)*dt)
        yaw = self.output[2]+clip(target_yaw-self.output[2], 70*dt)
        return (max(0., speed), 0., yaw)

    def _pitch_quality(self, result):
        if result is None or blocked(result):
            return 0
        rows = getattr(result, 'boundary_rows', ())
        return 3*len(rows) + 2*int(self.usable(result, observed_only=True)) + int(result.valid)

    def _update_pitch(self, now, pose, result, image_time):
        """One-degree visual trials; evaluate only after fresh post-settle frames."""
        trial = self.pitch_trial
        if trial is not None:
            if now-trial['started'] > 1.5:
                self.pitch = trial['previous']
                self.pitch_trial = None
                self.pitch_next_trial = now+5
                self.pitch_settle_until = now+.5
                self.pitch_status = 'REVERT: NO SETTLED VIEW'
                return
            if abs(pose[0]-self.pitch) > .4 or image_time <= trial['image_time']:
                return
            if trial['settled'] is None:
                trial['settled'] = now
                return
            if now-trial['settled'] < .15:
                return
            quality = self._pitch_quality(result)
            if quality > trial['quality']:
                self.pitch_status = 'LOCK: BETTER VIEW'
                self.pitch_next_trial = now+1
            else:
                self.pitch = trial['previous']
                self.pitch_status = 'REVERT: NO IMPROVEMENT'
                self.pitch_next_trial = now+5
                self.pitch_settle_until = now+.5
            self.pitch_trial = None
            self.pitch_hint = self.pitch_hint_frames = 0
            return
        if now < self.pitch_next_trial or blocked(result) or result is None:
            return
        rows = set(getattr(result, 'boundary_rows', ()))
        # Missing far evidence: test upward. Missing near evidence: test down.
        # This is a trial hypothesis; only measured visual improvement keeps it.
        direction = 1 if 2 in rows and 0 not in rows else -1 if 0 in rows and 2 not in rows else 0
        if direction == 0 or not self.usable(result):
            self.pitch_hint = self.pitch_hint_frames = 0
            return
        self.pitch_hint_frames = self.pitch_hint_frames+1 if direction == self.pitch_hint else 1
        self.pitch_hint = direction
        if self.pitch_hint_frames < 3 or abs(pose[0]-self.pitch) > .4:
            return
        target = max(-25., min(-5., self.pitch+direction))
        if abs(target-self.pitch) < .25:
            self.pitch_next_trial = now+3
            return
        self.pitch_trial = dict(previous=self.pitch, quality=self._pitch_quality(result),
                                started=now, settled=None, image_time=image_time)
        self.pitch = target
        self.pitch_status = 'TEST UP' if direction > 0 else 'TEST DOWN'

    def _motion_progress(self, now, pose):
        if self.pose_progress is None or (abs(pose[0]-self.pose_progress[0]) > .6 or
                                         abs(wrap(pose[1]-self.pose_progress[1])) > .6):
            self.pose_progress, self.pose_progress_time = pose[:2], now
        return now-self.pose_progress_time <= 2.5

    def _search_verify_hold(self, now):
        """Allow a short frozen-gimbal verification, then keep sweeping.

        A flickering candidate must never pin the gimbal for seconds: after
        0.35 s without confirmation the candidate is dropped, the sweep moves
        on to the next waypoint, and that view is not re-verified.
        """
        if self.search_verify_since is None:
            self.search_verify_since = now
        if now-self.search_verify_since <= .35:
            return True
        self.search_verify_since = None
        self.search_inferred_count = 0
        self.search_inferred_direction = 0
        self.straight_candidate_count = 0
        self.straight_candidate_side = 0
        self.search_side_edge_count = 0
        self.search_side_edge_sign = 0
        self.search_verify_block_index = self.scan_index
        return False

    def _begin_search(self, now, odometry=None):
        self.boundary_pan.reset()
        self.search_origin = odometry
        self.search_inferred_count = 0
        self.search_inferred_direction = 0
        self.search_pending_result = None
        self.search_pending_time = None
        self.straight_candidate_count = 0
        self.straight_candidate_side = 0
        self.straight_recovery_origin = None
        self.straight_recovery_started = None
        self.straight_recovery_side = 0
        self.search_side_edge_count = 0
        self.search_side_edge_sign = 0
        self.search_verify_since = None
        self.search_verify_block_index = -1
        self.pitch_trial = None
        self.pitch_hint = self.pitch_hint_frames = 0
        self.pitch_status = 'SEARCH'
        self._set_state('SEARCH', now, 'SEARCHING CAMERA VIEW; CHASSIS STOPPED')
        # The latest repeated one-edge slope is current scene evidence. Use it
        # ahead of a still-fresh bend remembered before the lane disappeared.
        search_hint = self._recent_search_hint(now)
        recent_bend = self._recent_bend(now)
        recent_corner = (self.corner_direction
                         if (self.corner_direction in (-1, 1) and
                             self.corner_last_seen is not None and
                             0 <= now-self.corner_last_seen <= 6.0)
                         else 0)
        left_priority = self._left_junction_priority(now)
        if left_priority:
            recent_corner = recent_corner if recent_corner < 0 else 0
            search_hint = search_hint if search_hint < 0 else 0
            recent_bend = recent_bend if recent_bend < 0 else 0
        direction = recent_corner or search_hint or recent_bend
        # Unless finish_right or a confirmed right-side cue is present, always
        # sweep the LEFT side first (-30..-120 deg) before sweeping right so
        # dead-end T-junctions never turn into the right branch first.
        left_first_two_phase = (left_priority or
                                (self.route_policy != 'finish_right' and direction <= 0))
        side = direction or (-1 if self.route_policy != 'finish_right' else 1)
        down = max(-25, self.pitch-7)
        # Fast wide sweep: uniform 30-deg steps +/-30, +/-60, +/-90 (with one
        # lower look for the near ground of a 90-degree exit) and +/-120 deg.
        # Few pitch stops keep a full 240-degree sweep within a few seconds.
        if left_first_two_phase:
            nearby = [(self.pitch, -30), (self.pitch, 0)]
            self.small_search_count = len(nearby)
            if self.path_tracker is not None and self.path_tracker.mode == 'ground':
                left_phase = nearby + [(self.pitch, yaw) for yaw in (-60, -90, -120, 0)]
                right_phase = [(self.pitch, yaw) for yaw in (30, 60, 90, 120, 0)]
            else:
                left_phase = nearby + [
                    (down, 0),
                    (self.pitch, -60), (self.pitch, -90), (down, -90),
                    (self.pitch, -120),
                    (self.pitch, 0),
                ]
                right_phase = [
                    (self.pitch, 30),
                    (self.pitch, 60), (self.pitch, 90), (down, 90),
                    (self.pitch, 120),
                    (self.pitch, 0),
                ]
            self.search_left_phase_end = len(left_phase)
            self.waypoints = left_phase + right_phase
        else:
            self.search_left_phase_end = 0
            nearby = [(self.pitch, side*30), (self.pitch, 0),
                      (self.pitch, -side*30), (self.pitch, 0)]
            self.small_search_count = len(nearby)
            # Return through forward between opposite sides; cover both sides to +/-120 deg.
            if self.path_tracker is not None and self.path_tracker.mode == 'ground':
                # A planar calibration is valid only at its measured pitch.
                self.waypoints = nearby + [(self.pitch, yaw) for yaw in (
                    side*60, side*90, side*120, 0,
                    -side*60, -side*90, -side*120, 0)]
            else:
                self.waypoints = nearby + [
                    (down, 0),
                    (self.pitch, side*60), (self.pitch, side*90), (down, side*90),
                    (self.pitch, side*120), (self.pitch, 0),
                    (self.pitch, -side*60), (self.pitch, -side*90), (down, -side*90),
                    (self.pitch, -side*120), (self.pitch, 0),
                ]
        self.scan_index, self.waypoint_since = 0, now
        if search_hint:
            self.reason = ('SMALL SWEEP: SINGLE-EDGE LEFT HINT' if search_hint < 0 else
                           'SMALL SWEEP: SINGLE-EDGE RIGHT HINT')
        elif recent_bend:
            self.reason = ('SMALL SWEEP: RECENT LEFT BEND' if recent_bend < 0 else
                           'SMALL SWEEP: RECENT RIGHT BEND')
        else:
            self.reason = 'SMALL SWEEP: NO CONFIRMED BEND; CHECK BOTH SIDES'

    def _recent_search_hint(self, now):
        recent = [(t, d) for t, d in self.search_hint_history if 0 <= now-t <= 2.0]
        if (len(recent) >= 3 and now-recent[-1][0] <= .8 and
                recent[-1][0]-recent[-3][0] >= .05 and
                recent[-1][0]-recent[-3][0] <= .8 and recent[-1][1] != 0 and
                all(d == recent[-1][1] for _, d in recent[-3:])):
            return recent[-1][1]
        return 0

    def _remember_bend(self, now, result, pose):
        # Store image-space direction, independent of motor turn_sign. Only
        # measured double-edge frames with a near-forward view can vote.
        if (not self.usable(result, observed_only=True) or not result.valid
                or getattr(result, 'junction', False) or abs(wrap(pose[1])) > 6):
            return
        heading = getattr(result, 'heading', 0.)
        curvature = getattr(result, 'curvature', 0.)
        if not all(math.isfinite(v) for v in (heading, curvature)):
            return
        score = .55*clip(heading, 1)+.35*clip(curvature, 1)+.1*result.error
        direction = (1 if score > .07 else -1 if score < -.07 else 0)
        if max(abs(heading), abs(curvature)) < .08:
            direction = 0  # lateral offset alone is not evidence of a bend
        boundary_direction = getattr(result, 'boundary_bend', 0)
        if boundary_direction in (-1, 1) and getattr(result, 'boundary_bend_strength', 0.) > 0:
            direction = boundary_direction
        self.bend_history.append((now, direction))

    def _recent_bend(self, now):
        recent = [(t, direction) for t, direction in self.bend_history if 0 <= now-t <= 3]
        if len(recent) < 3:
            return 0
        last = recent[-3:]
        if (now-last[-1][0] <= 1.0 and last[-1][0]-last[0][0] >= .08 and
                last[-1][0]-last[0][0] <= .6
                and last[0][1] != 0 and all(d == last[0][1] for _, d in last)):
            return last[0][1]
        return 0

    def _remember(self, now, result, odometry):
        # ALIGN_PATH may resume from the stored acquisition when there is no
        # current vision result. Do not promote that old estimate to fresh
        # steering history or dereference a missing frame.
        if result is None:
            self.last_good = self.last_odom = None
            self.turn_command_history.clear()
            self.turn_continuation = None
            return
        self.last_good = (now, self.last_steer, odometry)
        self.memory_distance = self.memory_rotation = 0.
        self.last_odom = odometry
        reason = getattr(result, 'reason', '')
        curve_evidence = (reason.startswith(('single-boundary curve:',
                                             'dense-boundary curve:')) and
                          len(getattr(result, 'centers', ())) == 3 and
                          getattr(result, 'confidence', 0.) >= .72)
        if ((result.valid or curve_evidence) and
                not getattr(result, 'junction', False)):
            self.turn_command_history.append((now, self.last_steer))
            self.turn_continuation = None

    def _continue_confirmed_turn(self, now, odometry, result):
        """Continue a recently observed, consistently commanded turn briefly."""
        if result is None or getattr(result, 'junction', False) or (
                getattr(result, 'reason', '').startswith('junction')):
            self.turn_continuation = None
            return None
        if self.path_tracker is not None and self.path_tracker.mode == 'ground':
            return None
        image_mode = (self.path_tracker is not None and
                      self.path_tracker.mode == 'image')
        distance_limit = .60 if image_mode else .20
        rotation_limit = 105 if image_mode else 60
        yaw_limit = 32 if image_mode else 25
        if self.turn_continuation is None:
            recent = [(t, yaw) for t, yaw in self.turn_command_history
                      if 0 <= now-t <= .6]
            if (len(recent) < 3 or now-recent[-1][0] > .3 or
                    recent[-1][0]-recent[-3][0] < .05):
                return None
            last = recent[-3:]
            direction = 1 if last[-1][1] > 0 else -1
            if any(direction*yaw < 5 for _, yaw in last):
                return None
            yaw = clip(sum(yaw for _, yaw in last)/len(last), yaw_limit)
            self.turn_continuation = (now, tuple(odometry), yaw)
        started, origin, yaw = self.turn_continuation
        distance = math.hypot(odometry[0]-origin[0], odometry[1]-origin[1])
        angle = abs(wrap(odometry[2]-origin[2]))
        if (now-started > 10.0 or distance > distance_limit or
                angle > rotation_limit):
            self.turn_continuation = None
            self.turn_command_history.clear()
            return None
        return yaw

    def _can_coast(self, now, odometry):
        if self.last_good is None or odometry is None or self.last_odom is None:
            return False
        distance = math.hypot(odometry[0]-self.last_odom[0], odometry[1]-self.last_odom[1])
        rotation = abs(wrap(odometry[2]-self.last_odom[2]))
        self.memory_distance += distance
        self.memory_rotation += rotation
        self.last_odom = odometry
        return (0 <= now-self.last_good[0] <= 10.0 and distance <= .15 and
                rotation <= 12 and self.memory_distance <= .20 and self.memory_rotation <= 60)

    def update(self, now, pose, odometry, result, image_time, focused=True,
               start=False, stop=False, stationary=False, route_policy=None):
        if route_policy in ('start_left', 'straight_left', 'finish_right'):
            self.route_policy = route_policy
            if route_policy == 'start_left':
                self.launched_from_start = True
        elif result is not None:
            result_route = getattr(result, 'route', '')
            if result_route.startswith('finish_right'):
                self.route_policy = 'finish_right'
            elif result_route.startswith('start_left'):
                self.route_policy = 'start_left'
                self.launched_from_start = True
        dt = .05 if self.last_tick is None else max(.005, min(.15, now-self.last_tick))
        self.last_tick = now
        if stop:
            return self.stop()
        if not focused:
            return self.stop('VIDEO FOCUS LOST - CLICK VIDEO AND PRESS R')
        if start and (not self.active or self.state == 'FINISH_PARKED'):
            if self.state == 'FINISH_PARKED':
                self.stop()
            if (self.black_line_stop_count == 0 and self.black_line_action is not None
                    and hasattr(self.black_line_action, 'reset_run')):
                self.black_line_action.reset_run()
            self.launched_from_start = True
            self.active = True
            self.last_good = self.filtered_error = self.last_visual_time = None
            self.output = (0., 0., 0.)
            self._set_state('ALIGN_VIEW', now, 'ALIGNING FORWARD CAMERA WHILE STOPPED')
        self.last_stationary = bool(stationary)
        if self.state == 'FINISH_PARKED':
            self.output = (0., 0., 0.)
            return self.output, (0., 0.)
        if not self.active:
            return self.output, (0., 0.)
        video_fresh = image_time is not None and 0 <= now-image_time <= .25
        pose_fresh = (pose is not None and len(pose) >= 4 and
                      all(math.isfinite(v) for v in pose))
        odometry_fresh = (odometry is not None and len(odometry) >= 3 and
                          all(math.isfinite(v) for v in odometry))
        odometry_required = self.state != 'SEARCH'
        if not video_fresh or not pose_fresh or (odometry_required and not odometry_fresh):
            missing = [name for fresh, name in ((video_fresh, 'VIDEO'),
                                                (pose_fresh, 'POSE'),
                                                (odometry_fresh, 'ODOMETRY'))
                       if not fresh and (name != 'ODOMETRY' or odometry_required)]
            if self.feedback_lost_at is None:
                self.feedback_lost_at = now
            self.output = (0., 0., 0.)
            self.reason = 'WAITING FOR FRESH ' + ' / '.join(missing)
            if now-self.feedback_lost_at > 2:
                return self.stop('FEEDBACK LOST ({}) FOR 2S - CHECK CONNECTION'.format(
                    ' / '.join(missing)))
            return self.output, (0., 0.)
        if self.feedback_lost_at is not None:
            pause = now-self.feedback_lost_at
            self.started += pause
            self.waypoint_since += pause
            if self.black_line_stop_started is not None:
                self.black_line_stop_started += pause
            self.pose_progress = self.pose_progress_time = None
            self.feedback_lost_at = None
        if abs(wrap(pose[1])) > 135 or not -28 <= pose[0] <= 22:
            return self.stop('CAMERA OUTSIDE OPERATING RANGE')
        self._gimbal_feedback(now, pose)
        new_image = result is not None and image_time != self.last_visual_time
        if new_image and self.last_visual_time is not None:
            dt = max(.005, min(.15, image_time-self.last_visual_time))
        if result is not None:
            self.last_visual_time = image_time
        if odometry_fresh:
            if self.start_yaw is None and self.state == 'FOLLOW':
                self.start_yaw = odometry[2]
            if self.prev_odom_xy is not None:
                step = math.hypot(odometry[0]-self.prev_odom_xy[0],
                                  odometry[1]-self.prev_odom_xy[1])
                if step < .5:
                    self.total_distance_m += step
            self.prev_odom_xy = (odometry[0], odometry[1])
        # Once the car has clearly left the start bay and S-bend (>= 2.0 m
        # traveled or past the first real black stop-line), exit start_left
        # automatically so RoutePolicy never stays stuck in start_left for the
        # entire lap (which would disable straight_junction_pass at later T-junctions).
        if (self.route_policy == 'start_left' and
                self.state in ('FOLLOW', 'COAST', 'BLACK_LINE_STOP') and
                (self.total_distance_m >= 2.0 or self.black_line_stop_count >= 1)):
            self.start_left_turn_completed = True
            self.route_policy = 'straight_left'
        # Automatic finish-bay capture:
        # 1) Normal full-lap arming (>= 11.5 m traveled with heading reversed,
        #    or explicit F / finish_right) -> 2 consecutive frames enter.
        # 2) Restart-resilient fallback: if the operator paused/restarted mid-lap
        #    (resetting start_yaw/distance), 4 consecutive high-purity symmetric
        #    dual-bay detections (fb_seen & fb_both) after >= 2.0 m and out of
        #    start_left still capture the right FINISH bay so the car never
        #    mistakenly veers left into the START bay.
        if (new_image and odometry_fresh and
                self.state in ('FOLLOW', 'COAST', 'BRAKE', 'SEARCH') and
                abs(wrap(pose[1])) <= 22.):
            heading_reversed = (self.start_yaw is not None and
                                abs(wrap(odometry[2]-self.start_yaw)) >= 135.)
            finish_armed = (self.route_policy == 'finish_right' or
                            (self.total_distance_m >= 11.5 and heading_reversed))
            fallback_armed = (self.route_policy != 'start_left' and
                              self.total_distance_m >= 2.0)
            fb_seen = bool(getattr(result, 'finish_bay_seen', False))
            fb_both = bool(getattr(result, 'finish_bay_both_outer', False))
            if finish_armed and fb_seen and (fb_both or self.route_policy == 'finish_right'):
                self.finish_bay_hits += 1
                required_hits = 2
            elif fallback_armed and fb_seen and fb_both:
                self.finish_bay_hits += 1
                required_hits = 4
            else:
                self.finish_bay_hits = 0
                required_hits = 2
            if self.finish_bay_hits >= required_hits:
                self.finish_bay_hits = 0
                self.finish_origin = tuple(odometry)
                self.finish_heading = odometry[2]
                # Start and finish bays are parallel; if start_yaw is consistent
                # with a full-lap return (within 35 deg of start_yaw + 180),
                # anchor the parallel reference heading to wrap(start_yaw + 180).
                if (self.start_yaw is not None and
                        abs(wrap(odometry[2] - wrap(self.start_yaw + 180.))) <= 35.):
                    self.finish_target_yaw = wrap(self.start_yaw + 180.)
                else:
                    self.finish_target_yaw = odometry[2]
                self.finish_align_origin_yaw = None
                self.finish_align_started = None
                self.finish_align_good_hits = 0
                self.finish_fb_err_filtered = None
                self.finish_lat_speed = 0.0
                self.finish_started = now
                self.finish_wall_hits = 0
                self.finish_wall_seen_hits = 0
                self.finish_wall_anchor_traveled = None
                self.finish_blocked_hits = 0
                self.corner_votes.clear()
                self.corner_direction = 0
                self.corner_last_seen = None
                self.corner_blocked_count = 0
                self.corner_approach_origin = None
                self.corner_approach_started = None
                self.turn_continuation = None
                self.turn_command_history.clear()
                self._set_state('FINISH_APPROACH', now,
                                'FINISH BAY DETECTED - ENTERING RIGHT FINISH BAY')
        # Transverse black stop-line capture on the outbound leg only
        # (at most max_black_line_stops=5 stops, and never on the return leg).
        # Right after a 90-deg corner turn, a stop-line sits closely ahead
        # (station #5): allow slightly wider yaw settle and earlier y trigger.
        post_corner_bl = (self.last_corner_turn_done is not None and
                          0. <= now - self.last_corner_turn_done <= 3.5)
        bl_yaw_limit = 18. if post_corner_bl else 12.
        bl_y_min = .54 if post_corner_bl else .60
        bl_y_instant = .64 if post_corner_bl else .70
        # Inside the initial start bay (< 0.85 m after launch from start),
        # unconditionally block black-line stops on printed "起点" text even if
        # RoutePolicy transitioned early; real station #1 sits ~1.50-1.66 m ahead.
        in_start_box_guard = (self.launched_from_start and
                              self.total_distance_m < .85 and
                              self.black_line_stop_count == 0)
        if (self.black_line_scan_enabled and not in_start_box_guard and
                new_image and odometry_fresh and
                self.state in ('FOLLOW', 'COAST') and
                abs(wrap(pose[1])) <= bl_yaw_limit and
                not self._black_line_cooldown_active(now, odometry)):
            bl_seen = bool(getattr(result, 'black_line_seen', False))
            bl_y = getattr(result, 'black_line_y', None)
            if bl_seen and bl_y is not None and bl_y >= bl_y_min:
                self.black_line_hits += 1
                if self.black_line_hits >= 2 or bl_y >= bl_y_instant:
                    self.black_line_hits = 0
                    self.black_line_stop_started = now
                    self.black_line_stop_origin = tuple(odometry)
                    self.black_line_stop_count += 1
                    self.corner_votes.clear()
                    self.corner_direction = 0
                    self.corner_last_seen = None
                    self.corner_blocked_count = 0
                    self.turn_continuation = None
                    self.turn_command_history.clear()
                    self.output = (0., 0., 0.)
                    self._set_state('BLACK_LINE_STOP', now,
                                    'BLACK LINE #{} - HOLD {:.1f}S'.format(
                                        self.black_line_stop_count, self.black_line_hold_s))
            else:
                self.black_line_hits = 0
        if new_image and self.state in ('FOLLOW', 'COAST'):
            junction = getattr(result, 'junction', False)
            route = getattr(result, 'route', '')
            if junction:
                # A junction is a new route decision: never extrapolate a
                # turn or corner direction from the approach into its exit.
                # Only treat a resolved junction frame (error is not None) as
                # a real junction; ignore single-frame ambiguous noise flashes
                # at ordinary corners so they cannot clear corner votes or
                # trigger left-junction bias.
                resolved_junction = getattr(result, 'error', None) is not None
                right_only_corner = (
                    getattr(result, 'corner_hint', 0) == 1 and
                    not getattr(result, 'forward_open', False) and
                    getattr(result, 'junction_left_tip', None) is None and
                    route not in ('left', 'start_left_left'))
                if resolved_junction and not right_only_corner:
                    self.recent_junction_time = now
                if self.route_policy != 'finish_right':
                    self.last_good = None
                self.turn_command_history.clear()
                self.turn_continuation = None
                self.bend_history.clear()
                self.search_hint_history.clear()
                if resolved_junction and not right_only_corner:
                    self.corner_votes.clear()
                    self.corner_direction = 0
                    self.corner_last_seen = None
                    self.corner_blocked_count = 0
                    self.corner_approach_origin = None
                    self.corner_approach_started = None
                tip = getattr(result, 'junction_left_tip', None)
                previous_tips = self.junction_tip_samples
                tip_cue = (getattr(result, 'corner_hint', 0) != 1 and
                           isinstance(tip, (tuple, list)) and len(tip) == 2 and
                           all(isinstance(v, (float, int)) and math.isfinite(v) for v in tip) and
                           0. <= tip[0] <= .5 and 0. <= tip[1] <= 1. and
                           len(previous_tips) >= 2 and
                           now-previous_tips[-1][0] <= .35 and
                           abs(tip[0]-previous_tips[-1][1]) <= .10 and
                           -.025 <= tip[1]-previous_tips[-1][2] <= .15)
                left_cue = getattr(result, 'corner_hint', 0) == -1 or tip_cue
                straight = route in ('straight', 'start_left_straight')
                left_fork = (self.route_policy != 'finish_right' and
                             route in ('left', 'start_left_left') and tip_cue)
                eligible = ((straight or left_fork) and getattr(result, 'valid', False) and
                            left_cue and abs(wrap(pose[1])) <= 6)
                self.junction_left_votes.append((now, eligible))
                votes = [(t, vote) for t, vote in self.junction_left_votes
                         if 0 <= now-t <= .8]
                if (len(votes) >= 3 and all(v for _, v in votes[-3:]) and
                        votes[-1][0]-votes[-3][0] >= .05):
                    if not self.junction_straight_seen:
                        self.junction_straight_heading = odometry[2]
                    self.junction_straight_seen = True
                    self.junction_left_approach_mode = 'left_fork' if left_fork else 'straight'
                elif (getattr(result, 'corner_hint', 0) == 1 or
                      self.junction_straight_seen and
                      not any(v for _, v in votes)):
                    self.junction_straight_seen = False
                    self.junction_straight_heading = None
                    self.junction_left_approach_mode = None
                elif route in ('right', 'finish_right_right') or (
                        route in ('left', 'start_left_left') and not left_fork):
                    self.junction_straight_seen = False
                    self.junction_straight_heading = None
                    self.junction_left_approach_mode = None
            elif self.junction_straight_seen:
                self.junction_straight_seen = False
                self.junction_left_votes.clear()
                self.post_junction_left_origin = tuple(odometry)
                self.post_junction_left_started = now
                self.junction_uncertain_since = None
                self.corner_votes.clear()
                # This approach was entered only after three fresh frames
                # jointly confirmed the straight junction and left opening.
                # Keep that decision while the same bounded approach runs;
                # the opening may leave the camera view near the end.
                self.corner_direction = -1
                self.corner_last_seen = now
                self.corner_blocked_count = 0
                self.corner_approach_origin = None
                self.corner_approach_started = None
                self._set_state('JUNCTION_APPROACH', now,
                                'JUNCTION EXIT - STRAIGHT TO LEFT CORNER')
            else:
                self.junction_left_votes.clear()
                if self.route_policy == 'finish_right':
                    self.junction_tip_samples.clear()
        # Track freshly measured left inner tips so a T-junction opening does
        # not let the car swing right into the right branch before pivoting left.
        if new_image:
            tip = getattr(result, 'junction_left_tip', None)
            junction_tip_context = (
                self.state == 'JUNCTION_APPROACH' or
                (self.state in ('FOLLOW', 'COAST') and
                 self.route_policy != 'finish_right' and
                 getattr(result, 'corner_hint', 0) != 1 and
                 (not getattr(result, 'junction', False) or
                  getattr(result, 'route', '') in (
                      'straight', 'start_left_straight', 'left', 'start_left_left'))))
            valid_tip = (junction_tip_context and odometry_fresh and
                         abs(wrap(pose[1])) <= 6. and
                         abs(pose[0]-self.pitch) <= 1.5 and
                         isinstance(tip, (tuple, list)) and len(tip) == 2 and
                         all(isinstance(v, (float, int)) and math.isfinite(v) for v in tip) and
                         0. <= tip[0] <= .5 and 0. <= tip[1] <= 1. and
                         getattr(result, 'corner_hint', 0) != 1)
            if valid_tip:
                forward_open = bool(getattr(result, 'forward_open', False))
                reason = getattr(result, 'reason', '') or ''
                smooth_curve_track = (
                    not getattr(result, 'junction', False) and
                    not getattr(result, 'front_blocked', False) and
                    getattr(result, 'boundary_bend', 0) != 0 and
                    (reason.startswith('single-boundary curve:') or
                     reason.startswith('dense-boundary curve:')))
                tip_requires_left_turn = (
                    not smooth_curve_track and
                    (not forward_open or
                     (self.route_policy == 'start_left' and tip[1] >= .56)))
                if self.route_policy != 'finish_right' and tip_requires_left_turn:
                    self.recent_junction_time = now
                samples = self.junction_tip_samples
                if smooth_curve_track:
                    samples.clear()
                elif samples and (now-samples[-1][0] > .35 or
                                  abs(tip[0]-samples[-1][1]) > .10 or
                                  tip[1] < samples[-1][2]-.025 or
                                  tip[1] > samples[-1][2]+.15):
                    samples.clear()
                if not smooth_curve_track:
                    samples.append((now, tip[0], tip[1]))
                # Only enter the straight-to-front-line left-pivot maneuver when
                # either this is the mandatory start_left fork OR the forward
                # corridor is NOT open (true dead-end / T-junction), and never
                # interrupt a smooth planned curve track. When straight_left
                # sees an open straight road ahead, keep driving straight past
                # the side opening instead of turning like a corner.
                if (self.state in ('FOLLOW', 'COAST') and
                        not getattr(result, 'junction', False) and
                        not smooth_curve_track and
                        self.route_policy != 'finish_right' and
                        tip_requires_left_turn and
                        len(samples) >= 3 and
                        now-samples[-3][0] <= .8 and
                        samples[-1][0]-samples[-3][0] >= .05 and
                        samples[-1][2]-samples[-3][2] >= .02):
                    self.junction_straight_seen = False
                    self.junction_left_votes.clear()
                    self.junction_straight_heading = odometry[2]
                    self.junction_left_approach_mode = 'tip_guard'
                    self.post_junction_left_origin = tuple(odometry)
                    self.post_junction_left_started = now
                    self.junction_uncertain_since = None
                    self.corner_votes.clear()
                    self.corner_direction = -1
                    self.corner_last_seen = now
                    self.corner_blocked_count = 0
                    self.corner_approach_origin = None
                    self.corner_approach_started = None
                    self.last_good = None
                    self._set_state('JUNCTION_APPROACH', now,
                                    'LEFT TIP LOCK - STRAIGHT TO LEFT PIVOT')
            else:
                self.junction_tip_samples.clear()
        if (self.post_junction_left_origin is not None and odometry_fresh and
                self.state not in ('JUNCTION_APPROACH', 'CORNER_STOP', 'CORNER_TURN')):
            origin = self.post_junction_left_origin
            distance = math.hypot(odometry[0]-origin[0], odometry[1]-origin[1])
            if now-self.post_junction_left_started > 8. or distance > 1.0:
                self.post_junction_left_origin = None
                self.post_junction_left_started = None
        if self.corner_exit_origin is not None and odometry_fresh:
            origin = self.corner_exit_origin
            distance = math.hypot(odometry[0]-origin[0], odometry[1]-origin[1])
            if distance >= .30 or now-self.corner_exit_started > 8.:
                self.corner_exit_origin = None
                self.corner_exit_started = None
        in_corner_turn_cooldown = False
        if self.last_corner_turn_done is not None:
            traveled_since_turn = (
                math.hypot(odometry[0]-self.last_corner_turn_origin[0],
                           odometry[1]-self.last_corner_turn_origin[1])
                if (odometry_fresh and self.last_corner_turn_origin is not None)
                else 0.)
            if now-self.last_corner_turn_done < 3.0 and traveled_since_turn < .20:
                in_corner_turn_cooldown = True
            else:
                self.last_corner_turn_done = None
                self.last_corner_turn_origin = None
        if new_image and self.state in ('FOLLOW', 'COAST', 'BRAKE', 'SEARCH', 'JUNCTION_APPROACH'):
            hint = getattr(result, 'corner_hint', 0)
            left_priority = self._left_junction_priority(now)
            blocked_front = getattr(result, 'front_blocked', False)
            road_continues = bool(getattr(result, 'forward_open', False))
            vreason = getattr(result, 'reason', '') or ''
            # A smooth continuous arc naturally has the outer blue border ahead
            # (forward_open == False), so judge it by strong measured boundary
            # bend (>= 0.55) instead of requiring forward_open. Dead-end 90-deg
            # corners enter straight with weak/zero boundary bend and still vote.
            bend_strength = float(getattr(result, 'boundary_bend_strength', 0.) or 0.)
            active_smooth_curve = (
                not blocked_front and
                getattr(result, 'boundary_bend', 0) != 0 and
                math.isfinite(bend_strength) and bend_strength >= .55 and
                vreason.startswith(('single-boundary curve:', 'dense-boundary curve:')))
            if abs(wrap(pose[1])) <= 6 and not getattr(result, 'junction', False):
                if (road_continues and self.state in ('FOLLOW', 'COAST')) or (
                        active_smooth_curve and self.state == 'FOLLOW'):
                    # Layer 1 has priority: the connected road still runs
                    # smoothly ahead (straight lane or strong continuous arc),
                    # so any remembered corner evidence is stale. Never pivot here.
                    self.corner_votes.clear()
                    if self.state == 'FOLLOW':
                        self.corner_direction = 0
                        self.corner_last_seen = None
                        self.corner_approach_origin = None
                        self.corner_approach_started = None
                elif (not in_corner_turn_cooldown and not active_smooth_curve and
                        hint in (-1, 1) and (not left_priority or hint == -1)):
                    self.corner_votes.append((now, hint))
                    recent = [d for t, d in self.corner_votes if 0 <= now-t <= .6]
                    if len(recent) >= 2 and all(d == hint for d in recent[-2:]):
                        self.corner_direction, self.corner_last_seen = hint, now
                self.corner_blocked_count = self.corner_blocked_count+1 if blocked_front else 0
                if self.state == 'JUNCTION_APPROACH' and hint == 1:
                    # Do not turn against the prescribed route when current
                    # visual evidence conflicts; wait for a clear view.
                    self.corner_direction = 0
                    self.corner_last_seen = None
                    self.corner_votes.clear()
                too_early = False
                if self.state == 'JUNCTION_APPROACH' and odometry_fresh:
                    origin = self.post_junction_left_origin
                    if origin is not None:
                        traveled = math.hypot(odometry[0]-origin[0], odometry[1]-origin[1])
                        if self.junction_left_approach_mode in ('tip_guard', 'left_fork'):
                            # Once the front yellow/blue boundary is reached in a
                            # T-junction left-turn approach, stop and pivot 90 deg
                            # immediately rather than waiting or creeping over the line.
                            too_early = False
                        else:
                            too_early = (traveled < .12 or
                                         now-self.post_junction_left_started < 2.)
                if (odometry_fresh and not in_corner_turn_cooldown and
                        self.corner_blocked_count >= 2 and not too_early and self.corner_direction and
                        self.corner_last_seen is not None and
                        0 <= now-self.corner_last_seen <=
                        (15. if self.state == 'JUNCTION_APPROACH' else 4.)):
                    self.output = (0., 0., 0.)
                    self.stop_since = None
                    self._set_state('CORNER_STOP', now, 'CORNER AHEAD - STOPPING')
                elif (self.state in ('JUNCTION_APPROACH', 'FOLLOW', 'COAST') and
                        self.corner_blocked_count >= 2 and not too_early):
                    # Reached very close to the front boundary without a confirmed
                    # turn direction yet: brake cleanly and sweep -120..+120 deg.
                    self.output = (0., 0., 0.)
                    self.stop_since = None
                    self._set_state('BRAKE', now,
                                    'END AHEAD - SEARCHING FOR LEFT EXIT'
                                    if self.state == 'JUNCTION_APPROACH'
                                    else 'FRONT BOUNDARY REACHED - SWEEPING BOTH SIDES')
        if new_image and self.state in ('FOLLOW', 'COAST', 'BRAKE'):
            hint = (getattr(result, 'search_hint', 0)
                    if abs(wrap(pose[1])) <= 6 and not getattr(result, 'junction', False)
                    else 0)
            if self._left_junction_priority(now) and hint > 0:
                hint = 0
            self.search_hint_history.append((now, hint))
        if self.state in ('FOLLOW', 'COAST') and new_image:
            if self.path_tracker is None or self.path_tracker.mode != 'ground':
                self._update_pitch(now, pose, result, image_time)
            self._remember_bend(now, result, pose)
        # Allow the small servo lag produced by chassis turning; do not enter
        # a stop/recenter cycle for each one-degree tracking deviation.
        forward = abs(wrap(pose[1])) <= 6
        pitch_ready = abs(pose[0]-self.pitch) <= 1.2
        pitch_adjusting = (self.pitch_trial is not None or now < self.pitch_settle_until)
        if self.state in ('FOLLOW', 'COAST'):
            if new_image:
                trusted = (self.usable(result, observed_only=True) and result.valid
                           and not getattr(result, 'junction', False)
                           and not (self.route_policy != 'finish_right' and
                                    getattr(result, 'junction_left_tip', None) is not None))
                self.boundary_pan.observe(getattr(result, 'boundary_bend', 0) if trusted else 0,
                    getattr(result, 'boundary_bend_strength', 0.) if trusted else 0., image_time)
            pan_target = self.boundary_pan.step(now)
        else:
            self.boundary_pan.reset()
            pan_target = 0.
        servo = self._servo(pose, self.pitch, pan_target)

        if self.state == 'BLACK_LINE_STOP':
            self.output = (0., 0., 0.)
            done, gimbal_cmd, task_reason = self._step_black_line_task(
                now, pose, odometry, result)
            if done:
                # If a black-line stop scanned empty air (NOT_FOUND), do not let
                # that false stop consume one of the 5 real target-station slots
                # (keep cooldown so we never re-trigger on the same spot).
                if self.black_line_action is not None:
                    recs = getattr(self.black_line_action, 'station_records', None)
                    if (recs and recs[-1].get('stop_id') == self.black_line_stop_count and
                            recs[-1].get('status') == 'NOT_FOUND'):
                        recs.pop()
                        self.black_line_stop_count = max(0, self.black_line_stop_count - 1)
                self.last_black_line_done = now
                self.last_black_line_origin = (tuple(odometry) if odometry_fresh
                                               else self.black_line_stop_origin)
                self.black_line_stop_started = None
                self.black_line_stop_origin = None
                self.black_line_hits = 0
                self.filtered_error = None
                self.last_good = None
                if self.path_tracker is not None:
                    self.path_tracker.reset()
                if abs(wrap(pose[1])) > 6. or abs(pose[0]-self.pitch) > 2.5:
                    self._set_state('ALIGN_VIEW', now,
                                    'BLACK LINE TASK DONE - REALIGNING CAMERA')
                    return self.output, self._servo(pose, self.pitch, 0.)
                self._set_state('FOLLOW', now,
                                'BLACK LINE #{} DONE - RESUMING FOLLOW'.format(
                                    self.black_line_stop_count))
                return self.output, self._servo(pose, self.pitch, 0.)
            self.reason = task_reason
            return self.output, gimbal_cmd

        if self.state == 'FINISH_APPROACH':
            if not odometry_fresh or self.finish_origin is None:
                return self.stop('FINISH APPROACH STATE INVALID')
            traveled = math.hypot(odometry[0]-self.finish_origin[0],
                                  odometry[1]-self.finish_origin[1])
            elapsed = now-self.finish_started
            wall_y = getattr(result, 'finish_end_wall_y', None) if result is not None else None
            if new_image:
                if wall_y is not None and wall_y >= .55 and traveled >= .30:
                    self.finish_wall_seen_hits += 1
                    if (self.finish_wall_seen_hits >= 2 and
                            self.finish_wall_anchor_traveled is None):
                        self.finish_wall_anchor_traveled = traveled
                else:
                    self.finish_wall_seen_hits = 0
                if wall_y is not None and wall_y >= .70:
                    self.finish_wall_hits += 1
                else:
                    self.finish_wall_hits = 0
                if getattr(result, 'front_blocked', False):
                    self.finish_blocked_hits += 1
                else:
                    self.finish_blocked_hits = 0
            anchor_done = (self.finish_wall_anchor_traveled is not None and
                           traveled - self.finish_wall_anchor_traveled >= .34)
            wall_slope = (getattr(result, 'finish_end_wall_slope', None)
                          if result is not None else None)
            fb_err = getattr(result, 'finish_bay_error', None) if result is not None else None
            if fb_err is not None and math.isfinite(fb_err):
                self.finish_fb_err_filtered = (
                    float(fb_err) if self.finish_fb_err_filtered is None
                    else 0.60 * float(fb_err) + 0.40 * self.finish_fb_err_filtered
                )
            elif new_image:
                # Decay remembered lateral offset gently across transient frames.
                if self.finish_fb_err_filtered is not None:
                    self.finish_fb_err_filtered *= 0.85
                    if abs(self.finish_fb_err_filtered) < 0.02:
                        self.finish_fb_err_filtered = None
            target_yaw = (self.finish_target_yaw
                          if self.finish_target_yaw is not None else self.finish_heading)
            # Drive deep enough to park squarely over the printed "终点" text
            # while stopping cleanly before the far horizontal yellow end line.
            if ((self.finish_wall_hits >= 2 and traveled >= .30) or
                    anchor_done or
                    self.finish_blocked_hits >= 2 or
                    traveled >= 2.25 or elapsed >= 22.0):
                self.output = (0., 0., 0.)
                self.finish_lat_speed = 0.0
                yaw_err = (wrap(target_yaw - odometry[2])
                           if target_yaw is not None else 0.)
                slope_skewed = (wall_slope is not None and math.isfinite(wall_slope)
                                and abs(wall_slope) > .045)
                yaw_skewed = (wall_slope is None and abs(yaw_err) > 4.5)
                if slope_skewed or yaw_skewed:
                    self.finish_align_origin_yaw = odometry[2]
                    self.finish_align_started = now
                    self.finish_align_good_hits = 0
                    self._set_state('FINISH_ALIGN', now,
                                    'FINISH REACHED - SQUARING HEADING IN PLACE')
                    return self.output, self._servo(pose, self.pitch, 0.)
                self._set_state('FINISH_PARKED', now,
                                'FINISH REACHED - PARKED SAFELY (PRESS R TO RESTART)')
                return self.output, (0., 0.)

            # Pure differential (zero lateral strafe, vy = 0) finish-bay guidance:
            # 1) No lateral mecanum sliding, so the wheels never slip sideways
            #    onto the angled inner-right blue corner before entering the bay.
            # 2) Removes noisy bay-centerline derivative and competing parallel
            #    heading pull during mid-bay approach so the chassis cleanly
            #    steers off the left center yellow divider into the bay center.
            # 3) Near-wheel corner guard caps rightward turn rate whenever the
            #    inner-right angled border is right beside the front-right wheel.
            fb_left_blk = bool(getattr(result, 'finish_bay_left_blocked', False)) if result is not None else False
            fb_right_blk = bool(getattr(result, 'finish_bay_right_blocked', False)) if result is not None else False
            lat_err = (float(fb_err) if (fb_err is not None and math.isfinite(fb_err))
                       else self.finish_fb_err_filtered)
            near_end = (wall_y is not None and wall_y >= .66)
            slope_usable = (wall_slope is not None and math.isfinite(wall_slope) and
                            (wall_y is not None and wall_y >= .48) and abs(wall_slope) <= .25)

            if lat_err is not None and not near_end:
                if wall_y is not None and wall_y >= .54 and abs(lat_err) <= .12:
                    # Centered and approaching the far end-line: focus on squaring
                    # the nose parallel to the horizontal yellow end-line.
                    if slope_usable:
                        yaw = clip(self.turn_sign * 95.0 * wall_slope, 14.0)
                    else:
                        heading_err = wrap((target_yaw if target_yaw is not None else odometry[2]) - odometry[2])
                        yaw = clip(1.6 * heading_err, 12.0)
                    self.reason = 'FINISH BAY - SQUARING TO END LINE'
                else:
                    # Clean proportional centering onto the right FINISH bay center
                    # without conflicting heading lock fighting lateral recovery.
                    gain = 26.0 if (wall_y is not None and wall_y >= .50) else 34.0
                    yaw = clip(self.turn_sign * gain * lat_err, 18.0)
                    # Anti-inner-corner cut guard: before reaching the wide
                    # rectangular bay (wall_y not yet seen), softly cap rightward
                    # turn whenever the right-front corner sees blue/yellow border
                    # so the chassis eases off any left divider without cutting
                    # across the 45-deg inner-right corner.
                    if wall_y is None and fb_right_blk:
                        right_cap = 9.0 if fb_left_blk else 6.0
                        if yaw * self.turn_sign > right_cap:
                            yaw = self.turn_sign * right_cap
                    # Gentle parallel damping only once already well centered.
                    if abs(lat_err) <= .08 and target_yaw is not None:
                        yaw = clip(yaw + clip(0.8 * wrap(target_yaw - odometry[2]), 6.0), 14.0)
                    if abs(lat_err) <= .08:
                        self.finish_heading = odometry[2]
                    self.reason = ('FINISH BAY - PULLING OVER FINISH TEXT'
                                   if self.finish_wall_anchor_traveled is not None
                                   else 'FINISH BAY - CENTERING INTO RIGHT BAY')
            elif slope_usable:
                yaw = clip(self.turn_sign * 95.0 * wall_slope, 14.0)
                self.reason = 'FINISH BAY - SQUARING TO END LINE'
            else:
                heading_err = wrap((target_yaw if target_yaw is not None else odometry[2]) - odometry[2])
                yaw = clip(1.6 * heading_err, 12.0)
                self.reason = 'FINISH BAY - HOLDING STRAIGHT TO PARK'

            creeping = ((wall_y is not None and wall_y >= .60) or
                        self.finish_wall_anchor_traveled is not None)
            target_spd = min(.08 if creeping else .13, self.speed)
            ramped = self._ramp(target_spd, yaw, dt)
            self.output = (min(ramped[0], target_spd), 0.0, ramped[2])
            return self.output, self._servo(pose, self.pitch, 0.)

        if self.state == 'FINISH_ALIGN':
            # Zero forward & zero lateral motion: rotate gently in place to
            # square the nose parallel to the FINISH bay before FINISH_PARKED.
            self.output = (0., 0., 0.)
            align_elapsed = (now - self.finish_align_started
                             if self.finish_align_started is not None else 0.)
            turned = (abs(wrap(odometry[2] - self.finish_align_origin_yaw))
                      if (odometry_fresh and self.finish_align_origin_yaw is not None)
                      else 0.)
            wall_slope = (getattr(result, 'finish_end_wall_slope', None)
                          if result is not None else None)
            target_yaw = (self.finish_target_yaw
                          if self.finish_target_yaw is not None else self.finish_heading)
            yaw_err = (wrap(target_yaw - odometry[2])
                       if (odometry_fresh and target_yaw is not None) else 0.)
            if wall_slope is not None and math.isfinite(wall_slope):
                aligned_now = abs(wall_slope) <= .038
                yaw_cmd = clip(self.turn_sign * 105.0 * wall_slope, 18.0)
                if not aligned_now and abs(yaw_cmd) < 6.0:
                    yaw_cmd = math.copysign(6.0, yaw_cmd)
            else:
                aligned_now = abs(yaw_err) <= 2.5
                yaw_cmd = clip(2.0 * yaw_err, 18.0)
                if not aligned_now and abs(yaw_cmd) < 6.0:
                    yaw_cmd = math.copysign(6.0, yaw_cmd)
            if new_image or wall_slope is None:
                if aligned_now:
                    self.finish_align_good_hits += 1
                else:
                    self.finish_align_good_hits = 0
            if (self.finish_align_good_hits >= 2 or
                    turned >= 25.0 or align_elapsed >= 1.8):
                self.output = (0., 0., 0.)
                self.finish_lat_speed = 0.0
                self._set_state('FINISH_PARKED', now,
                                'FINISH REACHED - PARKED STRAIGHT (PRESS R TO RESTART)')
                return self.output, (0., 0.)
            self.output = (0., 0.0, yaw_cmd)
            self.reason = 'FINISH REACHED - SQUARING HEADING IN PLACE'
            return self.output, self._servo(pose, self.pitch, 0.)

        if self.state == 'JUNCTION_APPROACH':
            origin = self.post_junction_left_origin
            heading = self.junction_straight_heading
            if origin is None or heading is None:
                return self.stop('JUNCTION APPROACH STATE INVALID')
            distance = math.hypot(odometry[0]-origin[0], odometry[1]-origin[1])
            heading_error = wrap(heading-odometry[2])
            if (now-self.post_junction_left_started > 15. or distance > .90 or
                    abs(heading_error) > 15.):
                return self.stop('JUNCTION APPROACH LIMIT - CHECK POSITION')
            if abs(wrap(pose[1])) > 6 or abs(pose[0]-self.pitch) > 2.5:
                self.output = (0., 0., 0.)
                self.reason = 'JUNCTION APPROACH - ALIGNING CAMERA'
                return self.output, self._servo(pose, self.pitch, 0.)
            tips = self.junction_tip_samples
            is_tip_guard = self.junction_left_approach_mode in ('tip_guard', 'left_fork')
            if (is_tip_guard and odometry_fresh and distance >= .65 and
                    self.corner_direction == -1 and
                    getattr(result, 'corner_hint', 0) != 1):
                # Extreme travel safety cap: normally front_blocked triggers the
                # 90-deg pivot right at the front top line; stop safely if exceeded.
                self.output = (0., 0., 0.)
                self.stop_since = None
                self.junction_tip_samples.clear()
                self._set_state('BRAKE', now, 'JUNCTION DISTANCE CAP - SEARCHING')
                return self.output, (0., 0.)
            if (not is_tip_guard and new_image and odometry_fresh and len(tips) >= 3 and
                    now-tips[0][0] <= .8 and tips[-1][2] >= .80 and
                    tips[-1][2]-tips[0][2] >= .025 and
                    distance >= .12 and now-self.post_junction_left_started >= 2. and
                    self.corner_direction == -1 and
                    getattr(result, 'corner_hint', 0) != 1):
                self.output = (0., 0., 0.)
                self.stop_since = None
                self.junction_tip_samples.clear()
                self._set_state('CORNER_STOP', now, 'JUNCTION LEFT TIP - STOPPING')
                return self.output, (0., 0.)
            if new_image and getattr(result, 'front_blocked', False):
                self.output = (0., 0., 0.)
                early_block = (False if is_tip_guard else
                               distance < .12 or now-self.post_junction_left_started < 2.)
                self.reason = ('JUNCTION BOUNDARY EARLY - WAITING' if early_block
                               else 'JUNCTION END - CONFIRMING BOUNDARY')
                return self.output, self._servo(pose, self.pitch, 0.)
            if new_image:
                measured_corridor = (self.usable(result, observed_only=True) and
                                     getattr(result, 'valid', False))
                straight_edge = self._searchable_straight_boundary(result, pose)
                left_corner = getattr(result, 'corner_hint', 0) == -1
                tip_visible = (getattr(result, 'junction_left_tip', None) is not None and
                               getattr(result, 'corner_hint', 0) != 1)
                crossing_to_front_line = (is_tip_guard and distance < .65 and
                                          now-self.post_junction_left_started <= 10. and
                                          abs(heading_error) <= 10.)
                if not (measured_corridor or straight_edge or left_corner or
                        tip_visible or crossing_to_front_line):
                    self.output = (0., 0., 0.)
                    if self.junction_uncertain_since is None:
                        self.junction_uncertain_since = now
                    self.reason = 'JUNCTION PATH UNCERTAIN - WAITING FOR FRAME'
                    if now-self.junction_uncertain_since > .6:
                        self.stop_since = None
                        self._set_state('BRAKE', now, 'JUNCTION PATH UNCERTAIN - SEARCHING')
                    return self.output, (0., 0.)
                self.junction_uncertain_since = None
                approach_speed = .07 if is_tip_guard else .08
                self.output = self._ramp(min(approach_speed, self.speed), clip(2.*heading_error, 8.), dt)
                self.output = (min(self.output[0], approach_speed), 0., self.output[2])
                self.reason = ('JUNCTION STRAIGHT - TO FRONT LINE' if is_tip_guard
                               else 'JUNCTION STRAIGHT - SINGLE EDGE' if straight_edge
                               else 'JUNCTION STRAIGHT - APPROACHING LEFT CORNER'
                               if (left_corner or tip_visible) else 'JUNCTION STRAIGHT - FOLLOWING HEADING')
            return self.output, self._servo(pose, self.pitch, 0.)

        if self.state == 'CORNER_STOP':
            self.output = (0., 0., 0.)
            if stationary:
                if self.stop_since is None:
                    self.stop_since = now
                if now-self.stop_since >= .08:
                    self.corner_origin = tuple(odometry)
                    self.corner_target_yaw = wrap(odometry[2]+self.turn_sign*self.corner_direction*90.)
                    self._set_state('CORNER_TURN', now, 'CORNER CONFIRMED - TURNING IN PLACE')
            else:
                self.stop_since = None
            if self.state == 'CORNER_STOP' and now-self.started > 5:
                return self.stop('CORNER STOP NOT CONFIRMED')
            return self.output, (0., 0.)

        if self.state == 'CORNER_TURN':
            if self.corner_target_yaw is None or self.corner_origin is None:
                return self.stop('CORNER TURN STATE INVALID')
            distance = math.hypot(odometry[0]-self.corner_origin[0], odometry[1]-self.corner_origin[1])
            remaining = wrap(self.corner_target_yaw-odometry[2])
            if distance > .12 or now-self.started > 8:
                return self.stop('CORNER TURN LIMIT - CHECK POSITION')
            if abs(remaining) <= 3:
                self.output = (0., 0., 0.)
                if self.corner_direction < 0:
                    if self.post_junction_left_origin is not None:
                        self.corner_exit_origin = tuple(odometry)
                        self.corner_exit_started = now
                    if self.route_policy == 'start_left':
                        self.start_left_turn_completed = True
                self.corner_votes.clear()
                self.corner_direction = 0
                self.corner_last_seen = None
                self.corner_blocked_count = 0
                self.corner_approach_origin = None
                self.corner_approach_started = None
                self.last_corner_turn_done = now
                self.last_corner_turn_origin = tuple(odometry)
                # After a 90-deg corner pivot, the car has left any prior
                # black stop-line corridor; clear cooldown immediately so a
                # stop-line positioned closely after the corner is never skipped.
                self.last_black_line_done = None
                self.last_black_line_origin = None
                self.black_line_hits = 0
                self.post_junction_left_origin = None
                self.post_junction_left_started = None
                self.junction_straight_heading = None
                self.junction_uncertain_since = None
                self.junction_left_approach_mode = None
                self.search_hint_history.clear()
                self.bend_history.clear()
                self.turn_command_history.clear()
                self.turn_continuation = None
                if self.path_tracker is not None:
                    self.path_tracker.reset()
                self.stop_since = None
                self._set_state('BRAKE', now, 'CORNER TURN COMPLETE - REACQUIRING TRACK')
                return self.output, (0., 0.)
            yaw = clip(2.*remaining, 35.)
            self.output = (0., 0., yaw)
            return self.output, self._servo(pose, self.pitch, 0.)

        if self.state == 'ALIGN_VIEW':
            self.output = (0., 0., 0.)
            if not stationary:
                if now-self.started > 5:
                    return self.stop('CHASSIS STOP FEEDBACK NOT CONFIRMED')
                return self.output, (0., 0.)
            if forward and pitch_ready:
                self._set_state('FOLLOW', now, 'CAMERA READY - FOLLOWING')
            elif now-self.started > 6 or not self._motion_progress(now, pose):
                return self.stop('CAMERA ALIGNMENT STALLED - CHECK GIMBAL')
            else:
                return self.output, servo

        if self.state in ('FOLLOW', 'COAST'):
            # While actively turning at cruise speed (or panning with BoundaryPan),
            # CHASSIS_LEAD gimbal tracking naturally lags by ~6-11 deg. Measure
            # error against pan_target so normal cornering never causes a false
            # CAMERA DRIFT stop right before a black line.
            yaw_lag = abs(wrap(pose[1] - pan_target))
            pitch_lag = abs(pose[0] - self.pitch)
            drifting = (yaw_lag > 11.5 or
                        (pitch_lag > 2.2 and
                         not (pitch_adjusting and pitch_lag <= 3.0)))
            if drifting and self.view_drift_since is None:
                self.view_drift_since = now
            elif not drifting:
                self.view_drift_since = None
            if (abs(wrap(pose[1])) > 16. or pitch_lag > 4.5 or
                    (drifting and now - self.view_drift_since > .75)):
                self.output = (0., 0., 0.)
                self._set_state('ALIGN_VIEW', now, 'CAMERA DRIFT - REALIGNING THEN AUTO RESUME')
                return self.output, (0., 0.)
            # No new image: do not insert a zero or advance control filters.
            if not new_image:
                if (self.path_tracker is not None and self.path_tracker.mode == 'ground'
                        and self.path_tracker.world is not None):
                    command = self.path_tracker.current(pose, odometry, now)
                    if command is None:
                        self.output = (0., 0., 0.)
                        self.stop_since = None
                        self._set_state('BRAKE', now, self.path_tracker.status)
                        return self.output, (0., 0.)
                    self.output = self._ramp(min(self.output[0], command.speed_limit),
                        clip(self.turn_sign*command.turn(self.output[0]), 40), dt)
                return self.output, servo
            observed = self.usable(result, observed_only=True)
            start_exit_pending = (
                self.route_policy == 'start_left' and
                getattr(result, 'junction', False) and
                not getattr(result, 'front_blocked', False) and
                getattr(result, 'route', '') in ('start_left_left', 'start_left_straight') and
                getattr(result, 'error', None) is not None and
                math.isfinite(result.error) and abs(result.error) <= 1. and
                getattr(result, 'reason', '').startswith((
                    'junction candidate pending stability',
                    'single-boundary curve:',
                    'dense-boundary curve:')))
            if start_exit_pending:
                observed = True
            temporal = getattr(result, 'reason', '').startswith('trajectory memory:')
            partial = getattr(result, 'reason', '').startswith('two-row continuation:')
            if partial and not self._can_coast(now, odometry):
                self.output = (0., 0., 0.)
                self.stop_since = None
                self._set_state('BRAKE', now, 'PREDICTED PATH EXPIRED - BRAKING')
                return self.output, (0., 0.)
            left_priority = self._left_junction_priority(now)
            if (getattr(result, 'front_blocked', False) and
                    self.route_policy != 'finish_right'):
                # Brake immediately on the first frame of a near front boundary
                # while confirming the 2nd frame so momentum does not cross the line.
                self.output = (0., 0., 0.)
                self.reason = 'FRONT BOUNDARY AHEAD - BRAKING'
                return self.output, servo
            result_route = getattr(result, 'route', '')
            if (not (self.route_policy == 'finish_right') and
                    getattr(result, 'junction', False) and
                    result_route in ('right', 'start_left_right')):
                # Never take a right branch at a junction unless finish_right was requested.
                self.output = (0., 0., 0.)
                self.stop_since = None
                self._set_state('BRAKE', now, 'JUNCTION RIGHT BLOCKED - SEARCHING LEFT')
                return self.output, (0., 0.)
            left_tip = getattr(result, 'junction_left_tip', None)
            tip_right_bend_conflict = (
                getattr(result, 'corner_hint', 0) == 1 or
                (not getattr(result, 'junction', False) and
                 getattr(result, 'boundary_bend', 0) == 1 and
                 float(getattr(result, 'boundary_bend_strength', 0.) or 0.) >= .55 and
                 getattr(result, 'reason', '').startswith((
                     'single-boundary curve:', 'dense-boundary curve:'))))
            valid_left_tip = (not (self.route_policy == 'finish_right') and
                              not tip_right_bend_conflict and
                              isinstance(left_tip, (tuple, list)) and len(left_tip) == 2 and
                              all(isinstance(v, (float, int)) and math.isfinite(v) for v in left_tip) and
                              0. <= left_tip[0] <= .5 and .40 <= left_tip[1] <= .89)
            forward_open = bool(getattr(result, 'forward_open', False))
            # A straight-priority T-junction has an open straight corridor ahead
            # with a side opening on the left: NEVER misclassify it as a left corner!
            straight_junction_direct = (
                self.route_policy == 'straight_left' and forward_open and
                (valid_left_tip or getattr(result, 'junction', False)))
            if straight_junction_direct:
                self.straight_junction_pass_until = max(
                    self.straight_junction_pass_until, now + .60)
            straight_junction_pass = (
                straight_junction_direct or
                (self.route_policy == 'straight_left' and forward_open and
                 now <= self.straight_junction_pass_until))
            junction_slow_guard = (left_priority or getattr(result, 'junction', False) or
                                   valid_left_tip)
            image_bend = (not straight_junction_pass and
                          self.path_tracker is not None and
                          self.path_tracker.mode == 'image' and
                          self.path_tracker.image_bend_candidate(result))
            dense_bilateral_bend = (
                image_bend and not junction_slow_guard and
                getattr(result, 'reason', '').startswith('dense-boundary curve:') and
                len(getattr(result, 'path_points', ())) >= 6)
            # A measured, unambiguous corner is steered from its current
            # three-point curve. Do not replace that feedback with a timed
            # fixed-rate turn, which can either cut the corner or run short.
            forced_turn = (0 if (image_bend or straight_junction_pass) else
                           self._forced_turn_assist(result, now, odometry))
            if left_priority and forced_turn > 0:
                forced_turn = 0
            if (self.usable(result) or start_exit_pending or image_bend) and not temporal:
                raw_error = getattr(result, 'error', None)
                error = (float(raw_error) if raw_error is not None and
                         math.isfinite(raw_error) else 0.)
                heading = clip(getattr(result, 'heading', 0.), 1)
                curve = clip(getattr(result, 'curvature', 0.), 1)
                self.filtered_error = (error if self.filtered_error is None else
                                       .7*error+.3*self.filtered_error)
                yaw = self.turn_sign*(22*self.filtered_error+8*heading+4*curve)
                if self.path_tracker is None and abs(pan_target) > .1:
                    yaw += self.turn_sign*.65*pose[1]
                yaw = clip(yaw, 40)
                target = self.speed*max(.3, 1-.55*abs(heading)-.7*abs(curve))
                reason = getattr(result, 'reason', '')
                if not observed and not image_bend:
                    fallback_speed = (.06 if reason.startswith('two-row continuation:') else
                                      .08 if reason.startswith(('single-edge estimate:',
                                                                'single-boundary estimate:',
                                                                'single-boundary curve:',
                                                                'dense-boundary curve:'))
                                      else .05)
                    target = min(target, fallback_speed)
                elif not result.valid and not image_bend:
                    target = min(target, .10 if start_exit_pending else .12)
                if getattr(result, 'junction', False) or valid_left_tip:
                    target = min(target, .08 if not (self.route_policy == 'finish_right') else .10)
                if pitch_adjusting:
                    target = min(target, .12)
                if drifting:
                    target = min(target, .12)
                if abs(pan_target) > 1:
                    target = min(target, .18 if image_bend else .12)
                if (self.path_tracker is not None and
                        not start_exit_pending and not straight_junction_pass):
                    command = self.path_tracker.observe(result, pose, odometry, now)
                    if command is None:
                        self.output = (0., 0., 0.)
                        self.stop_since = None
                        self._set_state('BRAKE', now, self.path_tracker.status)
                        return self.output, (0., 0.)
                    if image_bend:
                        if dense_bilateral_bend:
                            bend_target = min(
                                self.speed,
                                max(.35, min(.65, command.speed_limit)))
                        else:
                            bend_target = min(
                                self.speed, max(.14, command.speed_limit))
                        if pitch_adjusting or drifting:
                            bend_target = min(bend_target, .12)
                        if abs(pan_target) > 1:
                            bend_target = min(bend_target, .18)
                        target = bend_target
                    else:
                        target = min(target, command.speed_limit)
                    next_speed = self._ramp(target, 0., dt)[0]
                    yaw = clip(self.turn_sign*command.turn(next_speed),
                               getattr(command, 'yaw_limit', 40.))
                if forced_turn:
                    # The image path remains the primary command. This short,
                    # confirmed assist guarantees a minimum turn only for a
                    # clearly measured acute bend and keeps speed in crawl range.
                    yaw = clip(self.turn_sign*forced_turn*max(32., abs(yaw)), 40)
                    target = min(target, .08)
                if straight_junction_pass:
                    # Driving straight past a left side-branch: block sharp turns
                    # into the side opening while allowing minor centering only.
                    yaw = clip(yaw, 6.)
                    target = min(target, .10)
                elif valid_left_tip:
                    # Anti-right-swing lock: when the left blue-island corner tip
                    # is visible at a mandatory left fork / dead-end, NEVER swing
                    # the nose right to dodge it, or the camera will align onto
                    # the right branch and follow it away.
                    if yaw*self.turn_sign > 0.:
                        yaw = 0.
                    if left_tip[1] < .78 and yaw*self.turn_sign < -8.:
                        # Also avoid cutting across the left yellow inner corner
                        # before the chassis clears the tip; proceed straight first.
                        max_left_yaw = 10. if left_tip[1] < .72 else 18.
                        yaw = -self.turn_sign*min(abs(yaw), max_left_yaw)
                    target = min(target, .08)
                if (left_priority and
                        (getattr(result, 'junction', False) or
                         self.recent_junction_time is not None and
                         0 <= now-self.recent_junction_time <= 3.0) and
                        yaw*self.turn_sign > 12. and error > .15 and heading > .12):
                    # Block strong rightward steering toward a right fork; brake
                    # and search left instead of turning into the wrong branch.
                    self.output = (0., 0., 0.)
                    self.stop_since = None
                    self._set_state('BRAKE', now, 'RIGHT FORK GUARD - SEARCHING LEFT')
                    return self.output, (0., 0.)
                if (self.post_junction_left_origin is not None or
                        self.corner_exit_origin is not None):
                    # Limit travel while approaching a selected junction exit
                    # and while reacquiring after its pivot. Image pixels do
                    # not measure chassis clearance, so do not offset the
                    # path toward either boundary without calibration.
                    target = min(target, .10)
                if junction_slow_guard:
                    target = min(target, .08 if (getattr(result, 'junction', False) or valid_left_tip) else .10)
                # Gentle launch speed cap for the initial start-bay exit and
                # S-bend (first 1.6 m before black line #1) so the chassis exits
                # cleanly without surging over the yellow lines.
                launch_cap = None
                if (self.total_distance_m < 1.60 and
                        (self.black_line_stop_count == 0 or
                         self.route_policy == 'start_left' or
                         self.launched_from_start)):
                    if self.total_distance_m < .80:
                        launch_cap = .20
                    else:
                        frac = (self.total_distance_m - .80) / .80
                        launch_cap = .20 + .08 * frac
                    target = min(target, launch_cap)
                post_corner_cap = None
                if (self.black_line_scan_enabled and
                        self.last_corner_turn_done is not None and
                        0. <= now - self.last_corner_turn_done <= 2.5):
                    post_corner_cap = .28
                    target = min(target, post_corner_cap)
                accel_limit = (
                    .30 if launch_cap is not None and self.total_distance_m < .80 else
                    .35 if launch_cap is not None else
                    1.3 if dense_bilateral_bend and not junction_slow_guard and post_corner_cap is None else
                    .6)
                self.output = self._ramp(
                    target, yaw, dt,
                    speed_accel_limit=accel_limit)
                if launch_cap is not None:
                    self.output = (min(self.output[0], launch_cap), self.output[1], self.output[2])
                if post_corner_cap is not None:
                    self.output = (min(self.output[0], post_corner_cap), self.output[1], self.output[2])
                if (self.post_junction_left_origin is not None or
                        self.corner_exit_origin is not None):
                    self.output = (min(self.output[0], .10), self.output[1], self.output[2])
                if getattr(result, 'junction', False) or valid_left_tip:
                    self.output = (min(self.output[0], .08 if not (self.route_policy == 'finish_right') else .10),
                                   self.output[1], self.output[2])
                if valid_left_tip and not straight_junction_pass and self.output[2]*self.turn_sign > 0.:
                    self.output = (self.output[0], self.output[1], 0.)
                if straight_junction_pass:
                    self.output = (min(self.output[0], .10), self.output[1], clip(self.output[2], 6.))
                if partial:
                    self.output = (min(self.output[0], .06), self.output[1], self.output[2])
                if forced_turn:
                    self.output = (min(self.output[0], .08), self.output[1], self.output[2])
                self.last_steer = self.output[2]
                if ((observed and result.valid or image_bend) and
                        not getattr(result, 'junction', False)):
                    self._remember(now, result, odometry)
                if abs(yaw) > 2:
                    self.preferred_side = 1 if yaw > 0 else -1
                bend_direction = getattr(result, 'boundary_bend', 0)
                if bend_direction not in (-1, 1):
                    centers = getattr(result, 'centers', ())
                    bend_direction = (1 if len(centers) == 3 and
                                      centers[0] > centers[-1] else -1)
                bend_label = ('RIGHT' if bend_direction > 0 else 'LEFT')
                self.corner_approach_origin = None
                self.corner_approach_started = None
                self.state, self.reason = ('FOLLOW',
                    ('PASSING STRAIGHT JUNCTION' if straight_junction_pass else
                     'FOLLOWING LARGE BEND - '+bend_label if image_bend else
                     'FORCED TURN '+('RIGHT' if forced_turn > 0 else 'LEFT')
                     if forced_turn else 'FOLLOWING - SPACE TO STOP'))
                return self.output, servo
            if straight_junction_pass and not getattr(result, 'front_blocked', False):
                # Left opening temporarily hid the left yellow border while the
                # straight corridor ahead remains clearly open: keep rolling
                # straight past the side opening instead of turning or searching.
                self.output = self._ramp(min(.08, self.speed), 0., dt)
                self.output = (min(self.output[0], .08), 0., clip(self.output[2], 4.))
                self.last_steer = self.output[2]
                self.state, self.reason = 'FOLLOW', 'PASSING STRAIGHT JUNCTION (OPEN AHEAD)'
                return self.output, servo
            if forced_turn:
                # Dense boundary-tangent evidence may remain decisive even
                # when a corner makes the ordinary centerline fit invalid.
                # Use only the confirmed direction, at crawl speed and for a
                # bounded interval; never continue on a stale turn cue.
                yaw = self.turn_sign*forced_turn*32.
                self.output = self._ramp(min(.08, self.speed), yaw, dt)
                self.output = (min(self.output[0], .08), self.output[1], self.output[2])
                self.last_steer = self.output[2]
                self.state, self.reason = 'FOLLOW', (
                    'FORCED TURN '+('RIGHT' if forced_turn > 0 else 'LEFT')+
                    ' (BOUNDARIES)')
                return self.output, servo
            continuation_yaw = self._continue_confirmed_turn(now, odometry, result)
            if (self.post_junction_left_origin is not None or
                    self.corner_exit_origin is not None or
                    in_corner_turn_cooldown or
                    straight_junction_pass):
                self.turn_continuation = None
                self.turn_command_history.clear()
                continuation_yaw = None
            if (continuation_yaw is not None and left_priority
                    and continuation_yaw*self.turn_sign > 0):
                self.turn_continuation = None
                self.turn_command_history.clear()
                continuation_yaw = None
            confirmed_corner_dir = (
                self.corner_direction
                if (self.corner_direction in (-1, 1) and
                    self.corner_last_seen is not None and
                    0 <= now-self.corner_last_seen <= 4.0)
                else 0)
            live_corner_dir = (getattr(result, 'corner_hint', 0)
                               if (result is not None and
                                   not getattr(result, 'forward_open', False))
                               else 0)
            active_corner_dir = confirmed_corner_dir or live_corner_dir
            if (continuation_yaw is not None and active_corner_dir in (-1, 1) and
                    continuation_yaw*self.turn_sign*active_corner_dir < 0):
                # Never carry a residual turn from a preceding opposite bend
                # into a confirmed dead-end corner (e.g. left bend -> right
                # 90-deg corner); creep straight to the front line instead.
                self.turn_continuation = None
                self.turn_command_history.clear()
                continuation_yaw = None
            if continuation_yaw is not None:
                self.state, self.reason = 'COAST', 'CONFIRMED TURN CONTINUATION'
                coast_limit = (.12 if self.path_tracker is not None and
                               self.path_tracker.mode == 'image' else .06)
                self.output = self._ramp(min(coast_limit, self.speed), continuation_yaw, dt)
                self.output = (min(self.output[0], coast_limit),
                               self.output[1], self.output[2])
                return self.output, servo
            if (odometry_fresh and self.corner_direction in (-1, 1) and
                    self.corner_last_seen is not None and
                    0 <= now-self.corner_last_seen <= 4.0 and
                    result is not None and not getattr(result, 'front_blocked', False)):
                if self.corner_approach_origin is None:
                    self.corner_approach_origin = tuple(odometry)
                    self.corner_approach_started = now
                traveled = math.hypot(odometry[0]-self.corner_approach_origin[0],
                                      odometry[1]-self.corner_approach_origin[1])
                elapsed = now-self.corner_approach_started
                if traveled < .65 and elapsed < 8.5:
                    heading_err = wrap(self.corner_approach_origin[2]-odometry[2])
                    hold_yaw = clip(1.5*heading_err, 6.)
                    self.state, self.reason = 'COAST', (
                        'CORNER CONFIRMED - CREEPING TO FRONT LINE ('+
                        ('RIGHT' if self.corner_direction > 0 else 'LEFT')+')')
                    self.output = self._ramp(min(.08, self.speed), hold_yaw, dt)
                    self.output = (min(self.output[0], .08), 0., hold_yaw)
                    return self.output, servo
            if (result is not None and not getattr(result, 'junction', False) and
                    self.post_junction_left_origin is None and
                    self.corner_exit_origin is None and
                    not blocked(result) and self._can_coast(now, odometry)):
                # Hold the last executed body yaw rate, rather than interpreting
                # an old camera curve as a new body position after moving.
                self.state, self.reason = 'COAST', 'LANE LOST - HOLDING LAST TURN'
                coast_speed = min(.06, self.speed, self.output[0])
                coast_yaw = clip(self.last_good[1], 25)
                if self.path_tracker is not None and self.path_tracker.mode == 'ground':
                    command = self.path_tracker.current(pose, odometry, now)
                    if command is None:
                        self.output = (0., 0., 0.)
                        self.stop_since = None
                        self._set_state('BRAKE', now, self.path_tracker.status)
                        return self.output, (0., 0.)
                    coast_speed = min(coast_speed, command.speed_limit)
                    coast_yaw = clip(self.turn_sign*command.turn(coast_speed), 25)
                self.output = self._ramp(coast_speed, coast_yaw, dt)
                self.output = (min(self.output[0], .06), self.output[1], self.output[2])
                return self.output, servo
            self.output = (0., 0., 0.)
            self.stop_since = None
            self._set_state('BRAKE', now, 'LANE LOST - BRAKING BEFORE VIEW SEARCH')
            return self.output, (0., 0.)

        if self.state == 'STRAIGHT_RECOVERY':
            origin = self.straight_recovery_origin
            if origin is None or self.straight_recovery_started is None:
                self.output = (0., 0., 0.)
                self.stop_since = None
                self._set_state('BRAKE', now, 'STRAIGHT RECOVERY STATE INVALID')
                return self.output, (0., 0.)
            distance = math.hypot(odometry[0]-origin[0], odometry[1]-origin[1])
            rotation = abs(wrap(odometry[2]-origin[2]))
            if (now-self.straight_recovery_started > 10.0 or distance > .60 or
                    rotation > 8):
                self.output = (0., 0., 0.)
                self.stop_since = None
                self._set_state('BRAKE', now, 'STRAIGHT RECOVERY LIMIT - STOPPING')
                return self.output, (0., 0.)
            if new_image:
                if (self.usable(result, observed_only=True) and result.valid and
                        not getattr(result, 'junction', False)):
                    self.straight_recovery_origin = None
                    self.straight_recovery_started = None
                    self.straight_recovery_side = 0
                    self._set_state('FOLLOW', now, 'LANE REACQUIRED - RESUMING')
                    return self.output, self._servo(pose, self.pitch, 0.)
                straight_still_visible = (
                    self._searchable_straight_boundary(result, pose) and
                    result.straight_boundary_side == self.straight_recovery_side)
                if not straight_still_visible:
                    self.output = (0., 0., 0.)
                    self.stop_since = None
                    self._set_state('BRAKE', now,
                                    'STRAIGHT EDGE LOST - STOPPING TO SEARCH')
                    return self.output, (0., 0.)
            elif now-image_time > .20:
                self.output = (0., 0., 0.)
                self.stop_since = None
                self._set_state('BRAKE', now, 'STRAIGHT RECOVERY WAITING FOR VIDEO')
                return self.output, (0., 0.)
            heading_error = wrap(origin[2]-odometry[2])
            yaw_rate = clip(2.0*heading_error, 10.)
            self.output = self._ramp(min(.06, self.speed), yaw_rate, dt)
            self.reason = 'STRAIGHT RECOVERY - SINGLE EDGE / CRAWL'
            return self.output, self._servo(pose, self.pitch, 0.)

        if self.state == 'BRAKE':
            self.output = (0., 0., 0.)
            if (odometry_fresh and not in_corner_turn_cooldown and
                    self.corner_direction in (-1, 1) and
                    self.corner_last_seen is not None and
                    0 <= now-self.corner_last_seen <= 4.0 and
                    abs(wrap(pose[1])) <= 6. and
                    result is not None and not getattr(result, 'front_blocked', False)):
                already_crept = (
                    self.corner_approach_origin is not None and
                    (math.hypot(odometry[0]-self.corner_approach_origin[0],
                                odometry[1]-self.corner_approach_origin[1]) >= .65 or
                     now-self.corner_approach_started >= 8.5))
                if not already_crept:
                    if self.corner_approach_origin is None:
                        self.corner_approach_origin = tuple(odometry)
                        self.corner_approach_started = now
                    self._set_state('COAST', now,
                                    'CORNER CONFIRMED - CREEPING TO FRONT LINE ('+
                                    ('RIGHT' if self.corner_direction > 0 else 'LEFT')+')')
                    return self.output, self._servo(pose, self.pitch, 0.)
            if stationary:
                if self.stop_since is None:
                    self.stop_since = now
                if now-self.stop_since >= .08:
                    self._begin_search(now, odometry)
            else:
                self.stop_since = None
            if self.state == 'BRAKE' and now-self.started > 5:
                return self.stop('CHASSIS DID NOT CONFIRM STOP')
            return self.output, (0., 0.)

        if self.state == 'SEARCH':
            self.output = (0., 0., 0.)
            if self.search_origin is None and odometry_fresh:
                self.search_origin = odometry
            displaced = (odometry_fresh and self.search_origin is not None and
                         (math.hypot(odometry[0]-self.search_origin[0],
                                     odometry[1]-self.search_origin[1]) > .015 or
                          abs(wrap(odometry[2]-self.search_origin[2])) > 2))
            # Standstill is confirmed at entry. Gimbal reaction/encoder spikes
            # must not restart the whole scan while measured chassis pose holds.
            if displaced:
                self._set_state('BRAKE', now, 'WAITING FOR CHASSIS TO STOP')
                self.stop_since = None
                return self.output, (0., 0.)
            if not odometry_fresh and self.search_pending_result is None:
                self.reason = 'SEARCHING CAMERA VIEW; CHASSIS STOPPED (ODOMETRY STALE)'
            acquired_result = None
            if self.search_pending_result is not None:
                if now-self.search_pending_time <= .25:
                    if odometry_fresh:
                        acquired_result = self.search_pending_result
                    else:
                        self.reason = 'TRACK FOUND - WAITING FOR FRESH ODOMETRY'
                        return self.output, (0., 0.)
                else:
                    self.search_pending_result = None
                    self.search_pending_time = None
                    self.search_inferred_count = 0
                    self.search_inferred_direction = 0
                    if not odometry_fresh:
                        self.reason = 'SEARCHING CAMERA VIEW; CHASSIS STOPPED (ODOMETRY STALE)'
            if acquired_result is None:
                in_left_only_phase = (
                    self._left_junction_priority(now) and
                    self.search_left_phase_end > 0 and
                    self.scan_index < self.search_left_phase_end)
                right_view_blocked = in_left_only_phase and wrap(pose[1]) > 6.
                allow_verify = self.scan_index != self.search_verify_block_index
                search_front_blocked = (
                    self.route_policy != 'finish_right' and
                    result is not None and getattr(result, 'front_blocked', False))
                side_straight_cue = (
                    new_image and not right_view_blocked and allow_verify and
                    not search_front_blocked and
                    result is not None and not blocked(result) and
                    not getattr(result, 'junction', False) and
                    abs(wrap(pose[1])) >= 25. and
                    getattr(result, 'straight_boundary_confidence', 0.) >= .72 and
                    getattr(result, 'straight_boundary_side', 0) in (-1, 1))
                if (new_image and not right_view_blocked and not search_front_blocked and
                        self.usable(result, observed_only=True)):
                    acquired_result = result
                    self.search_verify_since = None
                    self.search_inferred_count = 0
                    self.search_inferred_direction = 0
                    self.straight_candidate_count = 0
                    self.straight_candidate_side = 0
                    self.search_side_edge_count = 0
                    self.search_side_edge_sign = 0
                elif (new_image and not right_view_blocked and allow_verify and
                        self._searchable_straight_boundary(result, pose)):
                    self.search_side_edge_count = 0
                    self.search_side_edge_sign = 0
                    side = result.straight_boundary_side
                    if side == self.straight_candidate_side:
                        self.straight_candidate_count += 1
                    else:
                        self.straight_candidate_side = side
                        self.straight_candidate_count = 1
                    if self.straight_candidate_count >= 2 and odometry_fresh:
                        self.search_verify_since = None
                        self.straight_recovery_origin = tuple(odometry)
                        self.straight_recovery_started = now
                        self.straight_recovery_side = side
                        self._set_state('STRAIGHT_RECOVERY', now,
                                        'STRAIGHT EDGE CONFIRMED - CRAWL')
                        return self.output, (0., 0.)
                    if self._search_verify_hold(now):
                        self.reason = ('STRAIGHT EDGE - WAITING FOR FRESH ODOMETRY'
                                       if self.straight_candidate_count >= 2 else
                                       'VERIFYING STRAIGHT EDGE (1/2)')
                        return self.output, (0., 0.)
                elif (new_image and not right_view_blocked and allow_verify and
                        self._searchable_single_boundary_curve(result, pose)):
                    # Briefly freeze the gimbal on the candidate (<= 0.35 s)
                    # to demand one confirming frame before aligning.
                    self.straight_candidate_count = 0
                    self.straight_candidate_side = 0
                    self.search_side_edge_count = 0
                    self.search_side_edge_sign = 0
                    signal = (.6*getattr(result, 'heading', 0.) +
                              .3*getattr(result, 'curvature', 0.) +
                              .1*result.error)
                    direction = 1 if signal > .04 else -1 if signal < -.04 else 0
                    same_direction = (self.search_inferred_count > 0 and
                                      (direction == 0 or self.search_inferred_direction == 0 or
                                       direction == self.search_inferred_direction))
                    self.search_inferred_count = (self.search_inferred_count+1
                        if same_direction else 1)
                    if direction:
                        self.search_inferred_direction = direction
                    if self.search_inferred_count >= 2:
                        self.search_verify_since = None
                        acquired_result = result
                    elif self._search_verify_hold(now):
                        self.reason = 'VERIFYING SINGLE-BOUNDARY CURVE (1/2)'
                        return self.output, (0., 0.)
                elif side_straight_cue:
                    # At a wide search angle (e.g. near +/-95 deg at a right-angle
                    # corner), two fresh frames of a validated straight boundary
                    # confirm that a track lies in that direction: pivot the body
                    # in place to face it rather than driving forward blindly.
                    self.straight_candidate_count = 0
                    self.straight_candidate_side = 0
                    self.search_inferred_count = 0
                    self.search_inferred_direction = 0
                    view_sign = 1 if wrap(pose[1]) > 0 else -1
                    if view_sign == self.search_side_edge_sign:
                        self.search_side_edge_count += 1
                    else:
                        self.search_side_edge_sign = view_sign
                        self.search_side_edge_count = 1
                    if self.search_side_edge_count >= 2:
                        self.search_verify_since = None
                        acquired_result = result
                    elif self._search_verify_hold(now):
                        self.reason = 'VERIFYING WIDE-ANGLE EDGE (1/2)'
                        return self.output, (0., 0.)
                elif new_image:
                    self.search_verify_since = None
                    self.search_inferred_count = 0
                    self.search_inferred_direction = 0
                    self.straight_candidate_count = 0
                    self.straight_candidate_side = 0
                    self.search_side_edge_count = 0
                    self.search_side_edge_sign = 0
                elif (self.search_inferred_count or self.search_side_edge_count or
                        self.straight_candidate_count):
                    if self._search_verify_hold(now):
                        self.reason = 'VERIFYING CANDIDATE (WAITING FOR FRAME)'
                        return self.output, (0., 0.)

            if acquired_result is not None:
                if not odometry_fresh:
                    self.search_pending_result = acquired_result
                    self.search_pending_time = image_time
                    self.reason = 'TRACK FOUND - WAITING FOR FRESH ODOMETRY'
                    return self.output, (0., 0.)
                # A measured pair is accepted immediately; a strong inferred
                # curve or wide-angle straight edge is accepted after 2 frames.
                self.search_pending_result = None
                self.search_pending_time = None
                self.search_side_edge_count = 0
                self.search_side_edge_sign = 0
                self.pitch = max(-25., min(-5., pose[0]))
                self.pitch_status = 'LOCK: SEARCH VIEW'
                self.pitch_next_trial = now+1
                self.target_world_yaw, self.target_world_pitch = pose[3], pose[2]
                self.target_body_yaw = wrap(odometry[2]+pose[1])
                self.align_initial_angle = abs(wrap(pose[1]))
                acq_error = getattr(acquired_result, 'error', None)
                self.acquired = ((now, acq_error,
                                  getattr(acquired_result, 'heading', 0.),
                                  getattr(acquired_result, 'curvature', 0.))
                                 if acq_error is not None and math.isfinite(acq_error)
                                 else None)
                # The sweep has now seen the real path: align to it and drop
                # any older corner guess so it cannot fire a second pivot.
                self.corner_votes.clear()
                self.corner_direction = 0
                self.corner_last_seen = None
                self.corner_blocked_count = 0
                self.corner_approach_origin = None
                self.corner_approach_started = None
                self._set_state('ALIGN_PATH', now, 'TRACK FOUND - ALIGNING CHASSIS WITH CAMERA')
                return self.output, (0., 0.)
            target_pitch, target_yaw = self.waypoints[self.scan_index]
            prev_yaw = self.waypoints[self.scan_index-1][1] if self.scan_index > 0 else 0.
            yaw_step = abs(wrap(target_yaw-prev_yaw))
            waypoint_timeout = max(1.2, yaw_step/35.0 + 0.8)
            reached = abs(pose[0]-target_pitch) <= 2.0 and abs(wrap(pose[1]-target_yaw)) <= 3.0
            if reached or now-self.waypoint_since > waypoint_timeout:
                self.scan_index += 1
                self.waypoint_since = now
                self.search_verify_since = None
                self.pose_progress = self.pose_progress_time = None
                if self.scan_index >= len(self.waypoints):
                    return self.stop('NO RELIABLE TRACK IN SEARCH - REPOSITION AND PRESS R')
                target_pitch, target_yaw = self.waypoints[self.scan_index]
            if not self._motion_progress(now, pose):
                return self.stop('GIMBAL SEARCH STALLED')
            pitch_speed, yaw_speed = self._servo(pose, target_pitch, target_yaw)
            yaw_err = wrap(target_yaw-pose[1])
            if abs(yaw_err) > 1:
                min_sweep = 16. if self.scan_index < self.small_search_count else 24.
                max_sweep = 45. if self.scan_index < self.small_search_count else 85.
                yaw_speed = math.copysign(max(min_sweep, min(abs(yaw_speed), max_sweep)),
                                          yaw_err)
            return self.output, (pitch_speed, yaw_speed)

        if self.state == 'ALIGN_PATH':
            remaining = wrap(self.target_body_yaw-odometry[2])
            # Close the gimbal loop on its ground angle while the body turns.
            # Higher yaw cap allows smooth 90-degree corner pivots without losing lock.
            gimbal = (clip(2.8*(self.target_world_pitch-pose[2])-.18*self.gimbal_rates[2], 24),
                      clip(4*wrap(self.target_world_yaw-pose[3])-.2*self.gimbal_rates[3], 65))
            view_held = (abs(wrap(self.target_world_yaw-pose[3])) <= 3 and
                         abs(self.target_world_pitch-pose[2]) <= 1.5)
            fresh_lane = (new_image and self.usable(result, observed_only=True)
                          and result.valid and abs(result.error) <= .2
                          and abs(getattr(result, 'heading', 0.)) <= .3)
            aligned = abs(remaining) <= 2 and abs(wrap(pose[1])) <= 3
            # With fresh, centered lane evidence, hand over at a small residual
            # angle rather than waiting for near-perfect stationary alignment.
            early = fresh_lane and abs(remaining) <= 5 and abs(wrap(pose[1])) <= 5
            if (aligned or early) and view_held:
                # SEARCH may already have confirmed a sharp inferred curve
                # twice. Recheck the current frame with the same image-mode
                # controller that will steer it on the next FOLLOW tick.
                # Ambiguous junctions and unsupported turns remain blocked.
                current_image_bend = (
                    new_image and self.path_tracker is not None and
                    self.path_tracker.mode == 'image' and
                    self._searchable_single_boundary_curve(result, pose) and
                    self.path_tracker.image_bend_candidate(result))
                if blocked(result) and not current_image_bend:
                    self.output = (0., 0., 0.)
                    self.stop_since = None
                    self._set_state('BRAKE', now, 'ROUTE CONFLICT AFTER ALIGNMENT')
                    return self.output, (0., 0.)
                if self.usable(result, observed_only=True) or current_image_bend:
                    error, heading, curve = result.error, getattr(result, 'heading', 0.), getattr(result, 'curvature', 0.)
                elif self.acquired is not None and now-self.acquired[0] <= max(5., self.align_initial_angle/12. + 3.):
                    _, error, heading, curve = self.acquired
                else:
                    self.output = (0., 0., 0.)
                    self.stop_since = None
                    self._set_state('BRAKE', now, 'ALIGNED - REACQUIRING FORWARD TRACK')
                    return self.output, (0., 0.)
                self.filtered_error = error
                self.last_steer = clip(self.turn_sign*(22*error+8*heading+4*curve), 20)
                self._remember(now, result, odometry)
                self.output = (.04, 0., self.last_steer)
                self.view_drift_since = None
                self._set_state('FOLLOW', now, 'SMALL RESIDUAL - LOW SPEED RESUME' if early and not aligned
                                else 'VIEW ALIGNED - AUTO RESUMING')
                return self.output, self._servo(pose, self.pitch, 0)
            align_timeout = max(5.0, self.align_initial_angle/12.0 + 3.0)
            if now-self.started > align_timeout:
                return self.stop('CHASSIS / CAMERA ALIGNMENT DID NOT CONVERGE')
            self.output = (0., 0., clip(3.0*remaining, 35))
            return self.output, gimbal
        return self.stop('UNKNOWN FOLLOW STATE')
