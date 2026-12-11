"""Rolling curve targets: image servo, or metric pursuit with measured calibration."""
from dataclasses import dataclass
import math

import numpy as np
from track_state import GroundPath, blocked
from vision_settings import CONTROL_ROWS


@dataclass
class CurveCommand:
    yaw: float = 0.
    curvature: float = None
    speed_limit: float = .12
    yaw_limit: float = 40.

    def turn(self, speed):
        return self.yaw if self.curvature is None else math.degrees(speed*self.curvature)


def sample_path(points):
    """Piecewise Hermite path through the body origin and all three ground points."""
    points = np.asarray(points, dtype=float)
    points = points[np.argsort(points[:, 0])]
    points = np.vstack(([0., 0.], points))
    x, y = points.T
    if np.any(np.diff(x) < .01):
        return None
    slopes = np.gradient(y, x)
    slopes[0] = 0.  # start along the measured vehicle forward axis
    output = []
    for i in range(len(x)-1):
        t = np.linspace(0, 1, 24, endpoint=i == len(x)-2)
        dx = x[i+1]-x[i]
        lateral = ((2*t**3-3*t**2+1)*y[i] + (t**3-2*t**2+t)*dx*slopes[i]
                   + (-2*t**3+3*t**2)*y[i+1] + (t**3-t**2)*dx*slopes[i+1])
        output.extend(zip(x[i]+t*dx, lateral))
    return np.asarray(output)


class CurveTracker:
    # Image-bearing PID: error is in degrees and output is chassis yaw rate
    # in degrees/second. The small integral is limited to straight, observed
    # lane frames; the filtered derivative damps camera/actuator lag.
    IMAGE_PID_KP = .90
    IMAGE_PID_KI = .015
    IMAGE_PID_KD = .045
    IMAGE_PID_I_LIMIT = 24.0
    IMAGE_PID_D_FILTER = .35

    def __init__(self, mode='image', calibration=None, lookahead=.25):
        if mode not in ('image', 'ground') or not .1 <= lookahead <= .8:
            raise ValueError('invalid curve tracking settings')
        if mode == 'ground' and calibration is None:
            raise ValueError('ground tracking requires a measured calibration file')
        self.mode, self.lookahead = mode, lookahead
        self.ground = GroundPath(calibration) if mode == 'ground' else None
        self.reset()

    def reset(self):
        self.world = None
        self.saved_at = None
        self.target_pixel = None
        self.progress = 0
        self._reset_image_pid()
        self.status = self.mode.upper()+' CURVE: WAITING FOR THREE POINTS'

    def _reset_image_pid(self):
        self.image_pid_integral = 0.
        self.image_pid_previous_error = None
        self.image_pid_previous_time = None
        self.image_pid_derivative = 0.

    def image_bend_candidate(self, result):
        """Accept only a well-supported, unambiguous image-space sharp bend."""
        if (self.mode != 'image' or result is None or
                getattr(result, 'junction', False)):
            return False
        centers = getattr(result, 'centers', ())
        if (len(centers) != 3 or
                not all(math.isfinite(x) and .03 <= x <= .97 for x in centers) or
                getattr(result, 'confidence', 0.) < .72):
            return False
        reason = getattr(result, 'reason', '')
        boundary_direction = getattr(result, 'boundary_bend', 0)
        boundary_strength = getattr(result, 'boundary_bend_strength', 0.)
        boundary_confirmed = (boundary_direction in (-1, 1) and
                              math.isfinite(boundary_strength) and
                              boundary_strength >= .55)
        dense_bilateral_curve = reason.startswith('dense-boundary curve:')
        if dense_bilateral_curve:
            path_points = getattr(result, 'path_points', ())
            if len(path_points) < 6:
                return False
            if (boundary_confirmed and abs(centers[0]-centers[-1]) >= .12 and
                    (1 if centers[0] > centers[-1] else -1) != boundary_direction):
                return False
            if getattr(result, 'sharp_turn', False) and not boundary_confirmed:
                return False
            return True
        # The vision fallback has already checked yellow/blue/gray support and
        # lane-width continuity. A sharp single-edge estimate is usable only
        # when its independent tangent cue confirms the same bend.
        single_boundary_curve = reason.startswith('single-boundary curve:')
        if single_boundary_curve:
            if getattr(result, 'sharp_turn', False) and not boundary_confirmed:
                return False
            if boundary_confirmed:
                geometry_direction = 1 if centers[0] > centers[-1] else -1
                if abs(centers[0]-centers[-1]) >= .12 and geometry_direction != boundary_direction:
                    return False
            return True
        first, second = centers[1]-centers[0], centers[2]-centers[1]
        smooth_centerline = (first*second >= -.008 and
                             abs(centers[0]-centers[1]) <= .26 and
                             abs(centers[1]-centers[2]) <= .26 and
                             abs(centers[0]-2*centers[1]+centers[2]) <= .16)
        route = getattr(result, 'route', 'normal')
        if not getattr(result, 'sharp_turn', False):
            inferred = reason.startswith(('repaired gap:', 'interpolated gap:',
                                          'trajectory memory:',
                                          'two-row continuation:'))
            geometry_severity = max(abs(centers[0]-centers[-1]),
                                    abs(float(getattr(result, 'curvature', 0.) or 0.)))
            clear_large_curve = (route == 'normal' and not inferred and
                                 getattr(result, 'confidence', 0.) >= .80 and
                                 smooth_centerline and geometry_severity >= .20)
            if not clear_large_curve:
                return False
            if (boundary_confirmed and abs(centers[0]-centers[-1]) >= .12 and
                    (1 if centers[0] > centers[-1] else -1) != boundary_direction):
                return False
            return True
        clean_full_corridor = (route == 'normal' and
                               not reason.startswith(('junction', 'repaired gap:',
                                                      'interpolated gap:')) and
                               getattr(result, 'confidence', 0.) >= .90 and
                               abs(centers[0]-centers[-1]) >= .24 and
                               smooth_centerline)
        if not boundary_confirmed and not clean_full_corridor:
            return False
        # For a two-edge sharp turn, require centerline direction to agree
        # with measured boundary tangents whenever the centerline is decisive.
        if abs(centers[0]-centers[-1]) >= .12:
            geometry_direction = 1 if centers[0] > centers[-1] else -1
            if boundary_confirmed and geometry_direction != boundary_direction:
                return False
        return True

    def observe(self, result, pose, odometry, now):
        self.target_pixel = None
        centers = getattr(result, 'centers', ())
        reason = getattr(result, 'reason', '')
        recoverable_bend = self.image_bend_candidate(result)
        if ((blocked(result) and not recoverable_bend) or len(centers) != 3 or
                not all(math.isfinite(x) and 0 <= x <= 1 for x in centers)):
            if self.mode == 'image':
                self._reset_image_pid()
            self.status = 'CURVE: THREE POINTS UNAVAILABLE'
            return None
        if self.mode == 'image':
            # Quadratic Bezier interpolation in normalized image coordinates.
            # This is angular image feedback, NOT a metres-per-pixel model.
            far, middle, near = centers
            dense_points = getattr(result, 'path_points', ())
            dense_path = None
            if len(dense_points) >= 6:
                candidate_path = np.asarray(dense_points, dtype=float)
                if (candidate_path.ndim == 2 and candidate_path.shape[1] == 2 and
                        np.isfinite(candidate_path).all() and
                        np.all((candidate_path[:, 0] >= 0) &
                               (candidate_path[:, 0] <= 1)) and
                        np.all((candidate_path[:, 1] >= .45) &
                               (candidate_path[:, 1] <= .90))):
                    dense_path = candidate_path[np.argsort(candidate_path[:, 1])]
            center_span = abs(far-near)
            if dense_path is not None:
                center_span = max(center_span,
                                  float(np.ptp(dense_path[:, 0])))
            curvature = abs(float(getattr(result, 'curvature', 0.) or 0.))
            boundary_strength = getattr(result, 'boundary_bend_strength', 0.)
            boundary_strength = (boundary_strength if math.isfinite(boundary_strength)
                                 else 0.)
            bend_severity = min(1., max(
                0., (center_span-.10)/.22,
                curvature/.32,
                boundary_strength if getattr(result, 'boundary_bend', 0) in (-1, 1)
                else 0.))
            tangent_error = None
            if dense_path is not None:
                tangents = np.arctan2(np.diff(dense_path[:, 0]),
                                      np.maximum(np.diff(dense_path[:, 1]), 1e-4))
                if len(tangents) >= 4:
                    window = max(2, len(tangents)//4)
                    tangent_change = abs(float(
                        np.median(tangents[-window:])-np.median(tangents[:window])))
                    bend_severity = max(
                        bend_severity,
                        min(1., tangent_change/math.radians(45)))
            large_bend = (bend_severity >= .55 or recoverable_bend or
                          getattr(result, 'sharp_turn', False))
            # Move the visual carrot a little closer as curvature grows. This
            # shortens the image-space preview in tight bends and reduces the
            # late-turning behavior of a fixed row target.
            row = .76 + .025*bend_severity
            if dense_path is not None:
                x = float(np.interp(row, dense_path[:, 1], dense_path[:, 0]))
            else:
                raw_control = 2*middle-.5*(far+near)
                # A sharp bend can put the quadratic control point just
                # outside the image even when every observation is valid.
                control = float(np.clip(raw_control, 0., 1.))
                t = (row-CONTROL_ROWS[0])/(CONTROL_ROWS[-1]-CONTROL_ROWS[0])
                x = (1-t)**2*far+2*(1-t)*t*control+t*t*near
            lateral = 2*(x-.5)
            forward = 2*(1-row)
            # Small-pan angular approximation: convert camera-relative bearing
            # to body-relative path error, then apply the tuned image PID.
            # This remains angular image feedback, not metric path control.
            error = math.degrees(math.atan2(lateral, forward))
            if dense_path is not None and bend_severity > .15:
                far_row = max(float(dense_path[0, 1]), row-.05)
                near_row = min(float(dense_path[-1, 1]), row+.05)
                if near_row-far_row > .02:
                    far_x = float(np.interp(far_row, dense_path[:, 1],
                                            dense_path[:, 0]))
                    near_x = float(np.interp(near_row, dense_path[:, 1],
                                             dense_path[:, 0]))
                    tangent_error = math.degrees(math.atan2(
                        far_x-near_x, near_row-far_row))
                    # A small path-tangent feed-forward helps the chassis
                    # begin turning before the carrot reaches a 90-degree
                    # corner, while the point bearing remains the main term.
                    error += .20*bend_severity*tangent_error
            error += pose[1]
            dt = (.05 if self.image_pid_previous_time is None else
                  max(.025, min(.20, now-self.image_pid_previous_time)))
            if self.image_pid_previous_error is None:
                derivative = 0.
            else:
                raw_derivative = (error-self.image_pid_previous_error)/dt
                derivative = (self.image_pid_derivative +
                              self.IMAGE_PID_D_FILTER*(raw_derivative-
                                                       self.image_pid_derivative))

            observed_straight = (
                result.valid and not getattr(result, 'junction', False) and
                not getattr(result, 'sharp_turn', False) and
                abs(getattr(result, 'heading', 0.)) < .22 and
                abs(getattr(result, 'curvature', 0.)) < .12 and
                abs(error) < 14 and abs(pose[1]) <= 6)
            if observed_straight:
                proposed_integral = float(np.clip(
                    self.image_pid_integral+error*dt,
                    -self.IMAGE_PID_I_LIMIT, self.IMAGE_PID_I_LIMIT))
            else:
                proposed_integral = self.image_pid_integral*math.exp(-dt/.75)
            kp = self.IMAGE_PID_KP*(1.+.25*bend_severity)
            kd = self.IMAGE_PID_KD*(1.+.15*bend_severity)
            yaw_limit = 40.+12.*bend_severity if large_bend else 40.
            unconstrained = (kp*error +
                             self.IMAGE_PID_KI*proposed_integral +
                             kd*derivative)
            if (observed_straight and abs(unconstrained) > yaw_limit and
                    unconstrained*error > 0):
                proposed_integral = self.image_pid_integral
                unconstrained = (kp*error +
                                 self.IMAGE_PID_KI*proposed_integral +
                                 kd*derivative)
            self.image_pid_integral = proposed_integral
            self.image_pid_previous_error = error
            self.image_pid_previous_time = now
            self.image_pid_derivative = derivative
            yaw = max(-yaw_limit, min(yaw_limit, unconstrained))
            limit = 1.5*max(.4, 1-.6*abs(yaw)/yaw_limit)
            dense_bilateral_bend = (
                reason.startswith('dense-boundary curve:') and
                dense_path is not None)
            if large_bend and dense_bilateral_bend:
                # A confirmed path from both observed borders can carry more
                # forward speed than a one-border width estimate.
                limit = min(limit, .65-.12*bend_severity)
            elif large_bend:
                # Keep the existing crawl limit on inferred single-border or
                # sparse three-row curves where lateral clearance is uncertain.
                limit = min(limit, .26-.08*bend_severity)
            self.target_pixel = (x, row)
            path_label = ('DENSE BEND' if dense_path is not None and large_bend else
                          'DENSE PATH' if dense_path is not None else
                          'LARGE BEND' if large_bend else 'ROLLING TARGET')
            speed_range = (
                ' | BEND DRIVE 0.35-CAP {:.2f} m/s'.format(limit)
                if large_bend and dense_bilateral_bend else '')
            self.status = ('IMAGE PID {:.2f}/{:.3f}/{:.2f} | {}{} | NO METRIC CALIBRATION'
                           .format(kp, self.IMAGE_PID_KI, kd,
                                   path_label, speed_range))
            return CurveCommand(yaw=yaw, speed_limit=limit,
                                yaw_limit=yaw_limit)
        # Only measured, stable double-edge frames may replace a metric path.
        reason = getattr(result, 'reason', '')
        inferred = reason.startswith(('single-edge', 'single-boundary estimate:',
                                      'single-boundary curve:',
                                      'dense-boundary curve:',
                                      'repaired gap:', 'interpolated gap:',
                                      'trajectory memory:', 'two-row continuation:'))
        if not result.valid or inferred:
            self.status = 'GROUND CURVE: WAITING FOR MEASURED DOUBLE EDGES'
            return None
        height, width = result.overlay.shape[:2]
        if not self.ground.remember(centers, pose, odometry, now, (width, height)):
            self.status = 'GROUND CURVE: CALIBRATION / VIEW MISMATCH'
            return None
        body = self.ground.rotate(self.ground.world-np.asarray(odometry[:2]), -odometry[2])
        path = sample_path(body)
        if path is None:
            self.status = 'GROUND CURVE: INVALID FORWARD PATH'
            return None
        self.world = self.ground.rotate(path, odometry[2])+np.asarray(odometry[:2])
        self.saved_at, self.progress = now, 0
        return self.current(pose, odometry, now)

    def current(self, pose, odometry, now):
        """Pursue a saved metric curve using measured progress; never extend its end."""
        if (self.world is None or not 0 <= now-self.saved_at <= 1.5
                or not self.ground.window.observe(odometry, pose)):
            self.status = 'GROUND CURVE: PATH EXPIRED / VIEW CHANGED'
            return None
        body = self.ground.rotate(self.world-np.asarray(odometry[:2]), -odometry[2])
        self.progress += int(np.argmin(np.linalg.norm(body[self.progress:], axis=1)))
        remaining = body[self.progress:]
        if len(remaining) < 2 or np.linalg.norm(remaining[-1]) < .08:
            self.status = 'GROUND CURVE: END REACHED; NEED NEW PATH'
            return None
        distances = np.cumsum(np.r_[0., np.linalg.norm(np.diff(remaining, axis=0), axis=1)])
        index = min(int(np.searchsorted(distances, self.lookahead)), len(remaining)-1)
        forward, lateral = remaining[index]
        if forward <= .02:
            self.status = 'GROUND CURVE: TARGET BEHIND VEHICLE'
            return None
        curvature = 2*lateral/max(forward*forward+lateral*lateral, 1e-6)
        limit = min(1.5, math.sqrt(.12/max(abs(curvature), 1e-6)))
        self.status = 'GROUND CURVE: ROLLING PURE PURSUIT'
        return CurveCommand(curvature=curvature, speed_limit=limit)
