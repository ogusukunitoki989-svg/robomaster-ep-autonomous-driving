"""Estimate shared bending of observed paint boundaries and request a small pan."""
import math
import numpy as np


def estimate_boundary_bend(mask, anchors):
    """Fit x(s) to dense original-mask samples, s increasing near-to-far.

    Require both boundaries to bend the same way. A tilted straight road is
    not a bend. Image curvature is not a measured ground turning radius.
    """
    if len(anchors) < 3:
        return 0, 0.
    height, width = mask.shape
    anchors = sorted(anchors)
    ys = np.array([p[0] for p in anchors])
    if ys[-1]-ys[0] < height*.1:
        return 0, 0.
    samples = []
    tracked = []
    for y in np.linspace(ys[0], ys[-1], 13).astype(int):
        indices = np.flatnonzero(np.max(mask[max(0, y-1):y+2], axis=0))
        groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1)
        centers = [(g[0]+g[-1])/2 for g in groups if len(g) >= max(3, int(width*.003))]
        if len(centers) < 2:
            continue
        if len(tracked) >= 2:
            (y0, left0, right0), (y1, left1, right1) = tracked[-2:]
            scale = (y-y1)/max(1., y1-y0)
            expected_left = left1+(left1-left0)*scale
            expected_right = right1+(right1-right0)*scale
        else:
            expected_left = np.interp(y, ys, [p[1] for p in anchors])
            expected_right = np.interp(y, ys, [p[2] for p in anchors])
        expected_width = max(width*.16, expected_right-expected_left)
        candidates = []
        for i, left in enumerate(centers):
            for right in centers[i+1:]:
                gap = right-left
                if not width*.16 <= gap <= width*.9:
                    continue
                score = (abs(left-expected_left)+abs(right-expected_right)+
                         .20*abs(gap-expected_width))
                if max(abs(left-expected_left), abs(right-expected_right)) <= width*.16:
                    candidates.append((score, left, right))
        candidates.sort(key=lambda item: item[0])
        if not candidates:
            continue
        if (len(candidates) > 1 and
                candidates[1][0]-candidates[0][0] < width*.008 and
                max(abs(candidates[1][1]-candidates[0][1]),
                    abs(candidates[1][2]-candidates[0][2])) > width*.035):
            continue
        _, left, right = candidates[0]
        tracked.append((y, left, right))
        samples.append((y, left, right))
    if len(samples) < 9:
        return 0, 0.
    data = np.array(samples)
    # Compare near/far local tangents as a second shape cue. A quadratic fit is
    # useful for broad arcs but can reject a corner-like bend as a poor fit.
    # Dense paint samples let the tangent change detect that case without
    # relying on only the three controller scan rows.
    turns = []
    for column in (1, 2):
        far_slope = np.polyfit(data[:4, 0], data[:4, column], 1)[0]
        near_slope = np.polyfit(data[-4:, 0], data[-4:, column], 1)[0]
        far_angle = math.atan2(-far_slope, 1.)
        near_angle = math.atan2(-near_slope, 1.)
        turns.append(math.atan2(math.sin(far_angle-near_angle),
                                math.cos(far_angle-near_angle)))
    if (turns[0]*turns[1] > 0 and
            min(abs(turns[0]), abs(turns[1])) >= math.radians(20)):
        strength = min(1., min(abs(turns[0]), abs(turns[1]))/math.radians(50))
        return (1 if turns[0] > 0 else -1), float(strength)

    s = (ys[-1]-data[:, 0])/(ys[-1]-ys[0])
    if np.ptp(s) < .8:
        return 0, 0.
    coefficients = []
    for column in (1, 2):
        x = data[:, column]/width
        fit = np.polyfit(s, x, 2)
        if np.max(abs(np.polyval(fit, s)-x)) > .008:
            return 0, 0.
        coefficients.append(fit[0])
    left, right = coefficients
    if left*right <= 0 or min(abs(left), abs(right)) < .012:
        return 0, 0.
    strength = min(1., min(abs(left), abs(right))/.10)
    return (1 if left > 0 else -1), float(strength)


class BoundaryPan:
    """Confirm three fresh frames and ramp a forward-looking yaw target to +/-5 deg."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.direction = self.count = 0
        self.desired = self.target = 0.
        self.last_observed = self.last_step = None
        self.status = 'NO CONFIRMED BOUNDARY BEND'

    def observe(self, direction, strength, now):
        if self.last_observed is not None and now <= self.last_observed:
            return
        if self.last_observed is not None and now-self.last_observed > .25:
            self.direction = self.count = 0
            self.desired = 0.
        self.last_observed = now
        if direction not in (-1, 1) or not math.isfinite(strength) or strength <= 0:
            self.direction = self.count = 0
            self.desired = 0.
            self.status = 'STRAIGHT / INSUFFICIENT BOUNDARY EVIDENCE'
            return
        self.count = self.count+1 if direction == self.direction else 1
        if direction != self.direction:
            self.desired = 0.
        self.direction = direction
        if self.count >= 3:
            self.desired = direction*(2+3*min(1., strength))
            self.status = 'BOUNDARIES BEND '+('LEFT' if direction < 0 else 'RIGHT')

    def step(self, now):
        dt = .05 if self.last_step is None else max(0., min(.1, now-self.last_step))
        self.last_step = now
        if self.last_observed is None or now-self.last_observed > .25:
            self.desired = 0.
            self.status = 'BOUNDARY EVIDENCE EXPIRED - RETURN FORWARD'
        self.target += max(-12*dt, min(12*dt, self.desired-self.target))
        return self.target
