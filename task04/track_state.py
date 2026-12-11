"""Offline geometry and bounded motion state; no SDK or actuator access.

Coordinates: chassis x forward, y right; yaw in degrees, positive right.
Ground calibration maps image pixels to ground metres at camera yaw zero.
"""
import json
import math
import numpy as np
from vision_settings import CONTROL_ROWS


def wrap(value):
    return (value+180) % 360-180


def blocked(result):
    return result is not None and (
        getattr(result, 'sharp_turn', False) or
        getattr(result, 'reason', '').startswith((
            'junction ambiguous', 'junction candidate pending stability:')))


class MotionWindow:
    """Bound a pixel/locked-frame fallback by observed travel and heading."""
    def __init__(self):
        self.anchor = None
        self.last = None
        self.distance = 0.0
        self.rotation = 0.0
        self.broken = False

    def begin(self, odometry, pose):
        self.anchor = tuple(pose[:2]) if pose is not None else None
        self.last = odometry
        self.distance = self.rotation = 0.0
        self.broken = False

    def observe(self, odometry, pose):
        if odometry is None or pose is None or self.last is None or self.anchor is None:
            self.broken = True
            return False
        distance = math.hypot(odometry[0]-self.last[0], odometry[1]-self.last[1])
        angle = abs(wrap(odometry[2]-self.last[2]))
        self.distance += distance
        self.rotation += angle
        self.last = odometry
        if (distance > .15 or angle > 12 or self.distance > .18 or
                self.rotation > 15 or abs(pose[0]-self.anchor[0]) > .8 or
                abs(wrap(pose[1]-self.anchor[1])) > 1.5):
            self.broken = True
        return not self.broken


class GroundPath:
    """Optional planar mapping and odometry compensation for a measured camera."""
    def __init__(self, filename):
        with open(filename, encoding='utf-8') as stream:
            config = json.load(stream)
        self.matrix = np.asarray(config['image_to_ground'], dtype=float)
        self.width, self.height = config['image_size']
        self.pitch = float(config['pitch_deg'])
        self.error_scale = float(config['error_scale_m'])
        self.pan_pivot = np.asarray(config.get('pan_pivot_m', [0, 0]), dtype=float)
        if (self.matrix.shape != (3, 3) or not np.isfinite(self.matrix).all() or
                abs(np.linalg.det(self.matrix)) < 1e-12 or
                not all(math.isfinite(v) for v in
                        (self.width, self.height, self.pitch, self.error_scale)) or
                min(self.width, self.height, self.error_scale) <= 0 or
                self.pan_pivot.shape != (2,) or not np.isfinite(self.pan_pivot).all()):
            raise ValueError('invalid measured ground calibration')
        self.world = None
        self.observed_at = None
        self.window = MotionWindow()

    @staticmethod
    def rotate(points, degrees):
        angle = math.radians(degrees)
        c, s = math.cos(angle), math.sin(angle)
        return np.asarray(points) @ np.array([[c, s], [-s, c]])

    def remember(self, centers, pose, odometry, now, image_size):
        self.world = None
        if (len(centers) != 3 or pose is None or odometry is None or
                tuple(image_size) != (self.width, self.height) or
                abs(pose[0]-self.pitch) > .8):
            return False
        pixels = np.array([[x*self.width, row*self.height, 1.0]
                           for x, row in zip(centers, CONTROL_ROWS)])
        rays = pixels @ self.matrix.T
        if np.any(np.abs(rays[:, 2]) < 1e-8):
            return False
        ground = rays[:, :2]/rays[:, 2:]
        if not np.isfinite(ground).all() or np.any(ground[:, 0] <= 0):
            return False
        # Mapping is measured at yaw zero; include current relative camera pan.
        body = self.rotate(ground-self.pan_pivot, pose[1])+self.pan_pivot
        self.world = self.rotate(body, odometry[2]) + np.asarray(odometry[:2])
        self.observed_at = now
        self.window.begin(odometry, pose)
        return True

    def current(self, pose, odometry, now):
        if (self.world is None or now-self.observed_at > 1.5 or
                not self.window.observe(odometry, pose)):
            return None
        points = self.rotate(self.world-np.asarray(odometry[:2]), -odometry[2])
        if np.any(points[:, 0] <= .02):
            return None
        far, middle, near = points
        heading = math.atan2(far[1]-near[1], far[0]-near[0])
        a, b, c = middle-near, far-middle, far-near
        denominator = np.linalg.norm(a)*np.linalg.norm(b)*np.linalg.norm(c)
        curvature = 2*(a[0]*b[1]-a[1]*b[0])/max(denominator, 1e-9)
        # Positive lateral error and positive heading both request right yaw.
        error = float(np.clip(middle[1]/self.error_scale, -1, 1))
        return error, float(np.clip(heading, -1, 1)), float(np.clip(curvature*.25, -1, 1))
