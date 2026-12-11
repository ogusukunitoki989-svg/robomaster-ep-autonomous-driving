"""Experimental track perception for recorded 640x360 camera frames.

Returns a visual estimate only: confidence is a heuristic, not measured accuracy.
Turn/route/obstacle and camera-pose validity require independent checks. No SDK.
"""
from dataclasses import dataclass, replace
import time
from typing import Optional

import cv2
import numpy as np
from track_mask_processing import repair_curve_gaps, repair_straight_gaps
from vision_settings import CONTROL_ROWS
from boundary_bend import estimate_boundary_bend
from road_region import analyze_road_topology


def yellow_mask(hsv):
    """Build the yellow paint binary mask shared with the preview tool."""
    mask = cv2.inRange(hsv, np.array([12, 30, 45], np.uint8),
                       np.array([52, 255, 255], np.uint8))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


@dataclass(frozen=True)
class LaneResult:
    valid: bool
    error: Optional[float]
    sharp_turn: bool
    confidence: float
    reason: str
    overlay: np.ndarray
    route: str = 'normal'
    junction: bool = False
    centers: tuple = ()
    heading: float = 0.0
    curvature: float = 0.0
    boundary_rows: tuple = ()
    boundary_bend: int = 0
    boundary_bend_strength: float = 0.
    far_scan_adaptive: bool = False
    search_hint: int = 0
    straight_boundary_confidence: float = 0.
    straight_boundary_side: int = 0
    path_points: tuple = ()
    corner_hint: int = 0
    front_blocked: bool = False
    junction_left_tip: Optional[tuple] = None
    forward_open: bool = False
    finish_bay_seen: bool = False
    finish_bay_both_outer: bool = False
    finish_bay_error: Optional[float] = None
    finish_end_wall_y: Optional[float] = None
    finish_bay_near_y: Optional[float] = None
    finish_bay_left_blocked: bool = False
    finish_bay_right_blocked: bool = False
    finish_bay_heading: float = 0.0
    finish_end_wall_slope: Optional[float] = None
    black_line_seen: bool = False
    black_line_y: Optional[float] = None
    black_line_span: Optional[tuple] = None


def _segments(row, minimum):
    indices = np.flatnonzero(row)
    if len(indices) == 0:
        return []
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return [(int(g[0]), int(g[-1])) for g in groups if len(g) >= minimum]


def _fraction(mask, y, x0, x1):
    h, w = mask.shape
    x0, x1 = max(0, int(x0)), min(w, int(x1))
    if x1 - x0 < max(4, int(w * .008)):
        return None
    return float(np.mean(mask[max(0, y - 2):min(h, y + 3), x0:x1] != 0))


def detect_finish_bay(hsv, yellow=None, blue=None, return_near_y=False):
    """Detect the dual start/finish bay (left=START, right=FINISH) and end wall.

    Returns (seen, both_outer, right_bay_error, end_wall_y):
    - seen: True when the unique center yellow divider (gray/ink on both sides,
      no blue) paired with the right finish-bay border is observed across rows.
    - both_outer: True when both left and right outer blue borders are also
      visible on the same scan row (high-confidence Y-fork entrance cue).
    - right_bay_error: normalized [-1, +1] horizontal offset of the RIGHT
      (FINISH) bay center from image center; positive steers right into the bay.
    - end_wall_y: normalized [0, 1] vertical position of the horizontal yellow
      end line backed by the blue mat at the far end of the finish bay.
    """
    h0, w0 = hsv.shape[:2]
    tw, th = 320, 180
    if w0 > tw or h0 > th:
        hsv_s = cv2.resize(hsv, (tw, th), interpolation=cv2.INTER_AREA)
        y_s = (cv2.resize(yellow, (tw, th), interpolation=cv2.INTER_NEAREST)
               if yellow is not None else yellow_mask(hsv_s))
        b_s = (cv2.resize(blue, (tw, th), interpolation=cv2.INTER_NEAREST)
               if blue is not None else
               cv2.inRange(hsv_s, np.array([85, 115, 30], np.uint8),
                           np.array([135, 255, 255], np.uint8)))
    else:
        hsv_s = hsv
        y_s = yellow_mask(hsv_s) if yellow is None else yellow
        b_s = (cv2.inRange(hsv_s, np.array([85, 115, 30], np.uint8),
                           np.array([135, 255, 255], np.uint8))
               if blue is None else blue)
    sh, sw = hsv_s.shape[:2]
    # Use vivid yellow tape mask (S >= 80) for dual-bay detection so warm beige
    # floor tiles outside the blue mat are never mistaken for yellow dividers.
    y_vivid = cv2.inRange(hsv_s, np.array([14, 80, 65], np.uint8),
                          np.array([50, 255, 255], np.uint8))
    y_s = cv2.bitwise_and(y_s, y_vivid)
    # Surface mask accepts both gray mat AND dark black printed characters
    # ("起点" / "终点"), rejecting only blue mat and yellow tape.
    non_barrier = cv2.bitwise_not(cv2.bitwise_or(y_s, b_s))

    right_bay_pts = []
    divider_only_pts = []
    for frac in (0.38, 0.44, 0.50, 0.56, 0.62, 0.68, 0.74, 0.80, 0.86, 0.92):
        y = int(sh * frac)
        row = np.max(y_s[max(0, y-1):min(sh, y+2)], axis=0)
        segs = _segments(row, max(2, int(sw * 0.006)))
        if not segs:
            continue
        span = max(8, int(sw * 0.06))
        dividers = []
        for idx, (a, b) in enumerate(segs):
            if b - a > sw * 0.14 or a - span < 0 or b + span >= sw:
                continue
            bl = float(np.mean(b_s[max(0, y-1):min(sh, y+2), a-span:a-1] != 0))
            br = float(np.mean(b_s[max(0, y-1):min(sh, y+2), b+2:b+span] != 0))
            sl = float(np.mean(non_barrier[max(0, y-1):min(sh, y+2), a-span:a-1] != 0))
            sr = float(np.mean(non_barrier[max(0, y-1):min(sh, y+2), b+2:b+span] != 0))
            if bl <= 0.08 and br <= 0.08 and sl >= 0.55 and sr >= 0.55:
                dividers.append((idx, a, b))
        if not dividers:
            continue
        best = None
        for idx, ma, mb in dividers:
            for ridx in range(idx + 1, len(segs)):
                ra, rb = segs[ridx]
                bay_w = ra - mb
                if not sw * 0.08 <= bay_w <= sw * 0.65:
                    continue
                b_in = (float(np.mean(b_s[max(0, y-1):min(sh, y+2), mb+2:ra-1] != 0))
                        if ra - mb > 4 else 1.0)
                if b_in > 0.10:
                    continue
                b_out_r = (float(np.mean(b_s[max(0, y-1):min(sh, y+2),
                                             min(sw-1, rb+1):min(sw, rb+18)] != 0))
                           if rb < sw - 4 else 0.0)
                if b_out_r >= 0.25:
                    has_left_outer = False
                    for lidx in range(0, idx):
                        la, lb = segs[lidx]
                        left_bay_w = ma - lb
                        if left_bay_w >= sw * 0.07 and 0.35 * bay_w <= left_bay_w <= 2.6 * bay_w:
                            # Left bay interior must also be gray road (not blue mat).
                            b_in_l = (float(np.mean(b_s[max(0, y-1):min(sh, y+2), lb+2:ma-1] != 0))
                                      if ma - lb > 4 else 1.0)
                            if b_in_l > 0.10:
                                continue
                            b_out_l = (float(np.mean(b_s[max(0, y-1):min(sh, y+2),
                                                         max(0, la-18):max(1, la-1)] != 0))
                                       if la > 4 else 0.0)
                            if b_out_l >= 0.20:
                                has_left_outer = True
                                break
                    best = (frac, (mb + ra) / (2.0 * sw), (ma + mb) / (2.0 * sw),
                            ra / sw, has_left_outer)
                    break
            if best:
                break
        if best:
            right_bay_pts.append(best)
        else:
            # Close inside the finish bay, the right outer stripe may leave the
            # right edge of the frame while the center divider stays visible on
            # the left half of the view.
            for _, ma, mb in dividers:
                mx = (ma + mb) / (2.0 * sw)
                if 0.06 <= mx <= 0.62:
                    divider_only_pts.append((frac, mx))
                    break

    both_outer = sum(1 for p in right_bay_pts if p[4]) >= 2
    seen = len(right_bay_pts) >= 2
    right_bay_error = None
    if seen:
        # Weight closer rows slightly more for smooth centering into right bay.
        cx = float(np.mean([p[1] for p in right_bay_pts[-3:]]))
        right_bay_error = max(-1.0, min(1.0, (cx - 0.5) * 2.0))
    elif len(divider_only_pts) >= 2:
        # Fallback inside the bay when the right outer stripe has exited the
        # right edge: use perspective-scaled half-bay width so the car stays
        # well clear of the center divider yellow line even right at the wall.
        recent = divider_only_pts[-3:]
        est_centers = [
            min(0.95, mx + (0.22 + 0.36 * max(0.0, frac - 0.45)))
            for frac, mx in recent
        ]
        cx = float(np.mean(est_centers))
        right_bay_error = max(-1.0, min(1.0, (cx - 0.5) * 2.0))

    # Detect the horizontal yellow end-line backed by blue mat across the top
    # of the right finish bay (or upper-right span when inside the bay).
    end_wall_y = None
    if right_bay_pts:
        x0 = max(0, int(min(p[2] for p in right_bay_pts) * sw))
        x1 = min(sw, int(max(p[3] for p in right_bay_pts) * sw))
    elif divider_only_pts:
        x0 = max(0, int(float(np.mean([p[1] for p in divider_only_pts])) * sw) + 4)
        x1 = int(sw * 0.94)
    else:
        x0, x1 = int(sw * 0.35), int(sw * 0.90)
    if x1 - x0 >= int(sw * 0.14):
        for y in range(int(sh * 0.26), int(sh * 0.86)):
            band = y_s[max(0, y-1):min(sh, y+2), x0:x1]
            yc = float(np.mean(np.any(band != 0, axis=0)))
            ba = float(np.mean(b_s[max(0, y-8):max(1, y-1), x0:x1] != 0))
            if yc >= 0.42 and ba >= 0.28:
                end_wall_y = y / float(sh)
                break
    near_y = (max((p[0] for p in right_bay_pts), default=None)
              if right_bay_pts else
              max((p[0] for p in divider_only_pts), default=None))
    # Near-wheel anti-line-crossing guard: measure blue mat / vivid yellow tape
    # in the bottom-left and bottom-right corners right ahead of the front wheels
    # so lateral mecanum strafing NEVER pushes a wheel onto an angled inner corner
    # or side yellow border.
    barrier_s = cv2.bitwise_or(y_s, b_s)
    y_guard0, y_guard1 = int(sh * 0.74), int(sh * 0.98)
    left_near_ratio = float(np.mean(barrier_s[y_guard0:y_guard1, 0:int(sw * 0.30)] != 0))
    right_near_ratio = float(np.mean(barrier_s[y_guard0:y_guard1, int(sw * 0.70):sw] != 0))
    left_blocked = left_near_ratio >= 0.08
    right_blocked = right_near_ratio >= 0.08
    if return_near_y:
        return seen, both_outer, right_bay_error, end_wall_y, near_y, left_blocked, right_blocked
    return seen, both_outer, right_bay_error, end_wall_y


def detect_finish_bay_alignment(hsv, yellow=None, blue=None, end_wall_y=None):
    """Estimate finish-bay centerline heading and horizontal end-wall tilt.

    Returns ``(bay_heading, wall_slope)``:
    - ``bay_heading``: normalized [-1, +1] slope of the right FINISH bay
      centerline (far center minus near center). Negative means the nose is
      angled right relative to the bay and should steer left to straighten.
    - ``wall_slope``: fitted dy/dx of the far horizontal yellow end-line backed
      by blue mat (negative = left-low / right-high = nose angled right, steer
      left to square up; positive = nose angled left, steer right).
    """
    h0, w0 = hsv.shape[:2]
    tw, th = 320, 180
    if w0 > tw or h0 > th:
        hsv_s = cv2.resize(hsv, (tw, th), interpolation=cv2.INTER_AREA)
        y_s = (cv2.resize(yellow, (tw, th), interpolation=cv2.INTER_NEAREST)
               if yellow is not None else yellow_mask(hsv_s))
        b_s = (cv2.resize(blue, (tw, th), interpolation=cv2.INTER_NEAREST)
               if blue is not None else
               cv2.inRange(hsv_s, np.array([85, 115, 30], np.uint8),
                           np.array([135, 255, 255], np.uint8)))
    else:
        hsv_s = hsv
        y_s = yellow_mask(hsv_s) if yellow is None else yellow
        b_s = (cv2.inRange(hsv_s, np.array([85, 115, 30], np.uint8),
                           np.array([135, 255, 255], np.uint8))
               if blue is None else blue)
    sh, sw = hsv_s.shape[:2]
    y_vivid = cv2.inRange(hsv_s, np.array([14, 80, 65], np.uint8),
                          np.array([50, 255, 255], np.uint8))
    y_s = cv2.bitwise_and(y_s, y_vivid)
    non_barrier = cv2.bitwise_not(cv2.bitwise_or(y_s, b_s))

    # 1) Measure right-bay centerline heading across scan rows.
    bay_centers = []
    for frac in (0.42, 0.50, 0.58, 0.66, 0.74, 0.82):
        y = int(sh * frac)
        row = np.max(y_s[max(0, y-1):min(sh, y+2)], axis=0)
        segs = _segments(row, max(2, int(sw * 0.006)))
        if len(segs) < 2:
            continue
        span = max(8, int(sw * 0.06))
        for idx, (ma, mb) in enumerate(segs):
            if mb - ma > sw * 0.14 or ma - span < 0 or mb + span >= sw:
                continue
            bl = float(np.mean(b_s[max(0, y-1):min(sh, y+2), ma-span:ma-1] != 0))
            br = float(np.mean(b_s[max(0, y-1):min(sh, y+2), mb+2:mb+span] != 0))
            sl = float(np.mean(non_barrier[max(0, y-1):min(sh, y+2), ma-span:ma-1] != 0))
            sr = float(np.mean(non_barrier[max(0, y-1):min(sh, y+2), mb+2:mb+span] != 0))
            if not (bl <= 0.08 and br <= 0.08 and sl >= 0.55 and sr >= 0.55):
                continue
            for ridx in range(idx + 1, len(segs)):
                ra, rb = segs[ridx]
                bay_w = ra - mb
                if not sw * 0.08 <= bay_w <= sw * 0.65:
                    continue
                b_in = (float(np.mean(b_s[max(0, y-1):min(sh, y+2), mb+2:ra-1] != 0))
                        if ra - mb > 4 else 1.0)
                b_out_r = (float(np.mean(b_s[max(0, y-1):min(sh, y+2),
                                             min(sw-1, rb+1):min(sw, rb+18)] != 0))
                           if rb < sw - 4 else 0.0)
                if b_in <= 0.10 and b_out_r >= 0.25:
                    bay_centers.append((frac, (mb + ra) / (2.0 * sw)))
                    break
            if bay_centers and bay_centers[-1][0] == frac:
                break

    bay_heading = 0.0
    if len(bay_centers) >= 2 and (bay_centers[-1][0] - bay_centers[0][0]) >= 0.12:
        bay_heading = max(-1.0, min(1.0, 2.5 * (bay_centers[0][1] - bay_centers[-1][1])))

    # 2) Measure slope (dy/dx) of the horizontal yellow end-line backed by blue.
    wall_slope = None
    y_lo = int(sh * (max(0.32, end_wall_y - 0.14) if end_wall_y is not None else 0.48))
    y_hi = int(sh * (min(0.97, end_wall_y + 0.18) if end_wall_y is not None else 0.97))
    if y_hi - y_lo >= 10:
        pts = []
        for x in range(int(sw * 0.08), int(sw * 0.92), 4):
            col_y = np.flatnonzero(y_s[y_lo:y_hi, x])
            if len(col_y) == 0:
                continue
            yt = y_lo + int(col_y[0])
            if yt >= 8 and float(np.mean(b_s[yt-8:yt-1, max(0, x-1):min(sw, x+2)] > 0)) >= 0.45:
                pts.append((x, yt))
        if len(pts) >= 8:
            arr = np.asarray(pts, dtype=np.float64)
            med_y = float(np.median(arr[:, 1]))
            inliers = arr[np.abs(arr[:, 1] - med_y) <= 22.0]
            if len(inliers) >= 8 and (inliers[:, 0].max() - inliers[:, 0].min()) >= sw * 0.18:
                slope = float(np.polyfit(inliers[:, 0], inliers[:, 1], 1)[0])
                if abs(slope) <= 0.45:
                    wall_slope = slope
    return bay_heading, wall_slope


def detect_black_line(hsv, yellow=None, blue=None):
    """Detect a transverse black tape stop-line across the gray road ahead.

    Supports both straight and curved-road diagonal lines (up to +/-35 deg)
    while rejecting printed "起点/终点" text, distant/adjacent lanes, blue mat,
    and broad shadows.

    Returns (seen, norm_y, norm_span) where norm_span is (x0, y0, x1, y1).
    """
    h0, w0 = hsv.shape[:2]
    tw, th = 320, 180
    if w0 > tw or h0 > th:
        hsv_s = cv2.resize(hsv, (tw, th), interpolation=cv2.INTER_AREA)
        y_s = (cv2.resize(yellow, (tw, th), interpolation=cv2.INTER_NEAREST)
               if yellow is not None else yellow_mask(hsv_s))
        b_s = (cv2.resize(blue, (tw, th), interpolation=cv2.INTER_NEAREST)
               if blue is not None else
               cv2.inRange(hsv_s, np.array([85, 115, 30], np.uint8),
                           np.array([135, 255, 255], np.uint8)))
    else:
        hsv_s = hsv
        y_s = yellow_mask(hsv_s) if yellow is None else yellow
        b_s = (cv2.inRange(hsv_s, np.array([85, 115, 30], np.uint8),
                           np.array([135, 255, 255], np.uint8))
               if blue is None else blue)
    h, w = hsv_s.shape[:2]
    v = hsv_s[:, :, 2].astype(np.int16)
    s = hsv_s[:, :, 1].astype(np.int16)
    blur_v = cv2.GaussianBlur(hsv_s[:, :, 2], (1, 31), 0).astype(np.int16)
    # Very dark black tape can exhibit noisy high S at low V; accept V<=68
    # (excluding blue/yellow) or V<=110 with low saturation S<=115 (handling
    # specular glare on matte black tape over mat creases), while requiring
    # clear vertical contrast against the surrounding gray road.
    dark = ((((v <= 68) | ((v <= 110) & (s <= 115))) &
             ((blur_v - v) >= 24) &
             (b_s == 0) & (y_s == 0))).astype(np.uint8)
    roi_y0, roi_y1 = int(h * 0.52), int(h * 0.82)
    mask = np.zeros_like(dark)
    mask[roi_y0:roi_y1, int(w * 0.04):int(w * 0.96)] = dark[
        roi_y0:roi_y1, int(w * 0.04):int(w * 0.96)]
    # Bridge slightly wider glare breaks along horizontal/gentle-diagonal tape
    # (e.g. specular highlight across a mat fold right after a 90-deg corner).
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 11), np.uint8))
    gray = ((v >= 92) & (s <= 98) & (b_s == 0) & (y_s == 0)).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 55:
            continue
        rect = cv2.minAreaRect(cnt)
        (cx, cy), (rw, rh), angle = rect
        if cy / float(h) > 0.81:
            continue
        length = max(rw, rh)
        thick = min(rw, rh)
        if thick < 1.2 or thick > 18.0 or length < 42.0:
            continue
        if length < 52.0 and thick >= 8.5:
            continue
        long_angle = angle + 90.0 if rw < rh else angle
        if long_angle > 90.0:
            long_angle -= 180.0
        if long_angle < -90.0:
            long_angle += 180.0
        if abs(long_angle) > 35.0:
            continue
        aspect = length / max(1.0, thick)
        if aspect < 3.8:
            continue
        # Long, slender black tape crossing a slightly creased mat can arch
        # slightly inside its rotated bounding box (solidity ~0.31-0.40);
        # allow 0.30 for clearly elongated tapes while keeping 0.42 for short pieces.
        min_solidity = 0.30 if (length >= 75.0 and aspect >= 8.0) else 0.42
        if area / max(1.0, rw * rh) < min_solidity:
            continue
        rad = np.deg2rad(long_angle)
        dx = 0.5 * length * np.cos(rad)
        dy = 0.5 * length * np.sin(rad)
        left_x = (cx - dx) / float(w)
        right_x = (cx + dx) / float(w)
        # Must lie across/near the forward ego-lane (reject adjacent lanes on far left/right).
        if not (0.20 <= cx / float(w) <= 0.80 and left_x <= 0.60 and right_x >= 0.40):
            continue
        # Sample gray/blue/dark along bands parallel to the (possibly diagonal)
        # line above and below it so sloped black tape in curves never self-hits.
        cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
        nx, ny = -sin_a, cos_a
        ts = np.linspace(-0.35 * length, 0.35 * length, 15)
        offs = np.arange(max(3.0, thick * 0.65 + 2.0), thick + 11.0, 2.0)
        offs_far = np.arange(thick + 11.0, thick + 24.0, 2.0)
        if len(offs) == 0:
            continue
        def _sample_band(sign, offsets, min_valid_ratio=0.60):
            xs = np.rint(cx + ts[:, None] * cos_a + sign * offsets[None, :] * nx).astype(np.int32)
            ys = np.rint(cy + ts[:, None] * sin_a + sign * offsets[None, :] * ny).astype(np.int32)
            valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            valid_ratio = float(np.mean(valid))
            if valid_ratio < min_valid_ratio or not np.any(valid):
                return valid_ratio, 0.0, 1.0, 1.0
            vx, vy = xs[valid], ys[valid]
            return (valid_ratio,
                    float(np.mean(gray[vy, vx])),
                    float(np.mean(b_s[vy, vx] > 0)),
                    float(np.mean(dark[vy, vx])))
        _, g_top, b_top, d_top = _sample_band(-1.0, offs, 0.60)
        _, g_bot, b_bot, d_bot = _sample_band(1.0, offs, 0.60)
        if g_top < 0.42 or g_bot < 0.42 or b_top > 0.28 or b_bot > 0.28:
            continue
        # Reject chunky printed text ("起点"/"终点") which has dark strokes above/below
        # (including strokes slightly further below a top horizontal bar).
        if d_top > 0.14 or d_bot > 0.14:
            continue
        if len(offs_far) > 0:
            vr_ft, _, _, df_top = _sample_band(-1.0, offs_far, 0.40)
            vr_fb, _, _, df_bot = _sample_band(1.0, offs_far, 0.40)
            if vr_fb < 0.35 and length < 95.0:
                continue
            if (vr_ft >= 0.40 and df_top > 0.14) or (vr_fb >= 0.40 and df_bot > 0.14):
                continue
        span = (
            max(0.0, min(1.0, left_x)),
            max(0.0, min(1.0, (cy - dy) / float(h))),
            max(0.0, min(1.0, right_x)),
            max(0.0, min(1.0, (cy + dy) / float(h))),
        )
        cand = (True, cy / float(h), span)
        if best is None or cand[1] > best[1]:
            best = cand
    if best is None:
        return False, None, None
    return best


def _has_blue_island(blue, y, x0, x1):
    """Return True if the interior between two stripes spans a blue island."""
    h, w = blue.shape
    x0, x1 = max(0, int(x0)), min(w, int(x1))
    min_run = max(14, int(w * .03))
    if x1 - x0 < min_run:
        return False
    strip = blue[max(0, y - 2):min(h, y + 3), x0:x1] != 0
    cols = np.mean(strip, axis=0) >= .5
    return bool(_segments(cols, min_run))


def junction_left_inner_tip(hsv, connected_road=None):
    """Return an observed left blue-island tip in normalized image coordinates.

    This is only a geometric observation, not a junction classification,
    distance to the robot, or permission to turn.  Missing observations must
    not be interpreted as having passed a corner.  When ``connected_road`` (a
    boolean mask of the ego-lane drivable region from ``analyze_road_topology``)
    is provided, reject tips belonging to disconnected adjacent lanes separated
    by an outer blue mat.
    """
    h, w = hsv.shape[:2]
    # Corner geometry is resolution independent; analyse a half-size view so
    # the distance transform stays cheap on 720p video.
    if w > 700:
        hsv = cv2.resize(hsv, (w//2, h//2), interpolation=cv2.INTER_AREA)
        h, w = hsv.shape[:2]
    yellow = yellow_mask(hsv)
    blue = cv2.inRange(hsv, np.array([85, 115, 30], np.uint8),
                       np.array([135, 255, 255], np.uint8))
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Color boundaries are separated by the thickness of the yellow tape.
    distance = cv2.distanceTransform(cv2.bitwise_not(yellow), cv2.DIST_L2, 3)
    tolerance = max(6., .028*w)
    candidates = []
    for contour in contours:
        if cv2.contourArea(contour) < h*w*.012:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, .014*perimeter, True).reshape(-1, 2)
        if len(polygon) < 3:
            continue
        raw_pts = contour.reshape(-1, 2).astype(float)
        n_raw = len(raw_pts)
        local_span = max(18., .065*w)
        for i, tip in enumerate(polygon):
            x, y = map(float, tip)
            if not (.06*w <= x <= .50*w and .38*h <= y <= .89*h):
                continue
            neighbors = (polygon[(i-1) % len(polygon)], polygon[(i+1) % len(polygon)])
            for upper, lower in (neighbors, neighbors[::-1]):
                ux, uy = map(float, upper)
                lx, ly = map(float, lower)
                if not (ux < x-.07*w and abs(uy-y) < .18*h and
                        lx <= x+.06*w and ly > y+.08*h):
                    continue
                v1 = np.array([ux-x, uy-y], dtype=float)
                v2 = np.array([lx-x, ly-y], dtype=float)
                denom = float(np.linalg.norm(v1)*np.linalg.norm(v2))
                if denom < 1e-6:
                    continue
                cos_angle = float(np.clip(np.dot(v1, v2)/denom, -1., 1.))
                angle_deg = float(np.degrees(np.arccos(cos_angle)))
                if not 18. <= angle_deg <= 135.:
                    continue
                # Verify sharpness directly on the raw contour near the tip so
                # smooth curved arcs approximated into polygons are rejected.
                if n_raw >= 6:
                    tip_vec = np.array([x, y], dtype=float)
                    idx = int(np.argmin(np.linalg.norm(raw_pts - tip_vec, axis=1)))
                    p_prev = p_next = None
                    for step in range(1, n_raw // 2):
                        cand = raw_pts[(idx - step) % n_raw]
                        if p_prev is None and float(np.linalg.norm(cand - tip_vec)) >= local_span:
                            p_prev = cand
                        cand2 = raw_pts[(idx + step) % n_raw]
                        if p_next is None and float(np.linalg.norm(cand2 - tip_vec)) >= local_span:
                            p_next = cand2
                        if p_prev is not None and p_next is not None:
                            break
                    if p_prev is not None and p_next is not None:
                        lv1 = p_prev - tip_vec
                        lv2 = p_next - tip_vec
                        ldenom = float(np.linalg.norm(lv1)*np.linalg.norm(lv2))
                        if ldenom > 1e-6:
                            lcos = float(np.clip(np.dot(lv1, lv2)/ldenom, -1., 1.))
                            if float(np.degrees(np.arccos(lcos))) > 118.:
                                continue
                supported = True
                for endpoint in (upper, lower):
                    samples = np.linspace(tip, endpoint, 12)[2:10]
                    samples[:, 0] = np.clip(samples[:, 0], 0, w-1)
                    samples[:, 1] = np.clip(samples[:, 1], 0, h-1)
                    points = np.rint(samples).astype(int)
                    if np.mean(distance[points[:, 1], points[:, 0]] <= tolerance) < .75:
                        supported = False
                if supported:
                    nx_tip, ny_tip = x / w, y / h
                    if connected_road is not None:
                        rh, rw = connected_road.shape[:2]
                        tx = int(round(nx_tip * rw))
                        ty = int(round(ny_tip * rh))
                        patch = connected_road[
                            max(0, ty - max(2, int(round(rh * .05)))):
                            min(rh, ty + max(4, int(round(rh * .16)))),
                            min(rw - 1, tx + max(2, int(round(rw * .02)))):
                            min(rw, tx + max(6, int(round(rw * .14)))),
                        ]
                        if patch.size == 0 or float(np.mean(patch)) < 0.20:
                            continue
                    candidates.append((nx_tip, ny_tip))
    # Multiple similar corners are ambiguous, not a reason to select a route.
    if len(candidates) != 1:
        return None
    return candidates[0]


def transverse_corner_search_hint(frame, hsv=None, yellow=None, blue=None):
    """Suggest a search side from an L-shaped yellow/blue boundary.

    The hint only directs a stationary camera sweep; it is not a path.
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    yellow = yellow_mask(hsv) if yellow is None else yellow
    blue = (cv2.inRange(hsv, np.array([85, 115, 30], np.uint8),
                        np.array([135, 255, 255], np.uint8))
            if blue is None else blue)
    votes = []
    for fraction in np.linspace(.55, .85, 13):
        y = int(h*fraction)
        for a, b in _segments(yellow[y], max(4, int(w*.006))):
            if b-a < w*.30 or not a < w*.55 or not b > w*.45:
                continue
            middle = (a+b)//2
            above = blue[max(0, y-int(h*.10)):max(0, y-int(h*.02)),
                         max(a, middle-int(w*.08)):min(b, middle+int(w*.08))]
            if above.size == 0 or np.mean(above != 0) < .20:
                continue
            reach = int(h*.16)
            leg_y = min(h-1, y+reach)
            if leg_y-y < h*.06:
                continue
            candidates = []
            for endpoint, side in ((a, 1), (b, -1)):
                if endpoint < w*.03 or endpoint > w*.97:
                    continue
                x0 = max(0, int(endpoint-w*.17))
                x1 = min(w, int(endpoint+w*.17))
                leg = yellow[y+int(h*.04):leg_y, x0:x1]
                if leg.size and np.mean(np.any(leg != 0, axis=1)) >= .60:
                    candidates.append(side)
            if len(candidates) == 1:
                votes.append(candidates[0])
    if len(votes) >= 2 and abs(sum(votes)) == len(votes):
        return votes[0]
    return 0


def single_boundary_search_hint(frame):
    """Suggest camera search direction from a single observed sloping edge.

    This does not confirm a drivable path or authorize chassis motion.
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = yellow_mask(hsv)
    blue = cv2.inRange(hsv, np.array([85, 115, 30], np.uint8),
                       np.array([135, 255, 255], np.uint8))
    observations = []
    for fraction in (.62, .68, .74, .80, .86):
        y = int(h*fraction)
        segments = _segments(np.max(yellow[max(0, y-2):min(h, y+3)], axis=0),
                             max(4, int(w*.006)))
        candidates = []
        margin = max(10, int(w*.04))
        for a, b in segments:
            if b-a > w*.18:
                continue
            left = _fraction(blue, y, a-margin, a)
            right = _fraction(blue, y, b+1, b+1+margin)
            if left is None or right is None:
                continue
            if left >= .30 and right <= .15:
                candidates.append(((a+b)/2, -1))
            elif right >= .30 and left <= .15:
                candidates.append(((a+b)/2, 1))
        if len(candidates) == 1:
            observations.append((fraction, *candidates[0]))
    if len(observations) < 3 or len({p[2] for p in observations}) != 1:
        return 0
    xs = [p[1] for p in observations]
    delta = xs[0]-xs[-1]
    steps = np.diff(xs)
    if abs(delta) < w*.07 or np.any(steps*np.sign(-delta) < -w*.025):
        return 0
    return -1 if delta < 0 else 1


def straight_boundary_evidence(frame, hsv=None):
    """Score a nearly straight, single yellow edge with blue/gray support.

    This is only a short-distance recovery cue. It does not estimate lane
    width or authorize motion by itself; the follower also requires a forward
    camera view, two fresh frames, and fresh odometry.
    """
    h, w = frame.shape[:2]
    if hsv is None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = yellow_mask(hsv)
    blue = cv2.inRange(hsv, np.array([85, 115, 30], np.uint8),
                       np.array([135, 255, 255], np.uint8))
    gray = cv2.inRange(hsv, np.array([0, 0, 35], np.uint8),
                       np.array([180, 110, 255], np.uint8))
    observations = []
    ambiguous_rows = 0
    margin = max(8, int(w*.045))
    for fraction in (.52, .58, .64, .70, .76, .82, .88):
        y = int(h*fraction)
        segments = _segments(np.max(yellow[max(0, y-2):min(h, y+3)], axis=0),
                             max(4, int(w*.006)))
        candidates = []
        for a, b in segments:
            if b-a > w*.15:
                continue
            blue_left = _fraction(blue, y, a-margin, a-2)
            blue_right = _fraction(blue, y, b+3, b+margin+1)
            gray_left = _fraction(gray, y, a-3-margin, a-3)
            gray_right = _fraction(gray, y, b+3, b+3+margin)
            if (blue_left is not None and blue_right is not None and
                    gray_left is not None and gray_right is not None and
                    blue_left >= .25 and blue_right <= .18 and
                    gray_right >= .30 and blue_right < .30):
                candidates.append(((a+b)/2., 1))
            if (blue_left is not None and blue_right is not None and
                    gray_left is not None and gray_right is not None and
                    blue_right >= .25 and blue_left <= .18 and
                    gray_left >= .30 and blue_left < .30):
                candidates.append(((a+b)/2., -1))
        if len(candidates) == 1:
            observations.append((y/float(h), candidates[0][0]/float(w),
                                 candidates[0][1]))
        elif len(candidates) > 1:
            ambiguous_rows += 1
    if (len(observations) < 4 or ambiguous_rows > 1 or
            observations[-1][0]-observations[0][0] < .24 or
            len({item[2] for item in observations}) != 1):
        return 0., 0
    ys = np.asarray([item[0] for item in observations], dtype=np.float64)
    xs = np.asarray([item[1] for item in observations], dtype=np.float64)
    fit = np.polyfit(ys, xs, 1)
    residual = np.abs(np.polyval(fit, ys)-xs)
    if float(np.sqrt(np.mean(residual**2))) > .020 or float(np.max(residual)) > .045:
        return 0., 0
    confidence = min(.94, .76+.035*(len(observations)-4))
    return confidence, observations[0][2]


def _fit_bezier_path(points, width, height, lookahead_fraction=.76):
    """Fit a bounded Bezier curve through lane-center observations.

    The vertical coordinate is parameterized linearly by image row. Cubic
    fitting is used with four or more points, quadratic with three, and a
    straight Bezier segment with two. Returns lookahead x and sampled pixels.
    """
    ordered = sorted(((float(x), float(y)) for x, y in points), key=lambda p: p[1])
    if len(ordered) < 2:
        return None, None
    xs = np.asarray([point[0] for point in ordered], dtype=np.float64)
    ys = np.asarray([point[1] for point in ordered], dtype=np.float64)
    y0, y1 = ys[0], ys[-1]
    if y1 - y0 < 1:
        return None, None

    degree = min(3, len(ordered) - 1)
    coeffs = {1: (1, 1), 2: (1, 2, 1), 3: (1, 3, 3, 1)}[degree]

    def basis_for(t_values):
        t_values = np.asarray(t_values, dtype=np.float64)
        return np.stack([
            coeffs[j] * (1.0 - t_values) ** (degree - j) * t_values ** j
            for j in range(degree + 1)
        ], axis=1)

    t = (ys - y0) / (y1 - y0)
    basis = basis_for(t)
    control_x = np.empty(degree + 1, dtype=np.float64)
    control_x[0], control_x[-1] = xs[0], xs[-1]
    if degree > 1:
        residual = xs - basis[:, 0] * control_x[0] - basis[:, -1] * control_x[-1]
        interior = np.linalg.lstsq(basis[:, 1:-1], residual, rcond=None)[0]
        control_x[1:-1] = np.clip(interior, 0, width - 1)
    control_y = np.linspace(y0, y1, degree + 1)

    lookahead_y = float(height) * lookahead_fraction
    lookahead_t = float(np.clip((lookahead_y - y0) / (y1 - y0), 0.0, 1.0))
    lookahead_basis = basis_for([lookahead_t])[0]
    lookahead_x = float(lookahead_basis @ control_x)

    samples = basis_for(np.linspace(0.0, 1.0, 32))
    curve = np.column_stack((samples @ control_x, samples @ control_y))
    return lookahead_x, np.rint(curve).astype(np.int32)


def crossing_candidates(yellow, blue):
    """Identify possible outer edges enclosing extra yellow lines, for display only.

    Intersecting paint is not necessarily a lane boundary. This intentionally
    does not determine route direction, vehicle heading, or driving permission.
    """
    h, w = yellow.shape
    rows = (.66, .69, .72, .75, .78, .81)
    output = []
    for frac in rows:
        y = int(h * frac)
        segs = _segments(np.max(yellow[max(0, y-2):min(h, y+3)], axis=0),
                         max(4, int(w*.006)))
        for i, (a, b) in enumerate(segs):
            for j in range(i+2, len(segs)):
                c, d = segs[j]
                gap = (c+d-a-b)/2
                if not w*.16 <= gap <= w*.9:
                    continue
                side = max(12, min(int(w*.063), int(gap*.12)))
                lb = _fraction(blue, y, a-side, a)
                rb = _fraction(blue, y, d+1, d+1+side)
                inside = _fraction(blue, y, b+3, c-3)
                if (lb is not None and rb is not None and inside is not None
                        and lb >= .35 and rb >= .35 and inside <= .18):
                    output.append((y, (a+b)//2, (c+d)//2))
    return output


def select_crossing_for_preview(candidates, width, route):
    """Try selecting a left/right candidate track for offline inspection only.

    Requires two spatially separated alternatives, each supported on three
    distinct image rows. It does not verify vehicle heading or clear space.
    """
    if route not in ('left', 'right') or width <= 0:
        raise ValueError('route must be left or right and width positive')
    groups = []
    for y, left, right in sorted(candidates):
        center = (left + right) / 2
        matches = [g for g in groups if y not in g['rows'] and
                   abs(center - g['mean']) <= width * .10]
        if matches:
            group = min(matches, key=lambda g: abs(center-g['mean']))
        else:
            group = {'items': [], 'rows': set(), 'mean': center}
            groups.append(group)
        group['items'].append((y, left, right))
        group['rows'].add(y)
        group['mean'] = sum((x[1]+x[2])/2 for x in group['items']) / len(group['items'])
    groups = [g for g in groups if len(g['rows']) >= 3]
    groups.sort(key=lambda g: g['mean'])
    if len(groups) < 2 or groups[-1]['mean'] - groups[0]['mean'] < width * .15:
        return None
    return groups[-1 if route == 'right' else 0]['items']


class LaneDetector:
    """Find gray track between yellow borders and blue exterior.

    The camera is assumed to be calibrated, fixed facing the chassis, and the
    target lane is the track under it. This class cannot verify those assumptions.
    """
    # Narrower spacing keeps the three samples in the same local track view.
    ROWS = CONTROL_ROWS
    # Bridge brief turn/occlusion losses with the last confirmed normal curve.
    # The drive controller separately caps this fallback to crawl speed.
    MAX_TRAJECTORY_MEMORY_FRAMES = 18
    MAX_TRAJECTORY_MEMORY_SECONDS = 1.5
    MAX_LANE_WIDTH_AGE_FRAMES = 600
    MAX_SINGLE_BOUNDARY_FRAMES = 600
    MAX_SINGLE_BOUNDARY_SECONDS = 10.0

    def __init__(self, stable_frames=3):
        if stable_frames < 1:
            raise ValueError('stable_frames must be >= 1')
        self.stable_frames = stable_frames
        self._last_error = None
        self._last_route = None
        self._stable = 0
        self._trajectory_centers = None
        self._trajectory_delta = None
        self._trajectory_route = None
        self._trajectory_age = 0
        self._trajectory_time = None
        self._lane_widths = None
        self._lane_width_age = 0
        self._single_boundary_frames = 0
        self._single_boundary_started = None
        self._view_reference = None

    def set_view(self, pose, yaw_tolerance=1.5, pitch_tolerance=.8):
        """Discard pixel history if the camera view changes or feedback expires."""
        if pose is None:
            self.reset()
            self._view_reference = None
            return
        current = tuple(pose[:2])
        previous = self._view_reference
        pitch_delta = None if previous is None else abs(current[0]-previous[0])
        pitch_changed = previous is None or pitch_delta > pitch_tolerance
        large_pitch_changed = previous is not None and pitch_delta > 4.0
        yaw_changed = (previous is None or
                       abs((current[1]-previous[1]+180) % 360-180) > yaw_tolerance)
        if pitch_changed or yaw_changed:
            # Horizontal yaw sweeps and small cruise pitch jitter (<=4 deg)
            # keep nearly identical perspective lane widths; only a genuine
            # large pitch change invalidates the learned width profile.
            self.reset(preserve_lane_widths=not large_pitch_changed)
            self._view_reference = current

    def reset(self, preserve_lane_widths=False):
        self._last_error = None
        self._last_route = None
        self._stable = 0
        self._clear_trajectory_memory()
        if not preserve_lane_widths:
            self._lane_widths = None
            self._lane_width_age = 0
            self._single_boundary_frames = 0
            self._single_boundary_started = None

    def begin_single_boundary_trial(self):
        """Allow a fresh bounded inference attempt after a confirmed stop."""
        self._single_boundary_frames = 0
        self._single_boundary_started = None

    def _clear_trajectory_memory(self):
        self._trajectory_centers = None
        self._trajectory_delta = None
        self._trajectory_route = None
        self._trajectory_age = 0
        self._trajectory_time = None

    def _remember_trajectory(self, points, width, route):
        """Keep a normalized three-row center curve from a stable full view."""
        centers = tuple(float(point[4]) / width for point in sorted(points))
        if (self._trajectory_centers is not None and
                self._trajectory_route == route and
                len(self._trajectory_centers) == len(centers)):
            raw_delta = tuple(new - old for new, old in
                              zip(centers, self._trajectory_centers))
            if max(abs(value) for value in raw_delta) <= .08:
                self._trajectory_delta = tuple(
                    max(-.02, min(.02, value)) for value in raw_delta)
            else:
                # A sudden curve change is not safe to extrapolate.
                self._trajectory_delta = tuple(0.0 for _ in centers)
        else:
            self._trajectory_delta = tuple(0.0 for _ in centers)
        self._trajectory_centers = centers
        self._trajectory_route = route
        self._trajectory_age = 0
        self._trajectory_time = time.monotonic()

    def _continue_recent_trajectory(self, out, width, height, route, reason):
        """Return a short-horizon continuation, or None when memory is unsafe."""
        if (self._trajectory_centers is None or self._trajectory_route != route or
                route != 'normal' or
                self._trajectory_age >= self.MAX_TRAJECTORY_MEMORY_FRAMES or
                self._trajectory_time is None or
                time.monotonic() - self._trajectory_time >
                self.MAX_TRAJECTORY_MEMORY_SECONDS):
            return None
        self._trajectory_age += 1
        steps = min(self._trajectory_age, 3)
        delta = self._trajectory_delta or tuple(0.0 for _ in self.ROWS)
        centers = [max(.05, min(.95, center + change * steps))
                   for center, change in zip(self._trajectory_centers, delta)]
        control_points = [(center * width, fraction * height)
                          for center, fraction in zip(centers, self.ROWS)]
        lookahead_x, curve = _fit_bezier_path(control_points, width, height)
        if curve is None:
            self._clear_trajectory_memory()
            return None
        cv2.polylines(out, [curve], False, (255, 180, 0), 2)
        error = max(-1.0, min(1.0, (lookahead_x - width / 2) / (width / 2)))
        cv2.circle(out, (int(round(lookahead_x)), int(height * .76)),
                   6, (0, 190, 255), -1)
        cv2.rectangle(out, (0, 0), (width, 32), (0, 0, 0), -1)
        cv2.putText(out, 'MEMORY PATH {}/{}: CRAWL'.format(
                        self._trajectory_age, self.MAX_TRAJECTORY_MEMORY_FRAMES),
                    (6, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 190, 255), 2)
        return LaneResult(False, error, False, .62,
                          'trajectory memory: {}; crawl only'.format(reason),
                          out, route, False, tuple(centers),
                          2*(centers[0]-centers[-1]),
                          2*(centers[0]-2*centers[1]+centers[2]))

    def _continue_partial_trajectory(self, out, width, height, route, points):
        """Use two measured row centers to update one briefly missing center."""
        if (len(points) != 2 or route != 'normal' or self._trajectory_route != route or
                self._trajectory_centers is None or self._trajectory_time is None or
                time.monotonic()-self._trajectory_time > .75 or self._trajectory_age >= 18):
            return None
        shifts = [point[4]/width-self._trajectory_centers[point[0]] for point in points]
        if max(abs(value) for value in shifts) > .10 or abs(shifts[0]-shifts[1]) > .06:
            return None
        centers = [center+sum(shifts)/2 for center in self._trajectory_centers]
        for point in points:
            centers[point[0]] = point[4]/width
        if not all(.03 <= center <= .97 for center in centers):
            return None
        lookahead, curve = _fit_bezier_path(
            [(x*width, y*height) for x, y in zip(centers, self.ROWS)], width, height)
        if curve is None:
            return None
        self._trajectory_age += 1
        cv2.polylines(out, [curve], False, (255, 180, 0), 2)
        # Visualize a short tangent extension beyond the farthest measured row.
        # It is an estimate for inspection, not a newly observed boundary.
        far, middle = centers[0], centers[1]
        slope = (middle-far)/(self.ROWS[1]-self.ROWS[0])
        end_y = max(.50, self.ROWS[0]-.08)
        end_x = max(.03, min(.97, far+slope*(end_y-self.ROWS[0])))
        start_pixel = (int(far*width), int(self.ROWS[0]*height))
        end_pixel = (int(end_x*width), int(end_y*height))
        cv2.line(out, start_pixel, end_pixel, (255, 0, 255), 2)
        cv2.putText(out, 'TWO ROWS + RECENT CENTER: CRAWL', (6, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 190, 255), 1)
        return LaneResult(False, max(-1., min(1., (lookahead-width/2)/(width/2))),
                          False, .65, 'two-row continuation: one inferred center', out,
                          route, False, tuple(centers),
                          2*(centers[0]-centers[-1]),
                          2*(centers[0]-2*centers[1]+centers[2]),
                          tuple(point[0] for point in points))

    def analyze_right_entry_legacy(self, frame):
        """Retain the earlier right-entry estimator for old offline notebooks.

        The live driver uses :meth:`analyze_route` and its start-left, ordinary,
        or finish-right policy instead.
        """
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError('expected uint8 BGR frame')
        h, w = frame.shape[:2]
        if h < 100 or w < 160:
            raise ValueError('frame is too small')
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        yellow = yellow_mask(hsv)
        blue = cv2.inRange(hsv, np.array([85, 115, 30], np.uint8),
                           np.array([135, 255, 255], np.uint8))
        out = frame.copy()
        points = []
        provisional = []
        fractions = (.67, .73, .79, .85)
        for index, frac in enumerate(fractions):
            y = int(h * frac)
            segs = _segments(np.max(yellow[max(0, y-2):min(h, y+3)], axis=0),
                             max(4, int(w*.006)))
            # Ignore clipped fragments at the image borders, which belong to
            # unrelated paint entering from outside the camera view.
            segs = [(a, b) for a, b in segs if a >= int(w*.035) and b <= int(w*.965)]
            cv2.line(out, (0, y), (w-1, y), (100, 100, 100), 1)
            for a, b in segs:
                cv2.line(out, (a, y), (b, y), (0, 165, 255), 3)
            if len(segs) < 2:
                continue
            a, b = segs[0]
            c, d = segs[-1]
            left, right = (a+b)/2, (c+d)/2
            gap = right-left
            if not w*.18 <= gap <= w*.72 or c-b < 6:
                continue
            provisional.append((y, (left+right)/2))
            inner_blue = _fraction(blue, y, b+3, c-3)
            if inner_blue is None or inner_blue > .35:
                continue
            points.append((index, y, left, right, (left+right)/2, gap))

        widths = [p[5] for p in points]
        centers = [p[4] for p in points]
        indices = {p[0] for p in points}
        # Perspective should make the lane wider in lower image rows. Allow
        # glare and curvature, but reject abrupt jumps and competing tracks.
        smooth_width = len(widths) >= 2 and all(
            widths[i+1] >= widths[i]*.50 and widths[i+1] <= widths[i]*1.80
            for i in range(len(widths)-1))
        smooth_center = bool(centers) and max(centers)-min(centers) <= w*.20
        enough = len(points) >= 2 and len(indices & {2, 3}) >= 1
        valid_shape = enough and smooth_width and smooth_center
        lookahead_x, center_curve = (None, None)
        if valid_shape:
            lookahead_x, center_curve = _fit_bezier_path(
                [(p[4], p[1]) for p in points], w, h)
            valid_shape = center_curve is not None
        if valid_shape:
            cv2.polylines(out, [center_curve], False, (0, 255, 0), 2)
            cv2.circle(out, (int(round(lookahead_x)), int(h*.76)), 6, (0, 255, 255), -1)
            for _, y, left, right, center, _ in points:
                cv2.circle(out, (int(left), y), 5, (255, 255, 0), -1)
                cv2.circle(out, (int(right), y), 5, (255, 255, 0), -1)
                cv2.circle(out, (int(center), y), 5, (0, 255, 0), -1)
            error = max(-1.0, min(1.0, (lookahead_x-w/2)/(w/2)))
            if self._last_error is None or abs(error-self._last_error) <= .12:
                self._stable += 1
            else:
                self._stable = 1
            self._last_error = error
            valid = self._stable >= self.stable_frames
            reason = 'right-entry candidate only' if valid else 'waiting for stable entry view'
            confidence = len(points)/len(fractions)
        else:
            self.reset()
            error = None
            valid = False
            reason = 'entry boundaries ambiguous'
            confidence = 0.0
            # Keep a visible provisional center while stopped so the operator
            # can see what the route estimator is evaluating.
            provisional_x, provisional_curve = _fit_bezier_path(
                [(center, y) for y, center in provisional], w, h)
            if provisional_curve is not None:
                cv2.polylines(out, [provisional_curve], False, (255, 0, 255), 2)
                cv2.drawMarker(out, (int(round(provisional_x)), int(h*.76)),
                               (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
            for y, center in provisional:
                cv2.drawMarker(out, (int(center), y), (255, 0, 255),
                               cv2.MARKER_CROSS, 12, 2)
        cv2.rectangle(out, (0, 0), (w, 32), (0, 0, 0), -1)
        label = ('ENTRY RIGHT CANDIDATE' if valid else 'UNCERTAIN / STOP') + ' (UNVERIFIED)'
        cv2.putText(out, label, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    (0, 220, 255) if valid else (0, 0, 255), 2)
        return LaneResult(valid, error if valid else None, False,
                          confidence, reason, out)

    def _large_bend_fallback(self, frame, yellow, blue, route, route_policy,
                             allow_junction=False):
        """Fit a dense center path from paired borders or one validated border.

        Paired yellow borders need no previous width model: the gray lane
        interior and blue/gray exterior contrast validate each row. If only one
        border is visible, the learned perspective width proposes the missing
        edge. A near-to-far beam search links rows without crossing branches.
        """
        h, w = yellow.shape
        now = time.monotonic()
        use_width_model = (self._lane_widths is not None and
                           self._lane_width_age <= self.MAX_LANE_WIDTH_AGE_FRAMES)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.inRange(hsv, np.array([0, 0, 35], np.uint8),
                           np.array([180, 110, 255], np.uint8))
        profile_rows = np.asarray(self.ROWS, dtype=float)
        profile_widths = (None if not use_width_model else
                          np.asarray(self._lane_widths, dtype=float))
        if (profile_widths is not None and
                (profile_widths.size != len(profile_rows) or
                 not np.isfinite(profile_widths).all())):
            return None

        def expected_width(fraction):
            if profile_widths is None:
                # Perspective width prior measured at nominal -16 deg pitch
                # (0.50 / 0.61 / 0.72 of frame width at CONTROL_ROWS 0.63/0.73/0.83)
                # so single-boundary bends never collapse to a narrow constant width.
                return float(np.clip(w*(.50+1.10*(fraction-.63)), w*.28, w*.85))
            if fraction < profile_rows[0]:
                slope = ((profile_widths[1]-profile_widths[0]) /
                         (profile_rows[1]-profile_rows[0]))
                value = profile_widths[0]+slope*(fraction-profile_rows[0])
                value = max(profile_widths[0]*.55, value)
            elif fraction > profile_rows[-1]:
                slope = ((profile_widths[-1]-profile_widths[-2]) /
                         (profile_rows[-1]-profile_rows[-2]))
                value = profile_widths[-1]+slope*(fraction-profile_rows[-1])
                value = min(profile_widths[-1]*1.45, value)
            else:
                value = float(np.interp(fraction, profile_rows, profile_widths))
            return float(np.clip(value, w*.16, w*.90))

        reference_centers = None
        if (self._trajectory_centers is not None and
                (self._trajectory_route == route or
                 allow_junction and self._trajectory_route == 'normal') and
                self._trajectory_time is not None and
                time.monotonic()-self._trajectory_time <= .9 and
                self._trajectory_age <= 12):
            reference_centers = self._trajectory_centers

        def reference_x(fraction):
            if reference_centers is None:
                return None
            return float(np.interp(fraction, profile_rows,
                                   np.asarray(reference_centers)*w))

        _, component_map = cv2.connectedComponents(yellow, connectivity=8)

        def components_for(a, b, y):
            strip = component_map[max(0, y-2):min(h, y+3),
                                  max(0, a):min(w, b+1)]
            return tuple(int(value) for value in np.unique(strip) if value > 0)

        fractions = (.48, .51, .54, .57, .60, .63, .66, .69,
                     .72, .75, .78, .82, .86)
        rows = []
        for fraction in fractions:
            y = int(h*fraction)
            expected = expected_width(fraction)
            segments = _segments(np.max(yellow[max(0, y-2):min(h, y+3)], axis=0),
                                 max(4, int(w*.006)))
            segments = [(a, b) for a, b in segments
                        if b-a <= w*.35 and a >= w*.015 and b <= w*.985]
            segment_components = [components_for(a, b, y) for a, b in segments]
            options = []

            def add(center, lane_width, side, score, observed_pair=False,
                    component_ids=()):
                if not w*.04 <= center <= w*.96:
                    return
                if any(abs(center-item[0]) < w*.018 for item in options):
                    return
                options.append((center, lane_width, y, side, score, observed_pair,
                                tuple(sorted(set(component_ids)))))

            # A fully visible pair can anchor the curve while only one side is
            # visible on neighboring rows.
            for index, (a, b) in enumerate(segments):
                for other_index in range(index+1, len(segments)):
                    c, d = segments[other_index]
                    left, right = (a+b)/2., (c+d)/2.
                    lane_width = right-left
                    if (not w*.16 <= lane_width <= w*.90 or
                            profile_widths is not None and
                            not .55*expected <= lane_width <= 1.70*expected):
                        continue
                    margin = max(6, int(lane_width*.07))
                    outside_left = _fraction(blue, y, left-margin, left-2)
                    outside_right = _fraction(blue, y, right+2, right+margin)
                    outside_left_gray = _fraction(gray, y, left-margin, left-2)
                    outside_right_gray = _fraction(gray, y, right+2, right+margin)
                    inside_blue = _fraction(blue, y, left+margin, right-margin)
                    inside_gray = _fraction(gray, y, left+margin, right-margin)
                    if (inside_blue is None or inside_gray is None or
                            inside_blue > .24 or inside_gray < .24 or
                            _has_blue_island(blue, y, left+margin, right-margin)):
                        continue
                    left_outside_supported = (
                        outside_left is not None and outside_left >= .12 or
                        outside_left_gray is not None and
                        inside_gray-outside_left_gray >= .18)
                    right_outside_supported = (
                        outside_right is not None and outside_right >= .12 or
                        outside_right_gray is not None and
                        inside_gray-outside_right_gray >= .18)
                    if not left_outside_supported or not right_outside_supported:
                        continue
                    add((left+right)/2., lane_width, 0, .0, True,
                        segment_components[index]+segment_components[other_index])

            # One visible stripe yields two side hypotheses. Keep only the
            # side with blue exterior and gray road surface inside the learned
            # width; continuity resolves the rare case where both look valid.
            for segment_index, (a, b) in enumerate(segments):
                edge = (a+b)/2.
                stripe_half = max(2, (b-a)/2.)
                outside_span = max(8, int(expected*.16))
                inside_span = max(10, int(expected*.28))
                center_span = max(10, int(expected*.12))
                for side in (-1, 1):
                    center = edge + side*expected*.5
                    if not w*.04 <= center <= w*.96:
                        continue
                    if side < 0:
                        outer = _fraction(blue, y,
                                          edge+stripe_half+3,
                                          edge+stripe_half+3+outside_span)
                        inner = _fraction(blue, y,
                                          edge-stripe_half-3-inside_span,
                                          edge-stripe_half-3)
                    else:
                        outer = _fraction(blue, y,
                                          edge-stripe_half-3-outside_span,
                                          edge-stripe_half-3)
                        inner = _fraction(blue, y,
                                          edge+stripe_half+3,
                                          edge+stripe_half+3+inside_span)
                    center_blue = _fraction(blue, y,
                                            center-center_span/2,
                                            center+center_span/2)
                    center_gray = _fraction(gray, y,
                                            center-center_span/2,
                                            center+center_span/2)
                    if (outer is None or inner is None or center_blue is None or
                            center_gray is None or outer < .18 or inner > .42 or
                            center_blue > .20 or center_gray < .22):
                        continue
                    score = (max(0., .34-outer) +
                             max(0., inner-.12)*.6 +
                             max(0., .40-center_gray)*.5)
                    add(center, expected, side, score,
                        component_ids=segment_components[segment_index])
            options.sort(key=lambda item: item[0])
            rows.append((y, options))

        # State is (cost, selected candidates). Walk from the near row to the
        # far rows and retain competing paths until the whole curve is scored.
        beam = [(0., ())]
        for y, options in reversed(rows):
            if not options:
                beam = [(cost+.06, path) for cost, path in beam]
                continue
            expanded = []
            for cost, path in beam:
                expanded.append((cost+.08, path))  # permit a short paint gap
                if path:
                    last = path[-1]
                    if len(path) >= 2:
                        before = path[-2]
                        dy = last[2]-before[2]
                        slope = ((last[0]-before[0])/dy if abs(dy) > 1 else 0.)
                        predicted = last[0]+slope*(y-last[2])
                    else:
                        predicted = last[0]
                else:
                    prior = reference_x(y/float(h))
                    predicted = prior if prior is not None else w/2.
                for candidate in options:
                    center, lane_width, candidate_y, side, score, is_pair, component_ids = candidate
                    local = cost+score
                    if path:
                        last = path[-1]
                        displacement = abs(center-predicted)/w
                        row_gap = abs(candidate_y-last[2])/h
                        same_paint_component = bool(
                            set(last[6]).intersection(component_ids))
                        jump_limit = (.45 if same_paint_component else
                                      min(.36, .10+.20*row_gap/.04))
                        if displacement > jump_limit:
                            continue
                        local += 2.2*displacement
                        local += .12*abs(lane_width-last[1])/w
                        if component_ids and last[6] and not same_paint_component:
                            local += .12
                        if side and last[3] and side != last[3]:
                            local += .12
                    else:
                        local += .35*abs(center-predicted)/w
                    prior = reference_x(candidate_y/float(h))
                    if prior is not None:
                        local += .22*abs(center-prior)/w
                    if len(options) > 1 and candidate_y < h*.75:
                        if route_policy == 'start_left':
                            branch_bias = 1.2 if allow_junction else .55
                            local += branch_bias*max(0., (center-predicted)/w-.02)
                        elif route_policy == 'straight_left' and allow_junction:
                            local += .90*max(0., (center-predicted)/w-.06)
                        elif route_policy == 'finish_right':
                            branch_bias = .55 if allow_junction else .25
                            local += branch_bias*max(0., (predicted-center)/w-.02)
                    expanded.append((local-.018, path+(candidate,)))
            expanded.sort(key=lambda item: item[0]+.025*(len(fractions)-len(item[1])))
            beam = expanded[:48]

        usable = []
        for cost, path in beam:
            if (len(path) < 6 or max(item[2] for item in path) < h*.82 or
                    min(item[2] for item in path) > h*.64):
                continue
            sides = [item[3] for item in path if item[3]]
            if sides and max(sides.count(-1), sides.count(1)) < max(
                    3, int(np.ceil(len(sides)*.65))):
                continue
            usable.append((cost+.025*(len(fractions)-len(path)), path))
        if not usable:
            return None
        usable.sort(key=lambda item: item[0])
        _, chosen = usable[0]
        chosen = sorted(chosen, key=lambda item: item[2])
        pair_rows = sum(bool(item[5]) for item in chosen)
        dense_bilateral = pair_rows >= max(4, int(np.ceil(len(chosen)*.55)))
        sample_y = [item[2] for item in chosen]
        sample_x = np.asarray([item[0] for item in chosen], dtype=float)
        if len(sample_x) < 6:
            return None

        # Smooth scanline jitter on a continuous arc, but keep an abrupt
        # corner vertex intact so the fitted path does not cut a right angle.
        smoothed_x = sample_x.copy()
        for index in range(1, len(sample_x)-1):
            dy_before = sample_y[index]-sample_y[index-1]
            dy_after = sample_y[index+1]-sample_y[index]
            if dy_before <= 0 or dy_after <= 0:
                continue
            slope_before = (sample_x[index]-sample_x[index-1])/dy_before
            slope_after = (sample_x[index+1]-sample_x[index])/dy_after
            angle_change = abs(np.arctan(slope_after)-np.arctan(slope_before))
            if slope_before*slope_after >= 0 and angle_change < np.deg2rad(18):
                smoothed_x[index] = (.25*sample_x[index-1] +
                                     .50*sample_x[index] +
                                     .25*sample_x[index+1])

        control_x = np.interp(np.asarray(self.ROWS)*h, sample_y, smoothed_x)
        points = list(zip(smoothed_x, sample_y))
        lookahead_x, curve = _fit_bezier_path(points, w, h)
        if curve is None:
            return None
        error = max(-1., min(1., (lookahead_x-w/2)/(w/2)))
        centers = tuple(float(x/w) for x in control_x)
        dense_path = tuple((float(x/w), float(y/h))
                           for x, y in zip(smoothed_x, sample_y))
        heading = 2*(control_x[0]-control_x[-1])/w
        curvature = 2*(control_x[0]-2*control_x[1]+control_x[2])/w
        bend_direction, bend_strength = 0, 0.
        tangent_window = max(3, int(np.ceil(len(points)/3.)))
        far_points, near_points = points[:tangent_window], points[-tangent_window:]
        if (len(far_points) >= 3 and len(near_points) >= 3 and
                abs(control_x[0]-control_x[-1]) >= w*.08):
            far_slope = np.polyfit([point[1] for point in far_points],
                                   [point[0] for point in far_points], 1)[0]
            near_slope = np.polyfit([point[1] for point in near_points],
                                    [point[0] for point in near_points], 1)[0]
            tangent_change = abs(np.arctan(near_slope)-np.arctan(far_slope))
            if tangent_change >= np.deg2rad(25):
                bend_direction = 1 if control_x[0] > control_x[-1] else -1
                bend_strength = min(1., float(tangent_change/np.deg2rad(45)))
        if dense_bilateral:
            self._single_boundary_started = None
            self._single_boundary_frames = 0
        else:
            if self._single_boundary_started is None:
                self._single_boundary_started = now
            self._single_boundary_frames += 1
        self._trajectory_age += 1
        confidence = min(.94, .62+.02*len(chosen)+.015*pair_rows)
        out = frame.copy()
        # Preserve the familiar localization guides and observed yellow marks
        # in the preview; estimated centers remain a separate magenta layer.
        for fraction in fractions:
            y = int(h*fraction)
            cv2.line(out, (0, y), (w-1, y), (100, 100, 100), 1)
            segments = _segments(
                np.max(yellow[max(0, y-2):min(h, y+3)], axis=0),
                max(4, int(w*.006)))
            for a, b in segments:
                cv2.line(out, (a, y), (b, y), (0, 165, 255), 2)
        left_boundary, right_boundary = [], []
        for center, lane_width, y, side, _, _, _ in chosen:
            left_edge = (center-lane_width/2., y)
            right_edge = (center+lane_width/2., y)
            left_boundary.append((int(round(left_edge[0])), int(y)))
            right_boundary.append((int(round(right_edge[0])), int(y)))
            if side == 0:
                observed_edges = (center-lane_width/2., center+lane_width/2.)
            else:
                observed_edges = (center-side*lane_width/2.,)
            for edge_x in observed_edges:
                cv2.circle(out, (int(round(edge_x)), y), 4, (0, 165, 255), -1)
            cv2.drawMarker(out, (int(round(center)), y), (255, 0, 255),
                           cv2.MARKER_CROSS, 12, 2)
        if len(left_boundary) >= 2:
            cv2.polylines(out, [np.asarray(left_boundary, dtype=np.int32)],
                          False, (255, 255, 0), 2)
            cv2.polylines(out, [np.asarray(right_boundary, dtype=np.int32)],
                          False, (0, 255, 255), 2)
        cv2.polylines(out, [curve], False, (0, 255, 0), 2)
        cv2.circle(out, (int(round(lookahead_x)), int(h*.76)), 6,
                   (0, 255, 255), -1)
        cv2.line(out, (w//2, int(h*.55)), (w//2, h-1), (255, 0, 0), 1)
        label = ('DENSE TWO-EDGE PATH' if dense_bilateral else
                 'SINGLE BOUNDARY + WIDTH ESTIMATE')
        cv2.putText(out, label, (6, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1)
        reason_prefix = ('dense-boundary curve:' if dense_bilateral else
                         'single-boundary curve:')
        return LaneResult(False, error, bend_strength >= .55, confidence,
                          '{} {}/{} rows; crawl only'.format(reason_prefix,
                              len(chosen), len(fractions)),
                          out, route, allow_junction, centers, heading, curvature,
                          boundary_bend=bend_direction,
                          boundary_bend_strength=bend_strength,
                          path_points=dense_path)

    def analyze_route(self, frame, route_policy='straight_left',
                      _repaired_mask=None, _observed_mask=None, _hsv=None):
        """Select a supported corridor using the configured route priority.

        Policies: ``start_left`` favors the left branch at the initial fork;
        ``straight_left`` follows the smoothest forward continuation and breaks
        a left/right tie to the left; ``finish_right`` favors the right branch.
        This remains a visual candidate and needs supervised track validation.
        """
        if route_policy not in ('start_left', 'straight_left', 'finish_right'):
            raise ValueError('unknown route policy')
        previous_state = (self._last_error, self._last_route, self._stable,
                          self._trajectory_centers, self._trajectory_delta,
                          self._trajectory_route, self._trajectory_age,
                          self._trajectory_time,
                          self._lane_widths, self._lane_width_age,
                          self._single_boundary_frames,
                          self._single_boundary_started)
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError('expected uint8 BGR frame')
        h, w = frame.shape[:2]
        if h < 100 or w < 160:
            raise ValueError('frame is too small')
        if self._lane_widths is not None and _repaired_mask is None:
            self._lane_width_age += 1
        hsv = _hsv if _hsv is not None else cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        yellow = yellow_mask(hsv) if _repaired_mask is None else _repaired_mask
        blue = cv2.inRange(hsv, np.array([85, 115, 30], np.uint8),
                           np.array([135, 255, 255], np.uint8))
        out = frame.copy()
        row_options = []
        raw_segments = []
        multi_spreads = []
        candidate_counts = []
        for index, frac in enumerate(self.ROWS):
            y = int(h * frac)
            strip = yellow[max(0, y-2):min(h, y+3)]
            segs = _segments(np.max(strip, axis=0), max(4, int(w*.006)))
            raw_segments.append(segs)
            cv2.line(out, (0, y), (w-1, y), (100, 100, 100), 1)
            for a, b in segs:
                cv2.line(out, (a, y), (b, y), (0, 165, 255), 2)
            candidates = []
            for i, (a, b) in enumerate(segs):
                for offset, (c, d) in enumerate(segs[i+1:], start=1):
                    # At the painted start exit (3-4 yellow stripes on a shared
                    # gray apron), never pair across an interior divider stripe
                    # to join the outer left and outer right borders.
                    if route_policy == 'start_left' and len(segs) >= 3 and offset > 1:
                        continue
                    left, right = (a+b)/2, (c+d)/2
                    gap = right-left
                    if not w*.16 <= gap <= w*.9:
                        continue
                    margin = max(12, min(int(w*.063), int(gap*.12)))
                    left_blue = _fraction(blue, y, a-margin, a)
                    right_blue = _fraction(blue, y, d+1, d+1+margin)
                    inner_blue = _fraction(blue, y, b+3, c-3)
                    if _has_blue_island(blue, y, b+3, c-3):
                        continue
                    if route_policy == 'start_left':
                        # At the painted start fork, interior guide stripes sit
                        # on gray mat with no adjacent blue; require at least one
                        # outer blue border so the central dead-zone chevron
                        # (gray on both sides of both stripes) is never paired.
                        outside_ok = ((left_blue is not None and left_blue >= .25) or
                                      (right_blue is not None and right_blue >= .25))
                        inside_ok = inner_blue is not None and inner_blue <= .22
                        if not outside_ok or not inside_ok:
                            continue
                    elif (left_blue is None or right_blue is None or inner_blue is None or
                          left_blue < .35 or right_blue < .35 or inner_blue > .18):
                        continue
                    center = (left+right)/2
                    if any(abs(center-((item[0]+item[1])/2)) < w*.035
                           for item in candidates):
                        continue
                    candidates.append((left, right))
            candidates.sort(key=lambda pair: (pair[0]+pair[1])/2)
            candidate_counts.append(len(candidates))
            if len(candidates) > 1:
                centers = [(left+right)/2 for left, right in candidates]
                multi_spreads.append(max(centers)-min(centers))
            row_options.append((index, y, candidates))

        junction = bool(multi_spreads and max(multi_spreads) >= w*.10)
        selected = {}
        near_history = []
        route_choice_ambiguous = False
        # Walk from the closest scan row toward the horizon. A motion model
        # predicts straight continuation; route policy only overrides it when
        # the image contains visibly separated corridor alternatives.
        for index, y, candidates in reversed(row_options):
            if not candidates:
                continue
            if not near_history:
                predicted = w/2
            elif len(near_history) == 1:
                predicted = near_history[0][1]
            else:
                y0, x0 = near_history[0]
                y1, x1 = near_history[1]
                slope = (x0-x1)/(y0-y1) if y0 != y1 else 0.0
                predicted = x0 + slope*(y-y0)
            centers = [(left+right)/2 for left, right in candidates]
            if junction and len(candidates) > 1 and route_policy == 'start_left':
                # Reject narrow side wedge triangles (e.g. the painted start/finish
                # chevron corners) when a clearly wider main exit corridor exists.
                widths = [right-left for left, right in candidates]
                max_w = max(widths)
                viable = [j for j, bw in enumerate(widths) if bw >= max_w*.72]
                if not viable:
                    viable = list(range(len(candidates)))
                if index == len(self.ROWS)-1:
                    # Keep the camera-near part attached to the lane under the
                    # chassis if one exists; otherwise select the left branch
                    # directly so the robot never picks the right fork.
                    under_chassis = [j for j in viable
                                     if abs(centers[j]-predicted) <= w*.16]
                    if under_chassis:
                        choice = min(under_chassis,
                                     key=lambda j: (abs(centers[j]-predicted), centers[j]))
                    else:
                        choice = min(viable, key=lambda j: centers[j])
                else:
                    # Prefer a viable corridor continuing smoothly from the near
                    # row; if multiple equal-width branches exist (true Y-fork),
                    # still pick the left branch.
                    smooth = [j for j in viable
                              if abs(centers[j]-predicted) <= w*.16]
                    if smooth:
                        choice = min(smooth,
                                     key=lambda j: (abs(centers[j]-predicted), centers[j]))
                    else:
                        connected_left = [j for j in viable
                                          if centers[j] <= predicted + w*.035 and
                                          abs(centers[j]-predicted) <= w*.38]
                        choice = (min(connected_left, key=lambda j: centers[j])
                                  if connected_left else
                                  min(viable, key=lambda j: centers[j]))
            elif junction and len(candidates) > 1 and route_policy == 'finish_right':
                choice = len(candidates)-1
            elif junction and len(candidates) > 1 and route_policy == 'straight_left':
                straight_options = [j for j, center in enumerate(centers)
                                    if abs(center-predicted) <= w*.07]
                if straight_options:
                    ranked = sorted(straight_options,
                                    key=lambda j: (abs(centers[j]-predicted),
                                                   centers[j]))
                    choice = ranked[0]
                else:
                    # No straight corridor is visible (left/right fork):
                    # explicitly prefer the left branch and avoid turning right.
                    left_options = [j for j, center in enumerate(centers)
                                    if center <= predicted + w*.035]
                    if left_options:
                        choice = min(left_options,
                                     key=lambda j: (abs(centers[j]-predicted),
                                                    centers[j]))
                    else:
                        choice = min(range(len(candidates)),
                                     key=lambda j: centers[j])
            else:
                # Resolve close candidates from visible continuity and image
                # geometry instead of assigning a fixed left/right priority.
                choice = min(range(len(candidates)),
                             key=lambda j: (abs(centers[j]-predicted),
                                            abs(centers[j]-w/2)))
            left, right = candidates[choice]
            center = (left+right)/2
            selected[index] = (index, y, left, right, center, right-left)
            near_history.insert(0, (y, center))
            near_history = near_history[:2]

        # At a junction opening to the right, a single wide corridor can flare
        # out on the right while the left border stays straight, pulling the
        # apparent centerline right (causing the car to swing head-right into
        # the right branch). Cap anti-perspective right flare unless finish_right.
        if route_policy != 'finish_right' and not junction and 2 in selected:
            _, _, near_left, near_right, _, near_width = selected[2]
            for idx in (1, 0):
                if idx not in selected:
                    continue
                row_idx, row_y, row_left, row_right, _, row_gap = selected[idx]
                if (row_gap > near_width*1.12 and
                        row_left <= near_left + w*.04 and
                        row_right > near_right + w*.06):
                    capped_right = min(row_right, row_left + near_width)
                    selected[idx] = (row_idx, row_y, row_left, capped_right,
                                     (row_left+capped_right)/2.,
                                     capped_right-row_left)

        adaptive_far_scan_used = False
        # The farthest fixed scan row can miss a curved boundary simply because
        # the curve has moved above that horizontal row. Search a short band
        # above it for a directly observed pair, guided by the two nearer rows.
        # This does not run at junctions or when either nearer row is missing.
        if (not junction and 0 not in selected and 1 in selected and 2 in selected):
            middle, near = selected[1], selected[2]
            dy = near[1]-middle[1]
            slope = (near[4]-middle[4])/dy if dy else 0.
            adaptive_candidates = []
            for fraction in (.60, .57, .54, .51, .48):
                y = int(h*fraction)
                expected_center = middle[4] + slope*(y-middle[1])
                strip = yellow[max(0, y-2):min(h, y+3)]
                segments = _segments(np.max(strip, axis=0), max(4, int(w*.006)))
                row_candidates = []
                for i, (a, b) in enumerate(segments):
                    for c, d in segments[i+1:]:
                        left, right = (a+b)/2, (c+d)/2
                        gap = right-left
                        if not w*.16 <= gap <= w*.9:
                            continue
                        if not .50 <= gap/max(middle[5], 1.) <= 1.70:
                            continue
                        margin = max(10, min(int(w*.055), int(gap*.10)))
                        left_blue = _fraction(blue, y, a-margin, a)
                        right_blue = _fraction(blue, y, d+1, d+1+margin)
                        inner_blue = _fraction(blue, y, b+3, c-3)
                        if (left_blue is None or right_blue is None or inner_blue is None or
                                left_blue < .28 or right_blue < .28 or inner_blue > .24):
                            continue
                        center = (left+right)/2
                        if abs(center-expected_center) > w*.30:
                            continue
                        score = (abs(center-expected_center)/w +
                                 .12*abs(gap-middle[5])/max(middle[5], 1.))
                        row_candidates.append((score, left, right, center, gap))
                row_candidates.sort(key=lambda item: item[0])
                if not row_candidates:
                    continue
                if (len(row_candidates) > 1 and
                        abs(row_candidates[0][3]-row_candidates[1][3]) < w*.05 and
                        abs(row_candidates[0][0]-row_candidates[1][0]) < .035):
                    continue
                adaptive_candidates.append((y, row_candidates[0]))
            if adaptive_candidates:
                # Prefer the farthest scan row that still has unique paint and
                # blue-road support, extending lookahead without extrapolating.
                y, candidate = min(adaptive_candidates, key=lambda item: item[0])
                _, left, right, center, gap = candidate
                selected[0] = (0, y, left, right, center, gap)
                candidate_counts[0] = 1
                raw_segments[0] = _segments(
                    np.max(yellow[max(0, y-2):min(h, y+3)], axis=0),
                    max(4, int(w*.006)))
                adaptive_far_scan_used = True

        inferred_index = None
        # Interpolate only an interior missing row of a single corridor. The
        # near and far ends must both be observed in this frame.
        if (_observed_mask is None and not junction and len(selected) == 2 and
                0 in selected and len(self.ROWS)-1 in selected):
            missing = next(i for i in range(len(self.ROWS)) if i not in selected)
            if 0 < missing < len(self.ROWS)-1:
                before, after = selected[missing-1], selected[missing+1]
                y = int(h*self.ROWS[missing])
                t = (y-before[1]) / (after[1]-before[1])
                left = before[2] + t*(after[2]-before[2])
                right = before[3] + t*(after[3]-before[3])
                gap = right-left
                margin = max(12, min(int(w*.063), int(gap*.12)))
                left_blue = _fraction(blue, y, left-margin, left)
                right_blue = _fraction(blue, y, right+1, right+1+margin)
                inner_blue = _fraction(blue, y, left+3, right-3)
                blue_ok = (inner_blue is not None and inner_blue <= .18 and
                           left_blue is not None and left_blue >= .35 and
                           right_blue is not None and right_blue >= .35)
                # Both endpoints plus two intermediate bands must be observed.
                auxiliary_support = 0
                for fraction in (.25, .75):
                    ay = int(round(before[1] + fraction*(after[1]-before[1])))
                    al = int(round(before[2] + fraction*(after[2]-before[2])))
                    ar = int(round(before[3] + fraction*(after[3]-before[3])))
                    left_seen = np.any(yellow[max(0, ay-2):min(h, ay+3),
                                              max(0, al-6):min(w, al+7)])
                    right_seen = np.any(yellow[max(0, ay-2):min(h, ay+3),
                                               max(0, ar-6):min(w, ar+7)])
                    auxiliary_support += bool(left_seen and right_seen)
                if (blue_ok and w*.16 <= gap <= w*.9 and
                        max(before[5], after[5]) <= min(before[5], after[5])*1.5 and
                        abs(before[4]-after[4]) <= w*.12 and auxiliary_support == 2):
                    selected[missing] = (missing, y, left, right, (left+right)/2, gap)
                    inferred_index = missing

        # A bend can temporarily hide one painted border. Reconstruct the
        # opposite border from the last fully observed lane width, but only
        # when each contributing row has a single unambiguous yellow segment
        # and blue outside / gray road evidence supports exactly one side.
        single_edge_used = False
        single_edge_shape = False
        single_edge_inferred = {}
        if (_observed_mask is None and _repaired_mask is None and not junction and
                self._lane_widths is not None and
                self._lane_width_age <= self.MAX_LANE_WIDTH_AGE_FRAMES and
                self._single_boundary_frames < self.MAX_SINGLE_BOUNDARY_FRAMES and
                (self._single_boundary_started is None or
                 time.monotonic()-self._single_boundary_started <
                 self.MAX_SINGLE_BOUNDARY_SECONDS) and
                all(index in selected or len(raw_segments[index]) == 1
                    for index in range(len(self.ROWS)) )):
            for index, y, _ in row_options:
                if index in selected or len(raw_segments[index]) != 1:
                    continue
                a, b = raw_segments[index][0]
                edge_x = (a+b)/2.0
                lane_width = self._lane_widths[index]
                if not w*.16 <= lane_width <= w*.9:
                    continue
                margin = max(10, min(int(w*.05), int(lane_width*.10)))
                hypotheses = []
                # The observed stripe is the left edge: road lies to its right.
                left, right = edge_x, edge_x + lane_width
                if left >= margin and right+margin < w:
                    outside = _fraction(blue, y, left-margin, a)
                    inside = _fraction(blue, y, b+3, right-margin)
                    far_outside = _fraction(blue, y, right+1, right+1+margin)
                    if (outside is not None and outside >= .25 and
                            inside is not None and inside <= .22 and
                            far_outside is not None and far_outside >= .25):
                        hypotheses.append((left, right, 'right'))
                # The observed stripe is the right edge: road lies to its left.
                left, right = edge_x - lane_width, edge_x
                if left-margin >= 0 and right+margin < w:
                    far_outside = _fraction(blue, y, left-margin, left)
                    inside = _fraction(blue, y, left+margin, a-2)
                    outside = _fraction(blue, y, b+2, right+margin)
                    if (far_outside is not None and far_outside >= .25 and
                            inside is not None and inside <= .22 and
                            outside is not None and outside >= .25):
                        hypotheses.append((left, right, 'left'))
                if len(hypotheses) == 1:
                    left, right, inferred_side = hypotheses[0]
                    selected[index] = (index, y, left, right,
                                       (left+right)/2, right-left)
                    single_edge_inferred[index] = inferred_side
                    single_edge_used = True

            single_edge_shape = (single_edge_used and
                                 len(selected) == len(self.ROWS) and
                                 all(index in selected for index in range(len(self.ROWS))))

        points = [selected[index] for index in sorted(selected)]
        indices = {point[0] for point in points}
        widths = [point[5] for point in points]
        centers = [point[4] for point in points]
        center_span = (max(centers)-min(centers))/w if centers else 1.0
        if junction:
            direction = ('straight' if abs(centers[0]-centers[-1]) <= w*.07 else
                         'left' if centers[0] < centers[-1] else 'right') if centers else 'uncertain'
            # Exiting the left start-merge corridor slopes gently rightward into
            # the main lane while the corridor center remains left/centered of
            # the chassis; classify that merge as straight instead of a forbidden
            # right fork so the controller drives out smoothly.
            if (route_policy == 'start_left' and direction == 'right' and
                    centers and centers[-1] <= w*.58 and centers[0] <= w*.62):
                direction = 'straight'
            route = ('start_left_' + direction if route_policy == 'start_left' else
                     'finish_right_' + direction if route_policy == 'finish_right' else
                     direction)
            enough = len(points) == len(self.ROWS) and 0 in indices and len(self.ROWS)-1 in indices
            span_limit = .42 if route_policy in ('start_left', 'finish_right') else .34
            width_limit = 2.6
        else:
            route = 'normal'
            enough = len(points) == len(self.ROWS) and 0 in indices and len(self.ROWS)-1 in indices
            span_limit = .22
            width_limit = 2.5
        consistent_width = bool(widths) and max(widths)/min(widths) <= width_limit
        # Smooth, consistently bending lanes may exceed the old span gate.
        # A large reversal at the middle row still requires a stopped search.
        smooth_bend = (len(centers) == 3 and
                       (centers[0]-centers[1])*(centers[1]-centers[2]) >= 0 and
                       abs(centers[0]-2*centers[1]+centers[2])/w <=
                       (.16 if adaptive_far_scan_used else .10) and
                       consistent_width)
        sharp = len(points) >= 3 and center_span > (
            max(span_limit, .42 if adaptive_far_scan_used else .34)
            if smooth_bend and not junction else span_limit)
        single_edge_shape = (single_edge_shape and route == 'normal' and
                             consistent_width and not sharp)
        valid_shape = (enough and consistent_width and not sharp and
                       not single_edge_used and not route_choice_ambiguous)
        if valid_shape and not junction and len(points) == 3:
            # Keep three control rows, but cross-check four intermediate rows.
            # A middle-point kink needs independent yellow-paint support.
            support = 0
            for before, after in zip(points, points[1:]):
                for fraction in (1/3, 2/3):
                    sample_y = int(before[1]+fraction*(after[1]-before[1]))
                    matches = []
                    for column in (2, 3):
                        sample_x = int(before[column]+fraction*(after[column]-before[column]))
                        matches.append(np.any(yellow[max(0, sample_y-2):sample_y+3,
                                                     max(0, sample_x-12):sample_x+13]))
                    support += bool(all(matches))
            kink = abs(centers[0]-2*centers[1]+centers[2])/w
            min_support = 3 if adaptive_far_scan_used else 2
            if kink > .07 and support < min_support:
                valid_shape = False
        if valid_shape:
            self._single_boundary_frames = 0
            self._single_boundary_started = None
        if _observed_mask is not None:
            # Repairs are inferred. A repaired candidate must be a single
            # corridor and most selected rows need both original yellow edges.
            def observed(y, x):
                x = int(round(x))
                return np.any(_observed_mask[max(0, y-2):min(h, y+3),
                                             max(0, x-6):min(w, x+7)])
            supported = sum(bool(observed(y, left) and observed(y, right))
                            for _, y, left, right, _, _ in points)
            auxiliary_support = 0
            for before, after in zip(points, points[1:]):
                y = (before[1]+after[1])//2
                left, right = (before[2]+after[2])/2, (before[3]+after[3])/2
                auxiliary_support += bool(observed(y, left) and observed(y, right))
            valid_shape = (valid_shape and not junction and supported >= 2 and
                           len(points) - supported <= 1 and auxiliary_support == 2)
        # Prefer the dense, color-validated curve when the measured corridor
        # is insufficient, including a sharp three-row kink.
        route_is_uncertain = (route == 'uncertain' or
                              route.endswith('_uncertain'))
        junction_path_resolved = (junction and not route_choice_ambiguous and
                                  not route_is_uncertain)
        center_delta = (abs(centers[0]-centers[-1])/w
                        if len(centers) == 3 else 0.)
        center_kink = (abs(centers[0]-2*centers[1]+centers[2])/w
                       if len(centers) == 3 else 0.)
        dense_bend_hint = (len(centers) == 3 and
                           (center_delta >= .18 or center_kink >= .08 or
                            max(abs(centers[0]-centers[1]),
                                abs(centers[1]-centers[2]))/w >= .12 or
                            adaptive_far_scan_used))
        if ((not valid_shape or (dense_bend_hint and not junction)) and
                (not junction or junction_path_resolved) and
                not route_choice_ambiguous and _repaired_mask is None and
                _observed_mask is None):
            fallback = self._large_bend_fallback(
                frame, yellow, blue, route, route_policy,
                allow_junction=junction_path_resolved)
            if fallback is not None:
                self._stable = max(0, self._stable-1)
                return fallback
        lookahead_x, center_curve = (None, None)
        if valid_shape:
            lookahead_x, center_curve = _fit_bezier_path(
                [(point[4], point[1]) for point in points], w, h)
            valid_shape = center_curve is not None
        if valid_shape:
            cv2.polylines(out, [center_curve], False, (0, 255, 0), 2)
            if adaptive_far_scan_used:
                far_y = selected[0][1]
                cv2.line(out, (0, far_y), (w-1, far_y), (255, 255, 0), 1)
                cv2.putText(out, 'ADAPTIVE FAR SCAN', (6, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 0), 1)
            for point_index, y, left, right, center, _ in points:
                cv2.circle(out, (int(left), y), 5, (255, 255, 0), -1)
                cv2.circle(out, (int(right), y), 5, (255, 255, 0), -1)
                color = (255, 0, 255) if point_index == inferred_index else (0, 255, 0)
                cv2.circle(out, (int(center), y), 5, color, -1)
            cv2.circle(out, (int(round(lookahead_x)), int(h*.76)), 6,
                       (0, 255, 255), -1)
            error = max(-1.0, min(1.0, (lookahead_x-w/2)/(w/2)))
            same_route_family = (
                route == self._last_route or
                (route in ('start_left_straight', 'start_left_left') and
                 self._last_route in ('start_left_straight', 'start_left_left')))
            if (self._last_error is None or not same_route_family or
                    abs(error-self._last_error) > .12):
                self._stable = 1
            else:
                self._stable += 1
            self._last_error, self._last_route = error, route
            valid = self._stable >= self.stable_frames
            if (valid and len(points) == len(self.ROWS) and
                    inferred_index is None and _observed_mask is None and
                    route == 'normal' and not junction and not sharp and
                    not adaptive_far_scan_used):
                self._remember_trajectory(points, w, route)
            # Keep a perspective-specific width model only from stable frames
            # where all three rows saw both original yellow borders.
            if (valid and len(points) == len(self.ROWS) and inferred_index is None and
                    _observed_mask is None and route == 'normal' and
                    not adaptive_far_scan_used):
                observed_widths = [selected[index][5]
                                   for index in range(len(self.ROWS))]
                if self._lane_widths is None:
                    self._lane_widths = observed_widths
                else:
                    blended = []
                    for old, new in zip(self._lane_widths, observed_widths):
                        if .70 <= new/max(old, 1.0) <= 1.30:
                            blended.append(.8*old + .2*new)
                        else:
                            # A sudden apparent width change usually means a
                            # different view; require two stable frames there.
                            blended.append(new)
                    self._lane_widths = blended
                self._lane_width_age = 0
            reason = ('junction candidate pending stability: '+route
                      if junction and not valid else
                      'junction route candidate: '+route if junction else
                      'candidate pending stability' if not valid else
                      'candidate only')
            if _observed_mask is not None:
                reason = 'repaired gap: ' + reason
            elif inferred_index is not None:
                reason = 'interpolated gap: ' + reason
        elif single_edge_shape:
            valid = False
            if self._single_boundary_started is None:
                self._single_boundary_started = time.monotonic()
            self._single_boundary_frames += 1
            self._trajectory_age += 1
            lookahead_x, _ = _fit_bezier_path(
                [(point[4], point[1]) for point in points], w, h)
            if lookahead_x is not None:
                error = max(-1.0, min(1.0, (lookahead_x-w/2)/(w/2)))
                reason = 'single-boundary estimate: {}/{} rows; crawl only'.format(
                    self._single_boundary_frames, self.MAX_SINGLE_BOUNDARY_FRAMES)
            else:
                single_edge_shape = False
                error = None
                reason = 'single-boundary estimate failed to fit'
        else:
            error = None
            valid = False
            visible_rows = sum(count > 0 for count in candidate_counts)
            reason = ('junction ambiguous' if junction or route_choice_ambiguous
                      else 'boundaries ambiguous') + \
                     ' ({}/{} rows)'.format(visible_rows, len(self.ROWS))
            for _, y, left, right, center, _ in points:
                cv2.drawMarker(out, (int(center), y), (255, 0, 255),
                               cv2.MARKER_CROSS, 12, 2)
        confidence = len(points)/len(self.ROWS) if valid_shape else 0.0
        cv2.line(out, (w//2, int(h*.55)), (w//2, h-1), (255, 0, 0), 1)
        cv2.rectangle(out, (0, 0), (w, 32), (0, 0, 0), -1)
        label = ('ROUTE '+route.upper() if valid else
                 'SINGLE EDGE / CRAWL' if single_edge_shape else
                 'UNCERTAIN / STOP') + ' (UNVERIFIED)'
        cv2.putText(out, label, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    (0, 220, 255) if valid or single_edge_shape else (0, 0, 255), 2)
        bend, bend_strength = (0, 0.)
        if (len(points) >= 3 and not junction and not single_edge_used and
                inferred_index is None and _observed_mask is None and
                _repaired_mask is None):
            bend, bend_strength = estimate_boundary_bend(
                yellow, [(p[1], p[2], p[3]) for p in points])
        reported_centers = np.asarray(centers, dtype=np.float64)
        if adaptive_far_scan_used and valid_shape and center_curve is not None:
            reported_centers = np.interp(
                np.asarray(self.ROWS)*h, center_curve[:, 1], center_curve[:, 0])
        result = LaneResult(valid, error if valid_shape or single_edge_shape else None,
                            sharp, .67 if single_edge_shape else confidence,
                            reason, out, route, junction,
                            tuple(center/w for center in reported_centers)
                            if len(reported_centers) == 3 else (),
                            2*(reported_centers[0]-reported_centers[-1])/w
                            if len(reported_centers) == 3 else 0.0,
                            2*(reported_centers[0]-2*reported_centers[1]+
                               reported_centers[2])/w
                            if len(reported_centers) == 3 else 0.0,
                            tuple(index for index, count in enumerate(candidate_counts)
                                  if count == 1), bend, bend_strength,
                            adaptive_far_scan_used)
        if (_repaired_mask is None and not valid_shape and not single_edge_shape and
                not junction and not sharp):
            repair_input = yellow.copy()
            repair_input[:int(h*.55)] = 0
            repaired_roi = repair_curve_gaps(repair_input, max_gap=30)
            added = cv2.bitwise_and(repaired_roi, cv2.bitwise_not(repair_input))
            if not np.any(added):
                repaired_roi, added = repair_straight_gaps(repair_input, max_gap=30)
            if np.any(added):
                repaired = cv2.bitwise_or(yellow, repaired_roi)
                (self._last_error, self._last_route, self._stable,
                 self._trajectory_centers, self._trajectory_delta,
                 self._trajectory_route, self._trajectory_age,
                 self._trajectory_time,
                 self._lane_widths, self._lane_width_age,
                 self._single_boundary_frames,
                 self._single_boundary_started) = previous_state
                return self.analyze_route(frame, route_policy, repaired, yellow, hsv)
        if not valid_shape and not single_edge_shape:
            memory_result = None
            row_indices = {point[0] for point in points}
            far_row_missing_only = len(points) == 2 and row_indices == {1, 2}
            # A large bend can move the far boundary outside the first fixed
            # scan row. Permit only a brief two-row continuation from a recent
            # stable path in this case; junctions and near-row losses remain
            # rejected, and the controller keeps its crawl-speed limit.
            allow_partial = (not junction and not route_choice_ambiguous and
                             (not sharp or far_row_missing_only))
            if allow_partial and _observed_mask is None:
                partial = self._continue_partial_trajectory(out, w, h, route, points)
                if partial is not None:
                    self._stable = max(0, self._stable-1)
                    return partial
            if not junction and not sharp and not route_choice_ambiguous:
                memory_result = self._continue_recent_trajectory(
                    out, w, h, route, reason)
            if memory_result is not None:
                self._stable = max(0, self._stable - 1)
                return memory_result
            self.reset(preserve_lane_widths=True)
        return result

    def analyze(self, frame, route_policy=None, detect_black=True):
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError('expected uint8 BGR frame')
        h, w = frame.shape[:2]
        if h < 100 or w < 160:
            raise ValueError('frame is too small')
        if route_policy is None:
            route_policy = 'straight_left'
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        result = self.analyze_route(frame, route_policy, _hsv=hsv)
        blue = cv2.inRange(hsv, np.array([85, 115, 30], np.uint8),
                           np.array([135, 255, 255], np.uint8))
        yellow = yellow_mask(hsv)
        corner_hint = transverse_corner_search_hint(frame, hsv, yellow=yellow, blue=blue)
        topo = analyze_road_topology(hsv, yellow=yellow, blue=blue)
        if corner_hint == 0:
            if topo.corner_direction_hint != 0:
                corner_hint = topo.corner_direction_hint
            elif topo.is_t_junction:
                corner_hint = 1 if route_policy == 'finish_right' else -1
        # Detect when the forward lane reaches the front yellow/blue top line
        # (including an oblique line cutting in from the front-left), close enough
        # to pivot 90 deg at the crossing without stopping early or crossing the line.
        center_band = blue[int(h*.76):int(h*.96), int(w*.34):int(w*.66)]
        front_left_band = blue[int(h*.78):int(h*.96), int(w*.22):int(w*.56)]
        mid_front_band = blue[int(h*.76):int(h*.95), int(w*.36):int(w*.64)]
        center_blocked = bool(center_band.size and np.mean(center_band != 0) >= .52)
        oblique_left_blocked = bool(
            front_left_band.size and mid_front_band.size and
            np.mean(front_left_band != 0) >= .45 and
            np.mean(mid_front_band != 0) >= .28)
        front_blocked = center_blocked or oblique_left_blocked
        forward_open = bool(not front_blocked and topo.forward_connected)
        if forward_open:
            # The connected road still continues straight ahead: this is a
            # normal straight / smooth curve, never a dead-end corner.
            corner_hint = 0
        if not result.valid and not result.junction:
            result = replace(result, search_hint=(corner_hint or
                                                  single_boundary_search_hint(frame)))
        straight_confidence, straight_side = (0., 0)
        if not result.valid and not result.junction and not result.sharp_turn:
            straight_confidence, straight_side = straight_boundary_evidence(frame, hsv)
        (fb_seen, fb_both, fb_err, fb_wall_y, fb_near_y,
         fb_left_blk, fb_right_blk) = detect_finish_bay(
            hsv, yellow=yellow, blue=blue, return_near_y=True)
        fb_heading, fb_wall_slope = (
            detect_finish_bay_alignment(hsv, yellow=yellow, blue=blue, end_wall_y=fb_wall_y)
            if (fb_seen or fb_err is not None or fb_wall_y is not None or front_blocked)
            else (0.0, None))
        if detect_black:
            bl_seen, bl_y, bl_span = detect_black_line(
                hsv, yellow=yellow, blue=blue)
        else:
            bl_seen, bl_y, bl_span = False, None, None
        return replace(result,
                       corner_hint=corner_hint, front_blocked=front_blocked,
                       junction_left_tip=junction_left_inner_tip(hsv, connected_road=topo.road_mask),
                       forward_open=forward_open,
                       straight_boundary_confidence=straight_confidence,
                       straight_boundary_side=straight_side,
                       finish_bay_seen=fb_seen,
                       finish_bay_both_outer=fb_both,
                       finish_bay_error=fb_err,
                       finish_end_wall_y=fb_wall_y,
                       finish_bay_near_y=fb_near_y,
                       finish_bay_left_blocked=fb_left_blk,
                       finish_bay_right_blocked=fb_right_blk,
                       finish_bay_heading=fb_heading,
                       finish_end_wall_slope=fb_wall_slope,
                       black_line_seen=bl_seen,
                       black_line_y=bl_y,
                       black_line_span=bl_span)
