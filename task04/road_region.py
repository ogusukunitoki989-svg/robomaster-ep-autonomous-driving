# -*- coding: utf-8 -*-
"""Connected drivable-road topology helper for junction/corner disambiguation.

This auxiliary perception module segments the gray track region that is
physically connected to the area directly in front of the robot's bumper
(blocked by yellow paint borders and blue off-track regions). From that clean
connected region it reports:
- left_exit_open / right_exit_open: whether a genuine corridor opens to the
  left or right side in the mid-lower band;
- forward_connected: whether the connected track continues straight ahead;
- corner_direction_hint: -1 (left-only corner), +1 (right-only corner), or 0
  (both/neither open).

It does NOT replace normal lane tracking; it only disambiguates corners and
junctions so smooth arcs stay on curve tracking and right-angle corners never
turn toward a blue wall.
"""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class RoadTopology:
    connected_ratio: float = 0.0
    forward_connected: bool = False
    left_exit_open: bool = False
    right_exit_open: bool = False
    is_t_junction: bool = False
    corner_direction_hint: int = 0  # -1 left, +1 right, 0 ambiguous/none
    left_exit_ratio: float = 0.0
    right_exit_ratio: float = 0.0
    forward_ratio: float = 0.0
    road_mask: object = None


def analyze_road_topology(hsv, yellow=None, blue=None):
    """Extract the road component connected to the robot front and classify exits."""
    # Downsample to a fast 160x90 grid so topology analysis takes < 1 ms even
    # on 720p frames without sacrificing thin-line barrier accuracy.
    h0, w0 = hsv.shape[:2]
    tw, th = 160, 90
    if yellow is None:
        yellow0 = cv2.inRange(hsv, np.array([12, 30, 45], np.uint8),
                              np.array([52, 255, 255], np.uint8))
    else:
        yellow0 = yellow
    if blue is None:
        # S >= 115 separates true blue off-track mat (S~130-250) from cool-lit
        # gray track surfaces (S~40-95 under indoor white LEDs).
        blue0 = cv2.inRange(hsv, np.array([85, 115, 30], np.uint8),
                            np.array([135, 255, 255], np.uint8))
    else:
        blue0 = blue

    if w0 > tw or h0 > th:
        hsv_s = cv2.resize(hsv, (tw, th), interpolation=cv2.INTER_AREA)
        # Preserve thin transverse yellow lines at the far side of T-junctions
        # instead of dropping them via INTER_NEAREST skipping rows.
        yellow_s = (cv2.resize(yellow0, (tw, th), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
        blue_s = (cv2.resize(blue0, (tw, th), interpolation=cv2.INTER_AREA) >= 64).astype(np.uint8) * 255
    else:
        hsv_s, yellow_s, blue_s = hsv, yellow0, blue0
    h, w = hsv_s.shape[:2]

    # Estimate the gray track's own saturation right in front of the bumper so
    # specularly-glared distant blue islands (e.g. S~78-112 under overhead white
    # lights when the gray track has S~40-50) still act as barrier instead of
    # leaking into the background wall and falsely setting forward_connected=True.
    seed_band = hsv_s[int(h * 0.78):int(h * 0.94), int(w * 0.30):int(w * 0.70)]
    seed_non_barrier = (
        (yellow_s[int(h * 0.78):int(h * 0.94), int(w * 0.30):int(w * 0.70)] == 0) &
        (blue_s[int(h * 0.78):int(h * 0.94), int(w * 0.30):int(w * 0.70)] == 0)
    )
    if np.count_nonzero(seed_non_barrier) >= 20:
        seed_s_med = float(np.median(seed_band[:, :, 1][seed_non_barrier]))
    else:
        seed_s_med = 55.0
    glare_blue_s_min = int(max(74, min(115, round(seed_s_med + 24))))
    glare_blue = cv2.inRange(
        hsv_s,
        np.array([98, glare_blue_s_min, 35], np.uint8),
        np.array([132, 255, 255], np.uint8),
    )
    glare_blue[int(h * 0.65):, :] = 0
    blue_all = cv2.bitwise_or(blue_s, glare_blue)

    # Drivable track: everything that is neither yellow tape nor blue mat.
    # Gray surface (S <= 110) plus dark pixels (V <= 80) so the black target
    # marker tapes that cross the track never cut the road component apart.
    gray = cv2.bitwise_or(
        cv2.inRange(hsv_s, np.array([0, 0, 35], np.uint8),
                    np.array([180, 110, 255], np.uint8)),
        cv2.inRange(hsv_s, np.array([0, 0, 0], np.uint8),
                    np.array([180, 255, 80], np.uint8)))
    barrier = cv2.bitwise_or(yellow_s, blue_all)
    barrier = cv2.dilate(barrier, np.ones((3, 3), np.uint8), iterations=1)
    drivable = cv2.bitwise_and(gray, cv2.bitwise_not(barrier))
    drivable = cv2.morphologyEx(drivable, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Ignore the top horizon (room walls/chairs above the mat).
    drivable[:int(h * 0.30), :] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(drivable, connectivity=4)
    if num_labels <= 1:
        return RoadTopology()

    # Seed from the region immediately in front of the robot bumper (skipping the
    # small orange blaster tip at bottom-center by spanning left/right of center).
    seed_roi = labels[int(h * 0.80):int(h * 0.96), int(w * 0.28):int(w * 0.72)]
    seed_labels, counts = np.unique(seed_roi[seed_roi > 0], return_counts=True)
    if seed_labels.size == 0:
        return RoadTopology()
    best_idx = int(np.argmax(counts))
    main_label = int(seed_labels[best_idx])
    if int(counts[best_idx]) < int(h * w * 0.004):
        return RoadTopology()

    road = (labels == main_label)
    connected_ratio = float(np.mean(road[int(h * 0.30):, :]))

    # Side exit openings in the mid-lower corridor band (y: 0.45h .. 0.88h).
    # A genuine 90-deg turn or T-branch opens a wide band of connected gray road
    # all the way to the left or right edge of the frame.
    left_band = road[int(h * 0.45):int(h * 0.88), int(w * 0.01):int(w * 0.16)]
    right_band = road[int(h * 0.45):int(h * 0.88), int(w * 0.84):int(w * 0.99)]
    left_exit_ratio = float(np.mean(left_band)) if left_band.size else 0.0
    right_exit_ratio = float(np.mean(right_band)) if right_band.size else 0.0

    # Forward continuation: does the connected track reach cleanly into the
    # mid-upper forward window without being sealed by a transverse T-junction wall?
    fwd_patch = road[int(h * 0.38):int(h * 0.62), int(w * 0.32):int(w * 0.68)]
    fwd_top = road[int(h * 0.30):int(h * 0.42), int(w * 0.32):int(w * 0.68)]
    forward_ratio = float(np.mean(fwd_patch)) if fwd_patch.size else 0.0
    fwd_top_ratio = float(np.mean(fwd_top)) if fwd_top.size else 0.0
    both_sides_wide = (left_exit_ratio >= 0.20 and right_exit_ratio >= 0.20)
    forward_connected = (forward_ratio >= 0.45) and not (both_sides_wide and fwd_top_ratio < 0.45)

    # Also check outer-side blue wall presence to avoid mistaking a mild curve
    # for a dead-end corner: a true corner exit is wide and asymmetric.
    left_exit_open = left_exit_ratio >= 0.24
    right_exit_open = right_exit_ratio >= 0.24
    # A dead-end T-junction has the forward corridor blocked by the opposite
    # transverse boundary while BOTH left and right corridors open cleanly.
    is_t_junction = (not forward_connected and
                     left_exit_ratio >= 0.22 and
                     right_exit_ratio >= 0.22)

    corner_direction_hint = 0
    if not forward_connected:
        if right_exit_open and not left_exit_open and right_exit_ratio >= left_exit_ratio + 0.16:
            corner_direction_hint = 1
        elif left_exit_open and not right_exit_open and left_exit_ratio >= right_exit_ratio + 0.16:
            corner_direction_hint = -1

    return RoadTopology(
        connected_ratio=connected_ratio,
        forward_connected=forward_connected,
        left_exit_open=left_exit_open,
        right_exit_open=right_exit_open,
        is_t_junction=is_t_junction,
        corner_direction_hint=corner_direction_hint,
        left_exit_ratio=left_exit_ratio,
        right_exit_ratio=right_exit_ratio,
        forward_ratio=forward_ratio,
        road_mask=road,
    )
