"""Synthetic geometric checks; these do not calibrate a real course."""
import unittest

import cv2
import numpy as np

from lane_follow_vision import (LaneDetector, detect_black_line,
                                detect_finish_bay, junction_left_inner_tip)
from road_region import analyze_road_topology


def scene(y=180, paint=True):
    image = np.full((360, 640, 3), 175, np.uint8)
    polygon = np.array([(0, y), (215, y), (0, y+120)], np.int32)
    cv2.fillPoly(image, [polygon], (180, 50, 10))
    if paint:
        cv2.polylines(image, [polygon], True, (0, 220, 220), 8)
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


class InnerTipTests(unittest.TestCase):
    def test_observed_corner_moves_down_the_image(self):
        first = junction_left_inner_tip(scene(175))
        second = junction_left_inner_tip(scene(220))
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertGreater(second[1], first[1]+.08)
        self.assertAlmostEqual(first[0], 215/640, delta=.04)

    def test_blue_without_painted_boundary_is_not_evidence(self):
        self.assertIsNone(junction_left_inner_tip(scene(paint=False)))

    def test_straight_edge_and_empty_image_do_not_create_corner(self):
        image = np.full((360, 640, 3), 175, np.uint8)
        self.assertIsNone(junction_left_inner_tip(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)))
        cv2.rectangle(image, (0, 0), (130, 359), (180, 50, 10), -1)
        cv2.line(image, (130, 0), (130, 359), (0, 220, 220), 8)
        self.assertIsNone(junction_left_inner_tip(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)))

    def test_vertical_lower_edge_left_corner_is_detected(self):
        image = np.full((360, 640, 3), 175, np.uint8)
        polygon = np.array([(0, 190), (210, 190), (215, 359), (0, 359)], np.int32)
        cv2.fillPoly(image, [polygon], (180, 50, 10))
        cv2.polylines(image, [polygon], True, (0, 220, 220), 8)
        tip = junction_left_inner_tip(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        self.assertIsNotNone(tip)
        self.assertAlmostEqual(tip[0], 210/640, delta=.04)
        self.assertAlmostEqual(tip[1], 190/360, delta=.04)

    def test_horizontal_yaw_sweep_preserves_learned_lane_widths(self):
        detector = LaneDetector(stable_frames=1)
        detector.set_view((-16., 0., -16., 0.))
        detector._lane_widths = [200., 240., 280.]
        detector.set_view((-16., 90., -16., 90.))
        self.assertEqual(detector._lane_widths, [200., 240., 280.])
        detector.set_view((-23., 90., -23., 90.))
        self.assertIsNone(detector._lane_widths)

    def test_right_angle_right_turn_does_not_create_left_tip(self):
        # A 90-deg right turn has a continuous outer blue wall on the left and top,
        # never an island opening toward the left.
        image = np.full((360, 640, 3), 175, np.uint8)
        outer_wall = np.array([(0, 0), (639, 0), (639, 170), (180, 170),
                               (180, 359), (0, 359)], np.int32)
        cv2.fillPoly(image, [outer_wall], (180, 50, 10))
        cv2.polylines(image, [np.array([(180, 359), (180, 170), (639, 170)], np.int32)],
                      False, (0, 220, 220), 8)
        self.assertIsNone(junction_left_inner_tip(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)))

    def test_right_opening_flare_does_not_pull_centerline_right(self):
        # Left border stays straight at x=180; near right border is at x=460,
        # while the far right border flares open to x=600 (a right-side branch).
        image = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        road = np.array([(180, 180), (600, 180), (600, 250), (460, 275),
                         (460, 359), (180, 359)], np.int32)
        cv2.fillPoly(image, [road], (180, 180, 180))
        cv2.line(image, (180, 180), (180, 359), (0, 220, 220), 8)
        cv2.polylines(image, [np.array([(600, 180), (600, 250), (460, 275), (460, 359)], np.int32)],
                      False, (0, 220, 220), 8)
        res = LaneDetector(stable_frames=1).analyze(image, route_policy='straight_left')
        self.assertTrue(res.valid)
        self.assertLessEqual(res.error, .05)

    def test_oblique_front_left_boundary_triggers_front_blocked_early(self):
        # Oblique boundary still far ahead in the upper-mid frame should let the
        # car keep driving closer to the front line before stopping.
        far_image = np.full((360, 640, 3), 175, np.uint8)
        far_blue = np.array([(0, 175), (410, 225), (410, 265), (0, 265)], np.int32)
        cv2.fillPoly(far_image, [far_blue], (180, 50, 10))
        cv2.line(far_image, (0, 175), (410, 225), (0, 220, 220), 10)
        res_far = LaneDetector(stable_frames=1).analyze(far_image, route_policy='straight_left')
        self.assertFalse(res_far.front_blocked)

        # Once the oblique front-left boundary reaches the near top-line band,
        # front_blocked triggers before the left wheel crosses the yellow tape.
        near_image = np.full((360, 640, 3), 175, np.uint8)
        oblique_blue = np.array([(0, 265), (440, 305), (440, 359), (0, 359)], np.int32)
        cv2.fillPoly(near_image, [oblique_blue], (180, 50, 10))
        cv2.line(near_image, (0, 265), (440, 305), (0, 220, 220), 10)
        res = LaneDetector(stable_frames=1).analyze(near_image, route_policy='straight_left')
        self.assertTrue(res.front_blocked)

        # Normal straight lane must NOT trigger front_blocked.
        straight = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        straight[:, 170:470] = (180, 180, 180)
        straight[:, 165:175] = (0, 220, 220)
        straight[:, 465:475] = (0, 220, 220)
        res_straight = LaneDetector(stable_frames=1).analyze(straight, route_policy='straight_left')
        self.assertFalse(res_straight.front_blocked)
        self.assertTrue(res_straight.forward_open)

    def test_forward_open_distinguishes_straight_junction_from_dead_end_corner(self):
        # Straight T-junction: left blue island with an open gray road straight ahead.
        open_junction = np.full((360, 640, 3), 175, np.uint8)
        island = np.array([(0, 190), (200, 190), (190, 359), (0, 359)], np.int32)
        cv2.fillPoly(open_junction, [island], (180, 50, 10))
        cv2.polylines(open_junction, [island], True, (0, 220, 220), 8)
        open_junction[:, 470:] = (180, 50, 10)
        open_junction[:, 465:475] = (0, 220, 220)
        res_open = LaneDetector(stable_frames=1).analyze(open_junction, route_policy='straight_left')
        self.assertTrue(res_open.forward_open)
        self.assertFalse(res_open.front_blocked)

        # Dead-end corner: blue wall spans the upper-mid forward area.
        dead_end = np.full((360, 640, 3), 175, np.uint8)
        dead_end[:220, :] = (180, 50, 10)
        dead_end[215:225, :] = (0, 220, 220)
        res_dead = LaneDetector(stable_frames=1).analyze(dead_end, route_policy='straight_left')
        self.assertFalse(res_dead.forward_open)

    def test_road_topology_detects_right_and_left_90_deg_corners(self):
        # Right 90-deg corner: blue wall on left and top, gray road exiting right.
        right_corner = np.full((360, 640, 3), 175, np.uint8)
        outer = np.array([(0, 0), (639, 0), (639, 205), (170, 205),
                          (170, 359), (0, 359)], np.int32)
        cv2.fillPoly(right_corner, [outer], (180, 50, 10))
        cv2.polylines(right_corner,
                      [np.array([(170, 359), (170, 205), (639, 205)], np.int32)],
                      False, (0, 220, 220), 8)
        topo_r = analyze_road_topology(cv2.cvtColor(right_corner, cv2.COLOR_BGR2HSV))
        self.assertFalse(topo_r.forward_connected)
        self.assertTrue(topo_r.right_exit_open)
        self.assertFalse(topo_r.left_exit_open)
        self.assertEqual(topo_r.corner_direction_hint, 1)
        res_r = LaneDetector(stable_frames=1).analyze(right_corner, route_policy='straight_left')
        self.assertEqual(res_r.corner_hint, 1)

        # Left 90-deg corner: mirror image.
        left_corner = cv2.flip(right_corner, 1)
        topo_l = analyze_road_topology(cv2.cvtColor(left_corner, cv2.COLOR_BGR2HSV))
        self.assertFalse(topo_l.forward_connected)
        self.assertTrue(topo_l.left_exit_open)
        self.assertFalse(topo_l.right_exit_open)
        self.assertEqual(topo_l.corner_direction_hint, -1)

    def test_smooth_left_arc_does_not_create_false_tip_or_corner_hint(self):
        # Smooth circular left arc (inner radius 160 px) should NOT produce a
        # sharp junction tip or a 90-deg corner direction hint.
        arc_img = np.full((360, 640, 3), 175, np.uint8)
        cv2.circle(arc_img, (40, 350), 170, (180, 50, 10), -1)
        cv2.circle(arc_img, (40, 350), 170, (0, 220, 220), 8)
        hsv = cv2.cvtColor(arc_img, cv2.COLOR_BGR2HSV)
        self.assertIsNone(junction_left_inner_tip(hsv))
        topo = analyze_road_topology(hsv)
        self.assertTrue(topo.forward_connected)
        self.assertEqual(topo.corner_direction_hint, 0)

    def test_dead_end_t_junction_both_exits_open_gives_policy_hint(self):
        # Forward blocked by horizontal yellow+blue wall, both left and right
        # gray corridors open cleanly (classic T-junction).
        t_img = np.full((360, 640, 3), 175, np.uint8)
        t_img[:210, :] = (180, 50, 10)
        t_img[205:215, :] = (0, 220, 220)
        topo = analyze_road_topology(cv2.cvtColor(t_img, cv2.COLOR_BGR2HSV))
        self.assertFalse(topo.forward_connected)
        self.assertTrue(topo.left_exit_open)
        self.assertTrue(topo.right_exit_open)
        self.assertTrue(topo.is_t_junction)
        res_left = LaneDetector(stable_frames=1).analyze(t_img, route_policy='start_left')
        self.assertEqual(res_left.corner_hint, -1)
        res_right = LaneDetector(stable_frames=1).analyze(t_img, route_policy='finish_right')
        self.assertEqual(res_right.corner_hint, 1)

    def test_detect_finish_bay_finds_right_bay_and_end_wall(self):
        # Synthetic dual start/finish bay: blue outside left/right/top,
        # horizontal yellow end line at y=160, three vertical yellow lines
        # separating left START bay and right FINISH bay (with dark ink).
        img = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        img[160:, 110:540] = (175, 175, 175)
        cv2.line(img, (110, 160), (540, 160), (0, 220, 220), 8)
        cv2.line(img, (110, 160), (110, 359), (0, 220, 220), 8)
        cv2.line(img, (320, 160), (320, 359), (0, 220, 220), 8)
        cv2.line(img, (540, 160), (540, 359), (0, 220, 220), 8)
        # Draw dark ink block inside right bay mimicking "终点" text.
        cv2.rectangle(img, (390, 210), (470, 250), (20, 20, 20), -1)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        seen, both_outer, err, wall_y = detect_finish_bay(hsv)
        self.assertTrue(seen)
        self.assertTrue(both_outer)
        self.assertIsNotNone(err)
        self.assertGreater(err, 0.20)
        self.assertIsNotNone(wall_y)
        self.assertAlmostEqual(wall_y, 160 / 360, delta=0.05)

    def test_detect_black_line_straight_and_diagonal_and_rejects_block_text(self):
        # Horizontal black tape across gray lane
        img = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        img[:, 120:520] = (175, 175, 175)
        cv2.line(img, (120, 0), (120, 359), (0, 220, 220), 8)
        cv2.line(img, (520, 0), (520, 359), (0, 220, 220), 8)
        cv2.line(img, (135, 260), (505, 260), (20, 20, 20), 10)
        seen, by, span = detect_black_line(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
        self.assertTrue(seen)
        self.assertAlmostEqual(by, 260 / 360, delta=0.04)
        self.assertIsNotNone(span)
        # Diagonal black tape (~18 deg) in a curve
        diag = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        diag[:, 100:540] = (175, 175, 175)
        cv2.line(diag, (130, 230), (510, 290), (25, 25, 25), 10)
        seen_d, by_d, _ = detect_black_line(cv2.cvtColor(diag, cv2.COLOR_BGR2HSV))
        self.assertTrue(seen_d)
        self.assertAlmostEqual(by_d, 260 / 360, delta=0.06)
        # Chunky black text block ("终点") must NOT trigger black-line stop
        text = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        text[:, 120:520] = (175, 175, 175)
        cv2.rectangle(text, (250, 220), (390, 290), (20, 20, 20), -1)
        seen_t, _, _ = detect_black_line(cv2.cvtColor(text, cv2.COLOR_BGR2HSV))
        self.assertFalse(seen_t)

    def test_detect_black_line_rejects_bottom_clipped_start_text_and_detects_creased_tape(self):
        # 1) Printed "起" top horizontal stroke sliding near the bottom edge
        # (y ~ 0.895, right-of-center) must NEVER trigger a false black-line stop.
        start_text = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        start_text[:, 120:520] = (175, 175, 175)
        cv2.rectangle(start_text, (344, 314), (444, 330), (20, 20, 20), -1)
        seen_st, _, _ = detect_black_line(cv2.cvtColor(start_text, cv2.COLOR_BGR2HSV))
        self.assertFalse(seen_st)

        # 2) Top stroke of printed text at mid-lower frame with other dark text
        # strokes ~14-20 px (at 320x180 scale -> 28-40 px at 640x360) below it.
        mid_text = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        mid_text[:, 120:520] = (175, 175, 175)
        cv2.rectangle(mid_text, (270, 235), (390, 247), (20, 20, 20), -1)
        cv2.rectangle(mid_text, (285, 276), (375, 294), (20, 20, 20), -1)
        seen_mt, _, _ = detect_black_line(cv2.cvtColor(mid_text, cv2.COLOR_BGR2HSV))
        self.assertFalse(seen_mt)

        # 3) Long slender black stop-line slightly arched over a mat crease
        # (solidity ~0.34 < 0.42) across clean gray road must still be detected.
        creased = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        creased[:, 100:540] = (175, 175, 175)
        pts = []
        for x in range(170, 490, 8):
            frac = (x - 330) / 160.0
            y = int(round(238 + 8.0 * (frac * frac) - 4.0))
            pts.append([x, y])
        cv2.polylines(creased, [np.array(pts, dtype=np.int32)], False, (22, 22, 22), 7)
        seen_c, by_c, _ = detect_black_line(cv2.cvtColor(creased, cv2.COLOR_BGR2HSV))
        self.assertTrue(seen_c)
        self.assertAlmostEqual(by_c, 238 / 360, delta=0.05)

    def test_disconnected_adjacent_lane_tip_rejected_and_glare_t_junction_detected(self):
        # 1) Right-bend scene with an outer blue mat separating the ego lane from
        # an adjacent lane corner at top-left: LaneDetector must NOT emit a false
        # junction_left_tip from the disconnected adjacent lane.
        bend = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        # Ego lane curves to the right on the lower-right side
        ego = np.array([(180, 359), (639, 359), (639, 200), (340, 220), (240, 300)], np.int32)
        cv2.fillPoly(bend, [ego], (175, 175, 175))
        cv2.polylines(bend, [np.array([(180, 359), (240, 300), (340, 220), (639, 200)], np.int32)],
                      False, (0, 220, 220), 8)
        # Adjacent lane corner in upper-left separated by wide blue mat
        adj = np.array([(0, 145), (120, 145), (105, 220), (0, 220)], np.int32)
        cv2.polylines(bend, [adj], False, (0, 220, 220), 6)
        res_bend = LaneDetector(stable_frames=1).analyze(bend, route_policy='straight_left')
        self.assertIsNone(res_bend.junction_left_tip)

        # 2) Wide dead-end T-junction where overhead glare lowers the far blue
        # island saturation to S~90 (< 115) and the far transverse yellow line is thin:
        # analyze_road_topology must still detect forward_connected=False and is_t_junction=True.
        t_glare = np.full((360, 640, 3), (175, 165, 155), np.uint8)  # cool gray track S~30
        # Overhead-glared blue island at y=110..158 (BGR with H~112, S~92, V~145)
        glare_blue_hsv = np.full((48, 640, 3), (112, 92, 145), np.uint8)
        t_glare[110:158, :] = cv2.cvtColor(glare_blue_hsv, cv2.COLOR_HSV2BGR)
        # White room wall above mat y=0..110
        t_glare[:110, :] = (205, 205, 205)
        # Thin 3 px transverse yellow line at y=157..160
        t_glare[157:160, :] = (0, 215, 215)
        # Left & right lower blue islands forming the stem of the T
        t_glare[225:, :150] = (180, 50, 10)
        t_glare[225:, 490:] = (180, 50, 10)
        cv2.line(t_glare, (0, 225), (150, 225), (0, 220, 220), 6)
        cv2.line(t_glare, (150, 225), (150, 359), (0, 220, 220), 6)
        cv2.line(t_glare, (490, 225), (639, 225), (0, 220, 220), 6)
        cv2.line(t_glare, (490, 225), (490, 359), (0, 220, 220), 6)
        topo = analyze_road_topology(cv2.cvtColor(t_glare, cv2.COLOR_BGR2HSV))
        self.assertFalse(topo.forward_connected)
        self.assertTrue(topo.is_t_junction)
        res_t = LaneDetector(stable_frames=1).analyze(t_glare, route_policy='straight_left')
        self.assertFalse(res_t.forward_open)
        self.assertEqual(res_t.corner_hint, -1)


if __name__ == '__main__':
    unittest.main()
