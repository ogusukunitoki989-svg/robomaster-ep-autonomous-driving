"""Offline visual check for task04 lane detection on images or recorded video.

This tool never connects to the robot. It writes an annotated image/video and
a CSV summary so large-bend detections can be inspected frame by frame.
"""
import argparse
import csv
from pathlib import Path
import sys

import cv2

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / 'task04'))
from lane_follow_vision import LaneDetector  # noqa: E402
from curve_tracking import CurveTracker  # noqa: E402


def summary_row(index, result, tracker, now):
    pose = (-16., 0., -16., 0.)
    odometry = (0., 0., 0.)
    bend_candidate = tracker.image_bend_candidate(result)
    command = tracker.observe(result, pose, odometry, now)
    single_boundary_curve = result.reason.startswith('single-boundary curve:')
    dense_boundary_curve = result.reason.startswith('dense-boundary curve:')
    try:
        curve_sample_rows = (int(result.reason.split(':', 1)[1].split('/', 1)[0])
                             if single_boundary_curve else 0)
    except (IndexError, ValueError):
        curve_sample_rows = 0
    resolved_junction_curve = (
        (single_boundary_curve or dense_boundary_curve) and
        result.route != 'normal')
    return (index, result.valid, result.reason, result.confidence,
            result.error, result.centers, result.boundary_bend,
            result.boundary_bend_strength, result.far_scan_adaptive,
            result.sharp_turn, result.junction, single_boundary_curve,
            result.search_hint, curve_sample_rows, resolved_junction_curve,
            result.straight_boundary_confidence,
            result.straight_boundary_side,
            bend_candidate, command is not None,
            command.turn(.1) if command is not None else '',
            command.speed_limit if command is not None else '',
            tracker.target_pixel if tracker.target_pixel is not None else '',
            tracker.status, dense_boundary_curve,
            len(getattr(result, 'path_points', ())),
            getattr(result, 'route', ''),
            getattr(result, 'junction_left_tip', None) or '',
            bool(getattr(result, 'front_blocked', False)),
            getattr(result, 'corner_hint', 0),
            bool(getattr(result, 'forward_open', False)))


def _annotate(result, tracker):
    annotated = result.overlay.copy()
    if tracker.target_pixel is not None:
        tx, ty = tracker.target_pixel
        cv2.drawMarker(annotated,
                       (round(tx*annotated.shape[1]),
                        round(ty*annotated.shape[0])),
                       (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
    tip = getattr(result, 'junction_left_tip', None)
    if tip is not None:
        px, py = round(tip[0]*annotated.shape[1]), round(tip[1]*annotated.shape[0])
        cv2.circle(annotated, (px, py), 8, (255, 255, 0), 2)
        cv2.putText(annotated, 'L-TIP', (px+10, max(16, py-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 0), 1)
    return annotated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='path to an image or video')
    parser.add_argument('--output', help='annotated output path; defaults beside input')
    parser.add_argument('--route-policy', choices=('start_left', 'straight_left', 'finish_right'),
                        default='straight_left')
    parser.add_argument('--max-frames', type=int, default=0,
                        help='optional video frame limit; 0 means all frames')
    args = parser.parse_args()

    source = Path(args.input).expanduser().resolve()
    if not source.is_file():
        parser.error('input file does not exist: {}'.format(source))
    output = (Path(args.output).expanduser().resolve() if args.output else
              source.with_name(source.stem + '_large_bend_check' + source.suffix))
    report = output.with_suffix('.csv')
    detector = LaneDetector()
    tracker = CurveTracker('image')
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    rows = []

    if image is not None:
        result = detector.analyze(image, args.route_policy)
        rows.append(summary_row(0, result, tracker, 0.))
        cv2.imwrite(str(output), _annotate(result, tracker))
        count = 1
    else:
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            parser.error('input is neither a readable image nor video: {}'.format(source))
        fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                 fps, (width, height))
        if not writer.isOpened():
            capture.release()
            parser.error('cannot create output video: {}'.format(output))
        count = 0
        try:
            while args.max_frames <= 0 or count < args.max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                result = detector.analyze(frame, args.route_policy)
                now = count/max(fps, 1.)
                rows.append(summary_row(count, result, tracker, now))
                writer.write(_annotate(result, tracker))
                count += 1
        finally:
            capture.release()
            writer.release()

    with report.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(('frame', 'valid', 'reason', 'confidence', 'error', 'centers',
                         'boundary_bend', 'boundary_bend_strength',
                         'adaptive_far_scan', 'sharp_turn', 'junction',
                         'single_boundary_curve', 'search_hint',
                         'single_boundary_sample_rows',
                         'resolved_junction_curve',
                         'straight_boundary_confidence',
                         'straight_boundary_side', 'image_bend_candidate',
                         'curve_command_available', 'turn_command_deg_s',
                         'speed_limit_mps', 'target_pixel', 'tracker_status',
                         'dense_boundary_curve', 'dense_path_samples',
                         'route', 'junction_left_tip', 'front_blocked',
                         'corner_hint', 'forward_open'))
        writer.writerows(rows)
    print('frames: {}'.format(count))
    print('annotated: {}'.format(output))
    print('summary: {}'.format(report))
    if rows:
        print('single-boundary estimate frames: {}'.format(
            sum(str(row[2]).startswith('single-boundary estimate:') for row in rows)))
        print('dense boundary turn candidates: {}'.format(
            sum(row[6] in (-1, 1) and row[7] >= .55 and not row[10]
                for row in rows)))
        print('single-boundary curve frames: {}'.format(
            sum(bool(row[11]) for row in rows)))
        print('single-boundary search hints: {}'.format(
            sum(row[12] in (-1, 1) for row in rows)))
        print('resolved junction curve frames: {}'.format(
            sum(bool(row[14]) for row in rows)))
        print('straight-edge recovery candidates: {}'.format(
            sum(row[15] >= .72 for row in rows)))
        print('large-bend candidates accepted by controller: {}'.format(
            sum(bool(row[17]) for row in rows)))
        print('frames with a curve command: {}'.format(
            sum(bool(row[18]) for row in rows)))
        print('dense two-boundary paths: {}'.format(
            sum(bool(row[23]) for row in rows)))
        print('junction left-tip frames: {}'.format(
            sum(bool(row[26]) for row in rows)))
        print('front-blocked frames: {}'.format(
            sum(bool(row[27]) for row in rows)))


if __name__ == '__main__':
    main()
