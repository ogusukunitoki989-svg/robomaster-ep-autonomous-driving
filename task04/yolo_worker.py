"""Standalone YOLO inference worker communicating over a clean binary pipe.

Designed to run under a Python interpreter that has ``torch`` + ``ultralytics``
(e.g. a CUDA-enabled environment) while the main robot control process stays in
the lightweight RoboMaster SDK environment.

Protocol (big-endian uint32 length prefix + payload on duplicated stdout fd):
  Startup -> Worker sends 1 JSON message:
    {"ok": true, "device": "...", "task": "...", "names": {...}, "warmup_ms": ...}
  Request <- Parent sends:
    uint32(len) + encoded image bytes (JPEG/PNG); len == 0 requests clean exit.
  Reply   -> Worker sends 1 JSON message:
    {"ok": true, "ms": 17.2, "dets": [{cls_id, label, conf, cx, cy, bbox, mask_used}]}
"""
import argparse
import json
import os
import struct
import sys
import time


def _read_exact(stream, size):
    chunks = []
    remaining = size
    while remaining > 0:
        data = stream.read(remaining)
        if not data:
            return None
        chunks.append(data)
        remaining -= len(data)
    return b''.join(chunks)


def _send_json(proto_out, payload):
    raw = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    proto_out.write(struct.pack('>I', len(raw)))
    proto_out.write(raw)
    proto_out.flush()


def _extract_detections(res, names, width, height):
    """Extract normalized detections; prefer segmentation mask centroid when present."""
    import cv2
    import numpy as np

    dets = []
    boxes = getattr(res, 'boxes', None)
    if boxes is None or len(boxes) == 0:
        return dets

    masks = getattr(res, 'masks', None)
    mask_polys = getattr(masks, 'xy', None) if masks is not None else None
    inv_w = 1.0 / max(1.0, float(width))
    inv_h = 1.0 / max(1.0, float(height))

    for idx, box in enumerate(boxes):
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        x0, y0, x1, y1 = [float(v) for v in box.xyxy[0].tolist()]
        cx = 0.5 * (x0 + x1) * inv_w
        cy = 0.5 * (y0 + y1) * inv_h
        mask_used = False

        if mask_polys is not None and idx < len(mask_polys):
            poly = mask_polys[idx]
            if poly is not None and len(poly) >= 3:
                moments = cv2.moments(poly.astype(np.float32))
                if moments['m00'] > 10.0:
                    mcx = (moments['m10'] / moments['m00']) * inv_w
                    mcy = (moments['m01'] / moments['m00']) * inv_h
                    # Guard against degenerate mask polygons outside the box.
                    if x0 * inv_w <= mcx <= x1 * inv_w and y0 * inv_h <= mcy <= y1 * inv_h:
                        cx, cy = mcx, mcy
                        mask_used = True

        if isinstance(names, dict):
            label = str(names.get(cls_id, cls_id))
        elif isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
            label = str(names[cls_id])
        else:
            label = str(cls_id)

        dets.append({
            'cls_id': cls_id,
            'label': label,
            'conf': round(conf, 4),
            'cx': max(0.0, min(1.0, float(cx))),
            'cy': max(0.0, min(1.0, float(cy))),
            'bbox': [
                max(0.0, min(1.0, x0 * inv_w)),
                max(0.0, min(1.0, y0 * inv_h)),
                max(0.0, min(1.0, x1 * inv_w)),
                max(0.0, min(1.0, y1 * inv_h)),
            ],
            'mask_used': mask_used,
        })
    return dets


def _box_iou_norm(a, b):
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = aa + ab - inter
    return inter / denom if denom > 1e-9 else 0.0


def _merge_crop_detections(full_dets, crop_dets):
    """Merge HD center-crop detections into full-frame detections, keeping higher conf."""
    merged = list(full_dets)
    for cd in crop_dets:
        replaced = False
        for i, fd in enumerate(merged):
            if _box_iou_norm(cd['bbox'], fd['bbox']) >= 0.30:
                if cd['conf'] > fd['conf']:
                    merged[i] = cd
                replaced = True
                break
        if not replaced:
            merged.append(cd)
    return merged


def _predict_with_hd_crop(model, frame, names, device, conf, imgsz):
    """Run full-frame inference; if no strong target (>=0.65), run 2x HD center crop.

    Distant targets (e.g. station #1 at ~1.4 m) shrink to ~45px after full-frame
    640px downscale, causing low confidence or dropouts. Cropping the central
    target zone from the native 1280x720 frame restores ~2x pixel detail (~20ms
    on RTX 5060) and raises distant target confidence from ~0.35 to >0.90.
    """
    h, w = frame.shape[:2]
    res = model.predict(
        frame, device=device, conf=conf, imgsz=imgsz, verbose=False,
    )[0]
    dets = _extract_detections(res, names, w, h)
    best_conf = max((d['conf'] for d in dets), default=0.0)
    if w >= 800 and best_conf < 0.65:
        x0, x1 = int(w * 0.18), int(w * 0.82)
        y0, y1 = int(h * 0.12), int(h * 0.80)
        cw, ch = x1 - x0, y1 - y0
        if cw >= 320 and ch >= 200:
            crop = frame[y0:y1, x0:x1]
            res_c = model.predict(
                crop, device=device, conf=conf, imgsz=imgsz, verbose=False,
            )[0]
            raw_crop = _extract_detections(res_c, names, cw, ch)
            mapped = []
            for d in raw_crop:
                bx0, by0, bx1, by1 = d['bbox']
                mapped.append({
                    'cls_id': d['cls_id'],
                    'label': d['label'],
                    'conf': d['conf'],
                    'cx': max(0.0, min(1.0, (x0 + d['cx'] * cw) / float(w))),
                    'cy': max(0.0, min(1.0, (y0 + d['cy'] * ch) / float(h))),
                    'bbox': [
                        max(0.0, min(1.0, (x0 + bx0 * cw) / float(w))),
                        max(0.0, min(1.0, (y0 + by0 * ch) / float(h))),
                        max(0.0, min(1.0, (x0 + bx1 * cw) / float(w))),
                        max(0.0, min(1.0, (y0 + by1 * ch) / float(h))),
                    ],
                    'mask_used': d['mask_used'],
                })
            dets = _merge_crop_detections(dets, mapped)
    return dets


def main():
    # Dedicate the original stdout fd exclusively to binary protocol packets;
    # redirect Python stdout -> stderr so Ultralytics/PyTorch logs never corrupt
    # the binary framing.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, 'wb', buffering=0)
    proto_in = sys.stdin.buffer
    sys.stdout = sys.stderr

    parser = argparse.ArgumentParser(description='YOLO target inference worker')
    parser.add_argument('--model', required=True, help='Path to YOLO .pt model')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda:0, ...')
    parser.add_argument('--conf', type=float, default=0.35, help='Min confidence')
    parser.add_argument('--imgsz', type=int, default=640, help='Inference image size')
    args = parser.parse_args()

    try:
        t0 = time.perf_counter()
        import cv2
        import numpy as np
        import torch
        from ultralytics import YOLO

        device = args.device
        if device == 'auto':
            device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

        model = YOLO(args.model)
        names = getattr(model, 'names', {}) or {}
        task = str(getattr(model, 'task', 'detect'))

        # Warm up twice so CUDA kernels and allocator are ready before driving.
        dummy = np.zeros((360, 640, 3), dtype=np.uint8)
        for _ in range(2):
            model.predict(dummy, device=device, conf=args.conf,
                          imgsz=args.imgsz, verbose=False)
        if str(device).startswith('cuda') and torch.cuda.is_available():
            torch.cuda.synchronize()
        warmup_ms = (time.perf_counter() - t0) * 1000.0

        norm_names = (
            {str(k): str(v) for k, v in names.items()}
            if isinstance(names, dict)
            else {str(i): str(v) for i, v in enumerate(names)}
        )
        _send_json(proto_out, {
            'ok': True,
            'device': str(device),
            'task': task,
            'names': norm_names,
            'warmup_ms': round(warmup_ms, 1),
        })
    except Exception as exc:
        _send_json(proto_out, {
            'ok': False,
            'error': '{}: {}'.format(type(exc).__name__, exc),
        })
        return 1

    try:
        while True:
            hdr = _read_exact(proto_in, 4)
            if hdr is None:
                break
            (payload_len,) = struct.unpack('>I', hdr)
            if payload_len == 0:
                break
            payload = _read_exact(proto_in, payload_len)
            if payload is None:
                break

            t_start = time.perf_counter()
            buf = np.frombuffer(payload, dtype=np.uint8)
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if frame is None:
                _send_json(proto_out, {'ok': False, 'error': 'imdecode failed', 'dets': []})
                continue

            dets = _predict_with_hd_crop(
                model, frame, names, device, args.conf, args.imgsz)
            if str(device).startswith('cuda') and torch.cuda.is_available():
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t_start) * 1000.0
            _send_json(proto_out, {
                'ok': True,
                'ms': round(ms, 1),
                'dets': dets,
            })
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        try:
            _send_json(proto_out, {
                'ok': False,
                'error': '{}: {}'.format(type(exc).__name__, exc),
                'dets': [],
            })
        except Exception:
            pass
        return 1
    finally:
        try:
            proto_out.close()
        except Exception:
            pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
