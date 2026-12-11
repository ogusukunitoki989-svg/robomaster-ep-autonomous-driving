"""Black-line target recognition, 3-of-5 optimal selection, gimbal lock, and IR firing.

Architecture:
1. ``YoloTargetDetector`` loads ``task04/models/best.pt`` (YOLOv8s-seg).
   - Uses in-process ``ultralytics`` when the current Python has working
     ``torch`` + ``ultralytics``.
   - Otherwise automatically launches ``task04/yolo_worker.py`` under an
     available local YOLO Python (preferring CUDA-enabled ``torch50``, falling
     back to ``race3d`` / ``C:\\yolo\\python.exe``) over a clean binary pipe.
2. ``AsyncTargetDetector`` runs inference on a background thread (always
   processing only the newest frame) so the main chassis/gimbal control loop
   never blocks or triggers ``FEEDBACK LOST``.
3. ``TargetEngageController`` plugs into ``ContinuousFollower.black_line_action``:
   SETTLE -> SEARCH_TARGET -> IDENTIFY -> (LOCK_TARGET -> FIRE | SKIP_HOLD) -> DONE
   After returning ``done=True``, ``ContinuousFollower`` automatically realigns
   the gimbal back to driving pitch via ``ALIGN_VIEW`` and resumes ``FOLLOW``.
"""
import importlib.util
import json
import os
import struct
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

DEFAULT_TARGET_MODEL = Path(__file__).resolve().parent / 'models' / 'best.pt'
WORKER_SCRIPT = Path(__file__).resolve().parent / 'yolo_worker.py'

# Canonical competition target labels (matching best.pt model.names).
TARGET_CN_NAMES: Dict[str, str] = {
    'tent': '帐篷',
    'castle': '地堡',
    'bridge': '桥梁',
    'armored vehicle': '装甲车',
    'tank': '坦克',
}

_LABEL_ALIASES: Dict[str, str] = {
    'tent': 'tent',
    '帐篷': 'tent',
    'castle': 'castle',
    'bunker': 'castle',
    '地堡': 'castle',
    'bridge': 'bridge',
    '桥梁': 'bridge',
    'armored vehicle': 'armored vehicle',
    'armored_vehicle': 'armored vehicle',
    'armored_car': 'armored vehicle',
    'armored car': 'armored vehicle',
    '装甲车': 'armored vehicle',
    'tank': 'tank',
    '坦克': 'tank',
}

# Official competition target weights (select top 3 of 5 targets to fire).
# Keeps legacy aliases ('bunker', 'armored_car') for backwards compatibility.
TARGET_WEIGHTS: Dict[str, int] = {
    'tent': 1,             # 帐篷
    'castle': 2,           # 地堡 (best.pt label)
    'bunker': 2,           # 地堡 (legacy alias)
    'bridge': 3,           # 桥梁
    'armored vehicle': 4,  # 装甲车 (best.pt label)
    'armored_car': 4,      # 装甲车 (legacy alias)
    'tank': 5,             # 坦克
}


def normalize_target_label(label: Optional[str]) -> str:
    """Normalize raw model/alias labels to canonical best.pt class names."""
    if not label:
        return ''
    key = ' '.join(str(label).strip().lower().split())
    return _LABEL_ALIASES.get(key, key)


def target_weight(label: Optional[str]) -> int:
    """Return official score weight (1..5), or 0 for unknown labels."""
    canonical = normalize_target_label(label)
    return TARGET_WEIGHTS.get(canonical, TARGET_WEIGHTS.get(str(label or '').strip().lower(), 0))


def target_cn_name(label: Optional[str]) -> str:
    """Return Chinese display name for a target label."""
    canonical = normalize_target_label(label)
    return TARGET_CN_NAMES.get(canonical, canonical or '未知')


def should_fire_target(
    label: str,
    stop_index: int,
    total_stops: int = 5,
    shots_fired: int = 0,
    max_shots: int = 3,
    fired_labels: Optional[Sequence[str]] = None,
) -> bool:
    """Strict top-3 selection across the 5 unique competition targets.

    The 5 targets have fixed unique weights {tent:1, castle:2, bridge:3,
    armored vehicle:4, tank:5}. Every station is stopped and identified first;
    ONLY the three highest-score target classes (weight >= 3: bridge/3,
    armored vehicle/4, tank/5) are approved for firing, and each class is fired
    at most once. Low-weight targets (tent/1, castle/2) are NEVER force-fired
    even if an earlier station was missed or miscounted.
    """
    remaining_shots = max_shots - shots_fired
    if remaining_shots <= 0:
        return False
    canonical = normalize_target_label(label)
    weight = target_weight(canonical)
    if weight < 3:
        return False
    if fired_labels:
        fired_norm = {normalize_target_label(x) for x in fired_labels}
        if canonical and canonical in fired_norm:
            return False
    return True


@dataclass(frozen=True)
class TargetDetection:
    """Normalized target detection in the current camera frame."""
    found: bool = False
    label: str = ''
    confidence: float = 0.0
    cx: float = 0.5          # normalized horizontal center in [0, 1]
    cy: float = 0.5          # normalized vertical center in [0, 1]
    bbox: Optional[Tuple[float, float, float, float]] = None  # (x0, y0, x1, y1)
    frame_id: int = 0
    inference_ms: float = 0.0
    mask_used: bool = False
    candidates: Tuple['TargetDetection', ...] = ()


class BaseTargetDetector:
    """Abstract interface for target detectors."""

    ready: bool = False
    backend_info: str = 'base'

    def detect(self, frame) -> TargetDetection:
        raise NotImplementedError

    def close(self) -> None:
        return None


class StubTargetDetector(BaseTargetDetector):
    """Fallback placeholder used when no target model is loaded."""

    ready: bool = False
    backend_info: str = 'stub'

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path

    def detect(self, frame) -> TargetDetection:
        return TargetDetection(found=False)


def _has_inprocess_yolo() -> bool:
    """Return True if the current interpreter has usable torch + ultralytics."""
    try:
        if importlib.util.find_spec('ultralytics') is None:
            return False
        import torch  # noqa: F401
        if not hasattr(torch, 'load') or not hasattr(torch, 'cuda'):
            return False
        return True
    except Exception:
        return False


def _probe_python_has_yolo(py_path: Path) -> bool:
    """Quick filesystem check for torch + ultralytics inside a Python env."""
    if not py_path.is_file():
        return False
    sp = py_path.parent / 'Lib' / 'site-packages'
    return (sp / 'torch' / '__init__.py').is_file() and (
        sp / 'ultralytics' / '__init__.py'
    ).is_file()


def discover_yolo_python(explicit: Optional[str] = None) -> Optional[Path]:
    """Find a local Python interpreter capable of running Ultralytics YOLO.

    Prefers CUDA-capable environments (e.g. ``torch50``) over CPU-only ones.
    """
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_py = os.environ.get('EP_YOLO_PYTHON')
    if env_py:
        candidates.append(Path(env_py))

    # Look in sibling conda environments relative to current executable first.
    exe_path = Path(sys.executable).resolve()
    envs_roots = []
    for parent in exe_path.parents:
        if parent.name.lower() == 'envs':
            envs_roots.append(parent)
            break
    default_conda_envs = Path(r'D:\users\anaconda3\envs')
    if default_conda_envs.is_dir() and default_conda_envs not in envs_roots:
        envs_roots.append(default_conda_envs)

    preferred_names = ('torch50', 'yolo', 'race3d')
    for root in envs_roots:
        for name in preferred_names:
            candidates.append(root / name / 'python.exe')
        try:
            for child in sorted(root.iterdir()):
                if child.is_dir() and child.name not in preferred_names:
                    candidates.append(child / 'python.exe')
        except OSError:
            pass

    candidates.append(Path(r'C:\yolo\python.exe'))

    seen = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if _probe_python_has_yolo(resolved):
            return resolved
    return None


def _select_best_detection(
    dets: Sequence[dict],
    min_conf: float = 0.40,
    min_area: float = 0.0020,
    frame_id: int = 0,
    inference_ms: float = 0.0,
) -> TargetDetection:
    """Pick the primary competition target while retaining all valid candidates.

    Strongly favors larger (closer) foreground targets over distant background
    target boards visible across the arena, and attaches all valid candidates so
    ``TargetEngageController`` can maintain a spatial lock on the same physical
    target even when two boards are simultaneously in view.
    """
    scored = []
    for d in dets:
        conf = float(d.get('conf', 0.0))
        if conf < min_conf:
            continue
        label = normalize_target_label(d.get('label', ''))
        if target_weight(label) <= 0:
            continue
        bbox = d.get('bbox')
        if not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in bbox)
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        if area < min_area:
            continue
        cx = float(d.get('cx', 0.5 * (x0 + x1)))
        cy = float(d.get('cy', 0.5 * (y0 + y1)))
        center_bonus = max(0.35, 1.0 - 0.55 * abs(cx - 0.5))
        score = (area ** 1.35) * (0.45 + 0.55 * conf) * center_bonus
        cand = TargetDetection(
            found=True,
            label=label,
            confidence=conf,
            cx=cx,
            cy=cy,
            bbox=(x0, y0, x1, y1),
            frame_id=frame_id,
            inference_ms=inference_ms,
            mask_used=bool(d.get('mask_used', False)),
        )
        scored.append((score, cand))

    if not scored:
        return TargetDetection(found=False, frame_id=frame_id, inference_ms=inference_ms)
    scored.sort(key=lambda item: item[0], reverse=True)
    all_cands = tuple(c for _, c in scored)
    top = all_cands[0]
    return TargetDetection(
        found=True,
        label=top.label,
        confidence=top.confidence,
        cx=top.cx,
        cy=top.cy,
        bbox=top.bbox,
        frame_id=frame_id,
        inference_ms=inference_ms,
        mask_used=top.mask_used,
        candidates=all_cands,
    )


def _read_exact(stream, size: int) -> Optional[bytes]:
    chunks = []
    remaining = size
    while remaining > 0:
        data = stream.read(remaining)
        if not data:
            return None
        chunks.append(data)
        remaining -= len(data)
    return b''.join(chunks)


class YoloTargetDetector(BaseTargetDetector):
    """Competition target detector supporting in-process YOLO or GPU subprocess worker."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = 'auto',
        conf: float = 0.45,
        imgsz: int = 640,
        python_exe: Optional[str] = None,
        jpeg_quality: int = 90,
        startup_timeout_s: float = 45.0,
    ):
        self.model_path = Path(model_path) if model_path else DEFAULT_TARGET_MODEL
        self.device = str(device)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.python_exe = python_exe
        self.jpeg_quality = int(jpeg_quality)
        self.startup_timeout_s = float(startup_timeout_s)

        self.ready = False
        self.backend_info = 'uninitialized'
        self.model_names: Dict[str, str] = {}
        self.warmup_ms: float = 0.0
        self._lock = threading.Lock()
        self._model = None
        self._inproc_device = 'cpu'
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_lines: deque = deque(maxlen=40)
        self._stderr_thread: Optional[threading.Thread] = None

        if not self.model_path.is_file():
            raise FileNotFoundError('未找到标靶模型文件: {}'.format(self.model_path))

        if python_exe is None and _has_inprocess_yolo():
            self._init_inprocess()
        else:
            worker_py = discover_yolo_python(python_exe)
            if worker_py is None:
                raise RuntimeError(
                    '当前 Python 无法加载 PyTorch/Ultralytics，且未找到可用的 YOLO 环境；'
                    '请通过 --yolo-python 指定包含 torch+ultralytics 的 python.exe'
                )
            self._init_subprocess(worker_py)

    def _init_inprocess(self) -> None:
        import numpy as np
        import torch
        from ultralytics import YOLO

        t0 = time.perf_counter()
        device = self.device
        if device == 'auto':
            device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self._inproc_device = device
        self._model = YOLO(str(self.model_path))
        names = getattr(self._model, 'names', {}) or {}
        self.model_names = (
            {str(k): str(v) for k, v in names.items()}
            if isinstance(names, dict)
            else {str(i): str(v) for i, v in enumerate(names)}
        )
        dummy = np.zeros((360, 640, 3), dtype=np.uint8)
        for _ in range(2):
            self._model.predict(
                dummy, device=self._inproc_device,
                conf=max(0.25, self.conf * 0.8), imgsz=self.imgsz, verbose=False,
            )
        if str(self._inproc_device).startswith('cuda') and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.warmup_ms = (time.perf_counter() - t0) * 1000.0
        self.backend_info = 'in-process ({})'.format(self._inproc_device)
        self.ready = True

    def _drain_stderr(self, stream) -> None:
        try:
            for raw in iter(stream.readline, b''):
                line = raw.decode('utf-8', errors='replace').rstrip()
                if line:
                    self._stderr_lines.append(line)
        except Exception:
            pass

    def _init_subprocess(self, worker_py: Path) -> None:
        if not WORKER_SCRIPT.is_file():
            raise FileNotFoundError('未找到推理子进程脚本: {}'.format(WORKER_SCRIPT))

        cmd = [
            str(worker_py), '-X', 'utf8', str(WORKER_SCRIPT),
            '--model', str(self.model_path),
            '--device', self.device,
            '--conf', str(max(0.25, self.conf * 0.8)),
            '--imgsz', str(self.imgsz),
        ]
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=creationflags,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(self._proc.stderr,),
            name='yolo-worker-stderr', daemon=True,
        )
        self._stderr_thread.start()

        # Read startup handshake packet with timeout protection.
        result_box: Dict[str, object] = {}

        def _read_handshake():
            try:
                hdr = _read_exact(self._proc.stdout, 4)
                if hdr is None:
                    result_box['error'] = 'worker exited before handshake'
                    return
                (length,) = struct.unpack('>I', hdr)
                payload = _read_exact(self._proc.stdout, length)
                if payload is None:
                    result_box['error'] = 'truncated handshake packet'
                    return
                result_box['data'] = json.loads(payload.decode('utf-8'))
            except Exception as exc:
                result_box['error'] = '{}: {}'.format(type(exc).__name__, exc)

        reader = threading.Thread(target=_read_handshake, daemon=True)
        reader.start()
        reader.join(timeout=self.startup_timeout_s)
        if reader.is_alive():
            self.close()
            raise TimeoutError(
                'YOLO 推理子进程启动超时 ({:.0f}s): {}'.format(
                    self.startup_timeout_s, ' | '.join(list(self._stderr_lines)[-4:]))
            )
        if 'error' in result_box:
            self.close()
            raise RuntimeError(
                'YOLO 推理子进程启动失败 ({}): {}'.format(
                    result_box['error'], ' | '.join(list(self._stderr_lines)[-4:]))
            )
        info = result_box.get('data') or {}
        if not info.get('ok'):
            self.close()
            raise RuntimeError('YOLO 模型加载失败: {}'.format(info.get('error', 'unknown')))

        self.model_names = info.get('names') or {}
        self.warmup_ms = float(info.get('warmup_ms', 0.0))
        self.backend_info = 'subprocess {} ({}, {})'.format(
            worker_py.parent.name, info.get('device', self.device), info.get('task', 'yolo'))
        self.ready = True

    def detect(self, frame, frame_id: int = 0) -> TargetDetection:
        if not self.ready or frame is None:
            return TargetDetection(found=False, frame_id=frame_id)
        with self._lock:
            if self._model is not None:
                return self._detect_inprocess(frame, frame_id)
            return self._detect_subprocess(frame, frame_id)

    def _detect_inprocess(self, frame, frame_id: int) -> TargetDetection:
        import torch
        from yolo_worker import _predict_with_hd_crop

        t0 = time.perf_counter()
        names = getattr(self._model, 'names', {}) or {}
        dets = _predict_with_hd_crop(
            self._model, frame, names, self._inproc_device,
            max(0.25, self.conf * 0.8), self.imgsz,
        )
        if str(self._inproc_device).startswith('cuda') and torch.cuda.is_available():
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return _select_best_detection(
            dets, min_conf=self.conf, frame_id=frame_id, inference_ms=ms)

    def _detect_subprocess(self, frame, frame_id: int) -> TargetDetection:
        import cv2

        proc = self._proc
        if proc is None or proc.poll() is not None:
            self.ready = False
            return TargetDetection(found=False, frame_id=frame_id)
        ok, encoded = cv2.imencode(
            '.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return TargetDetection(found=False, frame_id=frame_id)
        raw = encoded.tobytes()
        try:
            proc.stdin.write(struct.pack('>I', len(raw)))
            proc.stdin.write(raw)
            proc.stdin.flush()
            hdr = _read_exact(proc.stdout, 4)
            if hdr is None:
                self.ready = False
                return TargetDetection(found=False, frame_id=frame_id)
            (resp_len,) = struct.unpack('>I', hdr)
            payload = _read_exact(proc.stdout, resp_len)
            if payload is None:
                self.ready = False
                return TargetDetection(found=False, frame_id=frame_id)
            reply = json.loads(payload.decode('utf-8'))
        except Exception:
            self.ready = False
            return TargetDetection(found=False, frame_id=frame_id)

        if not reply.get('ok'):
            return TargetDetection(found=False, frame_id=frame_id)
        return _select_best_detection(
            reply.get('dets') or (),
            min_conf=self.conf,
            frame_id=frame_id,
            inference_ms=float(reply.get('ms', 0.0)),
        )

    def close(self) -> None:
        self.ready = False
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(struct.pack('>I', 0))
                    proc.stdin.flush()
                    proc.stdin.close()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass


class AsyncTargetDetector(BaseTargetDetector):
    """Non-blocking background wrapper around any ``BaseTargetDetector``.

    Drops stale intermediate frames so the control loop always gets the newest
    inference result in O(1) time without blocking robot telemetry/commands.
    """

    def __init__(self, detector: BaseTargetDetector):
        self._detector = detector
        self.ready = bool(getattr(detector, 'ready', False))
        self.backend_info = getattr(detector, 'backend_info', 'async')
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = threading.Event()
        self._pending_frame = None
        self._pending_id = 0
        self._latest = TargetDetection()
        self._latest_time = 0.0
        self.error = None
        self._thread = threading.Thread(
            target=self._run, name='target-infer', daemon=True)
        self._thread.start()

    @property
    def model_names(self):
        return getattr(self._detector, 'model_names', {})

    @property
    def warmup_ms(self):
        return getattr(self._detector, 'warmup_ms', 0.0)

    def submit(self, frame, frame_id: int) -> None:
        if frame is None or self._stop.is_set():
            return
        with self._lock:
            self._pending_frame = frame
            self._pending_id = int(frame_id)
        self._event.set()

    def clear(self) -> None:
        with self._lock:
            self._pending_frame = None
            self._latest = TargetDetection()
            self._latest_time = 0.0

    def latest(self) -> Tuple[TargetDetection, float]:
        with self._lock:
            self.ready = bool(getattr(self._detector, 'ready', False))
            return self._latest, self._latest_time

    def detect(self, frame) -> TargetDetection:
        return self._detector.detect(frame)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                self._event.wait(timeout=0.1)
                self._event.clear()
                while not self._stop.is_set():
                    with self._lock:
                        frame = self._pending_frame
                        frame_id = self._pending_id
                        self._pending_frame = None
                    if frame is None:
                        break
                    if isinstance(self._detector, YoloTargetDetector):
                        det = self._detector.detect(frame, frame_id=frame_id)
                    else:
                        raw = self._detector.detect(frame)
                        det = TargetDetection(
                            found=raw.found,
                            label=raw.label,
                            confidence=raw.confidence,
                            cx=raw.cx,
                            cy=raw.cy,
                            bbox=raw.bbox,
                            frame_id=frame_id,
                            inference_ms=getattr(raw, 'inference_ms', 0.0),
                            mask_used=getattr(raw, 'mask_used', False),
                            candidates=getattr(raw, 'candidates', ()),
                        )
                    now = time.monotonic()
                    with self._lock:
                        self._latest = det
                        self._latest_time = now
                        self.ready = bool(getattr(self._detector, 'ready', False))
        except Exception as exc:
            self.error = exc
            self.ready = False

    def close(self) -> None:
        self._stop.set()
        self._event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._detector.close()


def _clip(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _bbox_area(bbox: Optional[Tuple[float, float, float, float]]) -> float:
    if bbox is None or len(bbox) != 4:
        return 0.0
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _bbox_iou(a: Optional[Tuple[float, float, float, float]],
              b: Optional[Tuple[float, float, float, float]]) -> float:
    if a is None or b is None:
        return 1.0
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-9 else 0.0


class TargetEngageController:
    """Callable ``black_line_action`` hook for ``ContinuousFollower``.

    Lifecycle inside ``BLACK_LINE_STOP`` (chassis stays strictly at (0, 0, 0)):
      SETTLE -> SEARCH_TARGET -> IDENTIFY -> (LOCK_TARGET -> FIRE | SKIP_HOLD) -> DONE
      (caller auto-realigns gimbal via ALIGN_VIEW and resumes FOLLOW)

    If ``detector`` is not ready (e.g. ``StubTargetDetector``), falls back
    gracefully to holding stationary for ``fallback_hold_s`` seconds.
    """

    def __init__(
        self,
        detector: Optional[BaseTargetDetector] = None,
        fire_fn: Optional[Callable[[], object]] = None,
        scan_waypoints: Sequence[Tuple[float, float]] = (
            (-2.0, 0.0), (-2.0, -18.0), (-2.0, 18.0), (-2.0, -35.0), (-2.0, 35.0),
        ),
        fallback_hold_s: float = 3.0,
        timeout_s: float = 12.0,
        settle_min_s: float = 0.35,
        settle_max_s: float = 1.00,
        identify_frames: int = 3,
        lock_tolerance: Optional[float] = None,
        aim_tolerance_px: float = 12.0,
        aim_offset_x_px: float = 0.0,
        aim_offset_y_px: float = 0.0,
        lock_frames: int = 5,
        lock_hold_s: float = 0.45,
        lock_fallback_s: float = 4.2,
        pre_fire_settle_s: float = 0.12,
        fire_settle_s: float = 0.60,
        skip_hold_s: float = 0.45,
        total_stops: int = 5,
        max_shots: int = 3,
        dry_fire: bool = False,
        announce_fn: Optional[Callable[[str], None]] = None,
    ):
        self.detector = detector if detector is not None else StubTargetDetector()
        self.fire_fn = fire_fn
        self.scan_waypoints = tuple(scan_waypoints)
        self.fallback_hold_s = max(0.0, float(fallback_hold_s))
        self.timeout_s = max(2.0, float(timeout_s))
        self.settle_min_s = max(0.0, float(settle_min_s))
        self.settle_max_s = max(self.settle_min_s, float(settle_max_s))
        self.identify_frames = max(1, int(identify_frames))
        # Backwards-compatible normalized lock_tolerance if caller explicitly sets it.
        self.lock_tolerance = float(lock_tolerance) if lock_tolerance is not None else None
        self.aim_tolerance_px = max(2.0, float(aim_tolerance_px))
        self.aim_offset_x_px = float(aim_offset_x_px)
        self.aim_offset_y_px = float(aim_offset_y_px)
        self.lock_frames = max(1, int(lock_frames))
        self.lock_hold_s = max(0.0, float(lock_hold_s))
        self.lock_fallback_s = max(1.0, float(lock_fallback_s))
        self.pre_fire_settle_s = max(0.0, float(pre_fire_settle_s))
        self.fire_settle_s = max(0.0, float(fire_settle_s))
        self.skip_hold_s = max(0.0, float(skip_hold_s))
        self.total_stops = max(1, int(total_stops))
        self.max_shots = max(0, int(max_shots))
        self.dry_fire = bool(dry_fire)
        self.announce_fn = announce_fn if announce_fn is not None else self._default_announce

        self.latest_frame = None
        self.frame_shape: Tuple[int, int] = (720, 1280)
        self._frame_seq = 0
        self._last_consumed_det_id = -1
        self.latest_detection = TargetDetection()
        self.phase = 'IDLE'
        self._active_stop_id = None
        self._started_at = None
        self._last_step_at = None
        self._scan_index = 0
        self._waypoint_since = 0.0
        self._votes: deque = deque(maxlen=12)
        self._confirmed_label: str = ''
        self._confirmed_conf: float = 0.0
        self._confirmed_decision: str = ''
        self._active_record: Optional[Dict[str, object]] = None
        self._track_cx: Optional[float] = None
        self._track_cy: Optional[float] = None
        self._track_area: float = 0.0
        self._track_bbox: Optional[Tuple[float, float, float, float]] = None
        self._identify_lost_since: Optional[float] = None
        self._skip_since: Optional[float] = None
        self._lock_started_at: Optional[float] = None
        self._lock_hits = 0
        self._lock_stable_since: Optional[float] = None
        self._lock_prev_bbox: Optional[Tuple[float, float, float, float]] = None
        self._lock_lost_since: Optional[float] = None
        self._gimbal_speed = (0.0, 0.0)
        self._fire_entered_at: Optional[float] = None
        self._fired_at: Optional[float] = None

        # Per-run persistent competition stats (survive across 5 stations).
        self.fire_count = 0
        self.fired_labels: List[str] = []
        self.station_records: List[Dict[str, object]] = []

    @staticmethod
    def _default_announce(msg: str) -> None:
        print(msg, flush=True)

    @property
    def aim_point_norm(self) -> Tuple[float, float]:
        h, w = self.frame_shape
        ax = max(0.1, min(0.9, 0.5 + self.aim_offset_x_px / max(1.0, float(w))))
        ay = max(0.1, min(0.9, 0.5 + self.aim_offset_y_px / max(1.0, float(h))))
        return ax, ay

    def update_frame(self, frame) -> None:
        """Supply the newest BGR camera frame from the vision loop."""
        self.latest_frame = frame
        if frame is not None and hasattr(frame, 'shape') and len(frame.shape) >= 2:
            self.frame_shape = (int(frame.shape[0]), int(frame.shape[1]))
            self._frame_seq += 1
            if isinstance(self.detector, AsyncTargetDetector):
                self.detector.submit(frame, self._frame_seq)

    def reset(self) -> None:
        """Reset single-station transient state (preserves per-run fire_count)."""
        self.latest_detection = TargetDetection()
        self.phase = 'IDLE'
        self._active_stop_id = None
        self._started_at = None
        self._last_step_at = None
        self._scan_index = 0
        self._waypoint_since = 0.0
        self._votes.clear()
        self._confirmed_label = ''
        self._confirmed_conf = 0.0
        self._confirmed_decision = ''
        self._active_record = None
        self._track_cx = None
        self._track_cy = None
        self._track_area = 0.0
        self._track_bbox = None
        self._identify_lost_since = None
        self._skip_since = None
        self._lock_started_at = None
        self._lock_hits = 0
        self._lock_stable_since = None
        self._lock_prev_bbox = None
        self._lock_lost_since = None
        self._gimbal_speed = (0.0, 0.0)
        self._fire_entered_at = None
        self._fired_at = None
        if isinstance(self.detector, AsyncTargetDetector):
            self.detector.clear()

    def reset_run(self) -> None:
        """Reset all per-run statistics (called on fresh lap restart)."""
        self.reset()
        self.fire_count = 0
        self.fired_labels.clear()
        self.station_records.clear()

    def _begin_session(self, stop_id: int, now: float) -> None:
        self.reset()
        self._active_stop_id = stop_id
        self._started_at = now
        self._last_step_at = now
        self._waypoint_since = now
        self._last_consumed_det_id = self._frame_seq
        self.phase = 'SETTLE'

    def _get_detection(self) -> Tuple[TargetDetection, bool]:
        """Return ``(detection, is_new_result)`` without blocking the control loop."""
        if isinstance(self.detector, AsyncTargetDetector):
            det, _ = self.detector.latest()
            is_new = det.frame_id > self._last_consumed_det_id
            if is_new:
                self._last_consumed_det_id = det.frame_id
            return det, is_new
        if self.latest_frame is None:
            return TargetDetection(found=False), False
        det = self.detector.detect(self.latest_frame)
        return det, True

    def _smooth_gimbal(self, desired_pitch: float, desired_yaw: float, dt: float) -> Tuple[float, float]:
        if desired_pitch == 0.0 and desired_yaw == 0.0:
            self._gimbal_speed = (0.0, 0.0)
            return self._gimbal_speed
        step = 90.0 * max(0.01, min(0.15, dt))
        cur_p, cur_y = self._gimbal_speed
        next_p = cur_p + _clip(desired_pitch - cur_p, step)
        next_y = cur_y + _clip(desired_yaw - cur_y, step)
        self._gimbal_speed = (next_p, next_y)
        return self._gimbal_speed

    def _clear_track_anchor(self) -> None:
        self._track_cx = None
        self._track_cy = None
        self._track_area = 0.0
        self._track_bbox = None

    def _update_track_anchor(self, det: TargetDetection) -> None:
        self._track_cx = det.cx
        self._track_cy = det.cy
        self._track_bbox = det.bbox
        self._track_area = _bbox_area(det.bbox)

    def _resolve_tracked_detection(
        self, raw: TargetDetection, require_label: str = ''
    ) -> TargetDetection:
        """Select the detection matching the locked physical target.

        Prevents the gimbal from jumping back and forth between two target
        boards visible in the same frame by enforcing spatial proximity and
        similar apparent size once a target has been anchored.
        """
        pool = raw.candidates if raw.candidates else ((raw,) if raw.found else ())
        if not pool:
            return TargetDetection(
                found=False, frame_id=raw.frame_id, inference_ms=raw.inference_ms)

        if self._track_cx is None or self._track_cy is None:
            # No spatial anchor yet: prefer requested label if already confirmed,
            # otherwise pick the largest/highest-scoring foreground target.
            if require_label:
                matching = [c for c in pool if normalize_target_label(c.label) == require_label]
                if matching:
                    chosen = matching[0]
                    self._update_track_anchor(chosen)
                    return chosen
                return TargetDetection(
                    found=False, frame_id=raw.frame_id, inference_ms=raw.inference_ms)
            chosen = pool[0]
            self._update_track_anchor(chosen)
            return chosen

        # Spatial nearest-neighbor lock against the currently tracked board.
        def _match_candidates(cands):
            best_c = None
            best_dist = float('inf')
            for c in cands:
                dist = ((c.cx - self._track_cx) ** 2 + (c.cy - self._track_cy) ** 2) ** 0.5
                iou = _bbox_iou(c.bbox, self._track_bbox) if (c.bbox and self._track_bbox) else 0.0
                if iou < 0.12 and dist > 0.24:
                    continue
                c_area = _bbox_area(c.bbox)
                if self._track_area > 0.0 and c_area > 0.0:
                    ratio = c_area / self._track_area
                    if ratio < 0.30 or ratio > 3.20:
                        continue
                if dist < best_dist:
                    best_dist = dist
                    best_c = c
            return best_c

        chosen = None
        if require_label:
            same_cls = [c for c in pool if normalize_target_label(c.label) == require_label]
            chosen = _match_candidates(same_cls)
            if chosen is None:
                # Allow a tight spatial fallback if the same physical target
                # flickers to another class on a single blurry frame.
                tight = [
                    c for c in pool
                    if (((c.cx - self._track_cx) ** 2 + (c.cy - self._track_cy) ** 2) ** 0.5 <= 0.10
                        or (_bbox_iou(c.bbox, self._track_bbox) >= 0.45 if (c.bbox and self._track_bbox) else False))
                ]
                chosen = _match_candidates(tight)
        else:
            chosen = _match_candidates(pool)

        if chosen is None:
            return TargetDetection(
                found=False, frame_id=raw.frame_id, inference_ms=raw.inference_ms)
        self._update_track_anchor(chosen)
        return chosen

    def _record_and_announce(
        self, stop_id: int, label: str, conf: float, will_fire: bool, note: str = ''
    ) -> None:
        canonical = normalize_target_label(label)
        cn = target_cn_name(canonical)
        weight = target_weight(canonical)
        if will_fire:
            shot_no = self.fire_count + 1
            mode_tag = '锁定并模拟射击(dry-fire)' if self.dry_fire else '锁定并红外射击'
            decision_cn = '{} (计划第 {}/{} 枪)'.format(mode_tag, shot_no, self.max_shots)
        else:
            decision_cn = note or '跳过不射 (保留弹药给高分靶)'
        self._confirmed_decision = 'FIRE' if will_fire else 'SKIP'
        rec = {
            'stop_id': stop_id,
            'label': canonical,
            'cn': cn,
            'weight': weight,
            'conf': round(conf, 3),
            'fired': False,
            'dry_fire': False,
            'status': 'LOCKING' if will_fire else 'SKIPPED',
        }
        self._active_record = rec
        self.station_records.append(rec)
        bar = '=' * 62
        self.announce_fn(
            '\n{bar}\n'
            '[靶标识别] 站点 #{stop}/{total} | 目标: {cn} ({en}) | 权重: {w} | '
            '置信度: {conf:.2f} | 决策: {dec}\n'
            '{bar}'.format(
                bar=bar,
                stop=stop_id,
                total=self.total_stops,
                cn=cn,
                en=canonical or 'unknown',
                w=weight,
                conf=conf,
                dec=decision_cn,
            )
        )

    def format_summary(self) -> str:
        """Format an end-of-run report of all identified and actually fired targets."""
        if not self.station_records:
            return '[打靶战报] 本轮尚未记录任何标靶识别。'
        lines = ['================ 本轮标靶识别与射击战报 ================']
        for rec in self.station_records:
            status = rec.get('status')
            if status == 'DRY_FIRED' or rec.get('dry_fire'):
                action = '模拟射击'
            elif status == 'FIRED' or (status is None and rec.get('fired')):
                action = '已红外射击'
            elif status == 'TIMEOUT':
                action = '锁定超时(未射击)'
            elif status == 'NOT_FOUND':
                action = '未发现靶标'
            else:
                action = '仅识别跳过'
            lines.append(
                '  站点 #{stop}: {cn} ({en}) | 权重 {w} | 置信度 {conf:.2f} | {act}'.format(
                    stop=rec['stop_id'],
                    cn=rec['cn'],
                    en=rec['label'] or 'none',
                    w=rec['weight'],
                    conf=rec['conf'],
                    act=action,
                )
            )
        lines.append('  累计实射: {}/{} 枪'.format(self.fire_count, self.max_shots))
        lines.append('======================================================')
        return '\n'.join(lines)

    def _axis_within_tolerance(self, err_x: float, err_y: float) -> Tuple[bool, float, float]:
        h, w = self.frame_shape
        err_x_px = err_x * w
        err_y_px = err_y * h
        if self.lock_tolerance is not None:
            ok = abs(err_x) <= self.lock_tolerance and abs(err_y) <= self.lock_tolerance
        else:
            ok = abs(err_x_px) <= self.aim_tolerance_px and abs(err_y_px) <= self.aim_tolerance_px
        return ok, err_x_px, err_y_px

    def _trigger_fire(self, stop_id: int) -> None:
        canonical = self._confirmed_label
        cn = target_cn_name(canonical)
        if self.dry_fire:
            self.announce_fn(
                '[红外模拟] 站点 #{} 已对准 {} ({}) 靶心，跳过实际红外发射 (--dry-fire)。'.format(
                    stop_id, cn, canonical))
        elif self.fire_fn is not None:
            try:
                ack = self.fire_fn()
                self.announce_fn(
                    '[红外发射] 站点 #{} -> {} ({}) 第 {}/{} 枪已发送 (结果: {})'.format(
                        stop_id, cn, canonical, self.fire_count + 1, self.max_shots, ack))
            except Exception as exc:
                self.announce_fn(
                    '[红外发射异常] 站点 #{} -> {} ({}): {}'.format(
                        stop_id, cn, canonical, exc))
        self.fire_count += 1
        if canonical:
            self.fired_labels.append(canonical)
        if self._active_record is not None:
            self._active_record['fired'] = True
            self._active_record['dry_fire'] = self.dry_fire
            self._active_record['status'] = 'DRY_FIRED' if self.dry_fire else 'FIRED'

    def __call__(self, controller, now: float, pose, odometry, result):
        """Step the engage state machine; returns ``(done, gimbal_cmd, reason)``."""
        stop_id = getattr(controller, 'black_line_stop_count', 0)
        if self._active_stop_id != stop_id or self._started_at is None:
            self._begin_session(stop_id, now)

        dt = max(0.01, min(0.15, now - self._last_step_at)) if self._last_step_at is not None else 0.05
        self._last_step_at = now
        elapsed = max(0.0, now - self._started_at)

        # Fallback to timed dwell if detector is not ready (e.g. StubTargetDetector).
        if not getattr(self.detector, 'ready', False):
            remaining = max(0.0, self.fallback_hold_s - elapsed)
            done = elapsed >= self.fallback_hold_s
            if done:
                self.reset()
            return (
                done,
                controller._servo(pose, controller.pitch, 0.0),
                'BLACK LINE #{} - TARGET STUB HOLD {:.1f}S'.format(stop_id, remaining),
            )

        # Global safety timeout so a station can never stall the competition lap.
        if elapsed >= self.timeout_s and self.phase != 'FIRE':
            if self._active_record is not None and not self._active_record.get('fired'):
                self._active_record['status'] = 'TIMEOUT'
                self.announce_fn(
                    '[靶标超时] 站点 #{}/{} ({}) 锁定超时，未发射红外，恢复循迹。'.format(
                        stop_id, self.total_stops, target_cn_name(self._confirmed_label)))
            elif not self._confirmed_label:
                self.station_records.append({
                    'stop_id': stop_id, 'label': '', 'cn': '未识别',
                    'weight': 0, 'conf': 0.0, 'fired': False, 'dry_fire': False,
                    'status': 'TIMEOUT',
                })
                self.announce_fn(
                    '[靶标超时] 站点 #{}/{} 超过 {:.1f}s 未完成识别/锁定，继续循迹。'.format(
                        stop_id, self.total_stops, self.timeout_s))
            self.reset()
            return True, (0.0, 0.0), 'BLACK LINE #{} - TARGET TIMEOUT, RESUMING'.format(stop_id)

        # Phase 1: SETTLE - ensure chassis is stopped and gimbal pitch has
        # settled on target elevation before voting (avoids motion-blur misreads).
        if self.phase == 'SETTLE':
            view_pitch, view_yaw = self.scan_waypoints[0] if self.scan_waypoints else (-2.0, 0.0)
            gimbal_cmd = controller._servo(pose, view_pitch, view_yaw)
            stationary = bool(getattr(controller, 'last_stationary', True))
            pitch_near = abs(pose[0] - view_pitch) <= 2.5
            yaw_near = abs(((pose[1] - view_yaw + 180.0) % 360.0) - 180.0) <= 4.0
            if (elapsed >= self.settle_min_s and stationary and pitch_near and yaw_near) or elapsed >= self.settle_max_s:
                self.phase = 'SEARCH_TARGET'
                self._waypoint_since = now
            return (
                False,
                gimbal_cmd,
                'BLACK LINE #{} - RAISING GIMBAL ({:+.0f} deg)'.format(stop_id, pose[0]),
            )

        # Phase 5: SKIP_HOLD - brief confirmation hold for low-weight targets before resuming.
        if self.phase == 'SKIP_HOLD':
            if self._skip_since is None:
                self._skip_since = now
            if now - self._skip_since >= self.skip_hold_s:
                cn = target_cn_name(self._confirmed_label)
                self.reset()
                return True, (0.0, 0.0), 'BLACK LINE #{} - SKIPPED {}, RESUMING'.format(stop_id, cn)
            return (
                False,
                (0.0, 0.0),
                'BLACK LINE #{} - {} (W={}) SKIPPED'.format(
                    stop_id, self._confirmed_label.upper(), target_weight(self._confirmed_label)),
            )

        # Phase 6: FIRE - hold completely still, fire one IR pulse, then settle.
        if self.phase == 'FIRE':
            self._gimbal_speed = (0.0, 0.0)
            if self._fire_entered_at is None:
                self._fire_entered_at = now
            if self._fired_at is None:
                if now - self._fire_entered_at < self.pre_fire_settle_s:
                    return False, (0.0, 0.0), 'BLACK LINE #{} - HOLDING STEADY TO FIRE'.format(stop_id)
                self._trigger_fire(stop_id)
                self._fired_at = now
            if now - self._fired_at >= self.fire_settle_s:
                label_tag = self._confirmed_label.upper() or 'TARGET'
                self.reset()
                return True, (0.0, 0.0), 'BLACK LINE #{} - {} ENGAGED ({}/{})'.format(
                    stop_id, label_tag, self.fire_count, self.max_shots)
            return False, (0.0, 0.0), 'BLACK LINE #{} - IR FIRING {} ({}/{})'.format(
                stop_id, self._confirmed_label.upper(), self.fire_count, self.max_shots)

        # Consume latest detector output and apply spatial target lock so a
        # second board entering the frame can never hijack the gimbal.
        raw_detection, is_new = self._get_detection()
        req_lbl = (self._confirmed_label
                   if (self._confirmed_label and self._confirmed_decision == 'FIRE')
                   else '')
        detection = self._resolve_tracked_detection(raw_detection, require_label=req_lbl)
        self.latest_detection = detection

        # Phase 4: LOCK_TARGET - smooth closed-loop gimbal centering onto the 5-ring bullseye.
        if self.phase == 'LOCK_TARGET':
            if self._lock_started_at is None:
                self._lock_started_at = now
            if detection.found:
                self._lock_lost_since = None
                det_norm = normalize_target_label(detection.label)
                same_target = (
                    (not self._confirmed_label or not det_norm or det_norm == self._confirmed_label) and
                    _bbox_iou(detection.bbox, self._lock_prev_bbox) >= 0.20
                )
                if not same_target and self._lock_prev_bbox is not None:
                    self._lock_hits = 0
                    self._lock_stable_since = None
                self._lock_prev_bbox = detection.bbox

                aim_x, aim_y = self.aim_point_norm
                err_x = detection.cx - aim_x
                err_y = detection.cy - aim_y
                centered, err_x_px, err_y_px = self._axis_within_tolerance(err_x, err_y)

                if centered:
                    self._smooth_gimbal(0.0, 0.0, dt)
                    if is_new:
                        self._lock_hits += 1
                    if self._lock_stable_since is None:
                        self._lock_stable_since = now
                    stable_elapsed = now - self._lock_stable_since
                    if self._lock_hits >= self.lock_frames and stable_elapsed >= self.lock_hold_s:
                        self.phase = 'FIRE'
                        self._fire_entered_at = now
                        return (
                            False, (0.0, 0.0),
                            'BLACK LINE #{} - LOCKED {} (err {:+.0f},{:+.0f}px), FIRING'.format(
                                stop_id, self._confirmed_label.upper(), err_x_px, err_y_px),
                        )
                    return (
                        False, (0.0, 0.0),
                        'BLACK LINE #{} - CONFIRMING LOCK {}/{} ({:+.0f},{:+.0f}px)'.format(
                            stop_id, self._lock_hits, self.lock_frames, err_x_px, err_y_px),
                    )

                # Fallback fire if near bullseye (within 5-ring circle) for too long.
                fallback_px = max(28.0, self.aim_tolerance_px * 2.5)
                if (now - self._lock_started_at >= self.lock_fallback_s and
                        abs(err_x_px) <= fallback_px and abs(err_y_px) <= fallback_px):
                    self._smooth_gimbal(0.0, 0.0, dt)
                    self.phase = 'FIRE'
                    self._fire_entered_at = now
                    return (
                        False, (0.0, 0.0),
                        'BLACK LINE #{} - INNER-RING FALLBACK FIRE ({:+.0f},{:+.0f}px)'.format(
                            stop_id, err_x_px, err_y_px),
                    )

                self._lock_hits = 0
                self._lock_stable_since = None
                h, w = self.frame_shape
                tol_x = self.lock_tolerance if self.lock_tolerance is not None else (self.aim_tolerance_px / max(1.0, float(w)))
                tol_y = self.lock_tolerance if self.lock_tolerance is not None else (self.aim_tolerance_px / max(1.0, float(h)))
                # Image +x -> gimbal right (+yaw); image +y -> downward (-pitch).
                desired_yaw = _clip(68.0 * err_x, 32.0) if abs(err_x) > tol_x else 0.0
                desired_pitch = _clip(-48.0 * err_y, 22.0) if abs(err_y) > tol_y else 0.0
                # Minimum nudge speed outside tolerance to overcome gimbal static friction.
                if desired_yaw != 0.0 and abs(desired_yaw) < 2.2:
                    desired_yaw = 2.2 if desired_yaw > 0.0 else -2.2
                if desired_pitch != 0.0 and abs(desired_pitch) < 1.8:
                    desired_pitch = 1.8 if desired_pitch > 0.0 else -1.8
                cmd = self._smooth_gimbal(desired_pitch, desired_yaw, dt)
                return (
                    False, cmd,
                    'BLACK LINE #{} - LOCKING {} ({:+.0f},{:+.0f}px)'.format(
                        stop_id, self._confirmed_label.upper(), err_x_px, err_y_px),
                )

            # Briefly lost detection during lock: hold still briefly before rescanning.
            self._smooth_gimbal(0.0, 0.0, dt)
            self._lock_hits = 0
            self._lock_stable_since = None
            if self._lock_lost_since is None:
                self._lock_lost_since = now
            if now - self._lock_lost_since >= 0.70:
                self._clear_track_anchor()
                self.phase = 'SEARCH_TARGET'
                self._waypoint_since = now
            return False, (0.0, 0.0), 'BLACK LINE #{} - REACQUIRING {}'.format(
                stop_id, self._confirmed_label.upper())

        # Phase 3: IDENTIFY - multi-frame class vote, terminal print, 3-of-5 selection.
        if detection.found:
            self._identify_lost_since = None
            # If this station was already identified & approved for firing (e.g. brief
            # loss during LOCK_TARGET triggered a rescan), return directly to LOCK_TARGET
            # without re-announcing or duplicating the station record.
            if self._confirmed_label and self._confirmed_decision == 'FIRE':
                self.phase = 'LOCK_TARGET'
                self._lock_lost_since = None
                self._lock_prev_bbox = detection.bbox
                aim_x, aim_y = self.aim_point_norm
                err_x = detection.cx - aim_x
                err_y = detection.cy - aim_y
                cmd = self._smooth_gimbal(
                    _clip(-45.0 * err_y, 20.0), _clip(55.0 * err_x, 30.0), dt)
                return (
                    False, cmd,
                    'BLACK LINE #{} - REACQUIRED {}, LOCKING'.format(
                        stop_id, self._confirmed_label.upper()),
                )
            self.phase = 'IDENTIFY'
            norm_label = normalize_target_label(detection.label)
            if is_new and norm_label:
                self._votes.append((norm_label, detection.confidence))
            # Gently steer target toward center while collecting class votes so
            # we get a clean view and save time if we decide to fire.
            aim_x, aim_y = self.aim_point_norm
            err_x = detection.cx - aim_x
            err_y = detection.cy - aim_y
            cmd = self._smooth_gimbal(
                _clip(-35.0 * err_y, 16.0) if abs(err_y) > 0.04 else 0.0,
                _clip(45.0 * err_x, 22.0) if abs(err_x) > 0.04 else 0.0,
                dt,
            )
            counts = Counter(lbl for lbl, _ in self._votes)
            if counts:
                top_label, top_count = counts.most_common(1)[0]
                if top_count >= self.identify_frames:
                    confs = [c for lbl, c in self._votes if lbl == top_label]
                    avg_conf = sum(confs) / max(1, len(confs))
                    self._confirmed_label = top_label
                    self._confirmed_conf = avg_conf
                    will_fire = should_fire_target(
                        top_label,
                        stop_index=stop_id,
                        total_stops=self.total_stops,
                        shots_fired=self.fire_count,
                        max_shots=self.max_shots,
                        fired_labels=self.fired_labels,
                    )
                    skip_note = (
                        '已完成全部 {} 次射击，仅识别打印'.format(self.max_shots)
                        if self.fire_count >= self.max_shots
                        else '低权重靶 (权重={})，跳过不射'.format(target_weight(top_label))
                    )
                    self._record_and_announce(
                        stop_id, top_label, avg_conf, will_fire, note=skip_note)
                    if will_fire:
                        self.phase = 'LOCK_TARGET'
                        self._lock_started_at = now
                        self._lock_hits = 0
                        self._lock_stable_since = None
                        self._lock_prev_bbox = detection.bbox
                        self._lock_lost_since = None
                        return (
                            False, cmd,
                            'BLACK LINE #{} - CONFIRMED {} (W={}), LOCKING'.format(
                                stop_id, top_label.upper(), target_weight(top_label)),
                        )
                    self.phase = 'SKIP_HOLD'
                    self._skip_since = now
                    self._smooth_gimbal(0.0, 0.0, dt)
                    return (
                        False, (0.0, 0.0),
                        'BLACK LINE #{} - {} (W={}) LOW WEIGHT, SKIP'.format(
                            stop_id, top_label.upper(), target_weight(top_label)),
                    )
            return (
                False, cmd,
                'BLACK LINE #{} - IDENTIFYING {} ({}/{})'.format(
                    stop_id, norm_label.upper() or 'TARGET',
                    counts.most_common(1)[0][1] if counts else 0, self.identify_frames),
            )

        # Brief dropout grace during IDENTIFY: hold gimbal still rather than
        # immediately swinging away from a target right in front of the robot.
        if self.phase == 'IDENTIFY':
            self._smooth_gimbal(0.0, 0.0, dt)
            if self._identify_lost_since is None:
                self._identify_lost_since = now
            if now - self._identify_lost_since < 0.45:
                return False, (0.0, 0.0), 'BLACK LINE #{} - HOLDING FOR TARGET'.format(stop_id)
            self._identify_lost_since = None
            self._votes.clear()
            self._clear_track_anchor()
            self._waypoint_since = now

        # Phase 2: SEARCH_TARGET - sweep predefined gimbal waypoints looking for a target.
        self.phase = 'SEARCH_TARGET'
        self._lock_hits = 0
        self._clear_track_anchor()
        if self._scan_index >= len(self.scan_waypoints):
            if not self._confirmed_label:
                self.station_records.append({
                    'stop_id': stop_id, 'label': '', 'cn': '未发现靶标',
                    'weight': 0, 'conf': 0.0, 'fired': False, 'dry_fire': False,
                    'status': 'NOT_FOUND',
                })
                self.announce_fn(
                    '[靶标扫描] 站点 #{}/{} 未检测到有效标靶（不计入5站配额），恢复循迹。'.format(
                        stop_id, self.total_stops))
            self.reset()
            return True, (0.0, 0.0), 'BLACK LINE #{} - NO TARGET FOUND, RESUMING'.format(stop_id)

        target_pitch, target_yaw = self.scan_waypoints[self._scan_index]
        gimbal_cmd = controller._servo(pose, target_pitch, target_yaw)
        pitch_err = abs(pose[0] - target_pitch)
        yaw_err = abs(((pose[1] - target_yaw + 180.0) % 360.0) - 180.0)
        # Linger slightly longer straight ahead (index 0) before sweeping sideways.
        dwell_s = 0.85 if self._scan_index == 0 else 0.50
        if (pitch_err <= 2.5 and yaw_err <= 3.0 and now - self._waypoint_since >= dwell_s) or (
                now - self._waypoint_since >= 1.8):
            self._scan_index += 1
            self._waypoint_since = now
        return (
            False,
            gimbal_cmd,
            'BLACK LINE #{} - SCANNING TARGET ({:+.0f} deg)'.format(stop_id, target_yaw),
        )
