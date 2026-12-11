"""Run YOLO recognition on the RoboMaster EP live stream."""

import argparse
from pathlib import Path
from queue import Empty
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
SDK_PATH = Path(__file__).resolve().parent / "sdk"
DEFAULT_MODEL = Path(__file__).resolve().with_name("best.pt")
WINDOW = "EP Live Object Recognition"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu", help="cpu or a CUDA index such as 0")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Model file not found: {args.model}")
    if not (SDK_PATH / "robomaster").is_dir():
        parser.error(f"RoboMaster SDK not found in {SDK_PATH}")

    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        parser.error(f"Run with C:\\yolo\\python.exe: {exc}")

    # Prefer packages already in the YOLO environment.
    sys.path.append(str(SDK_PATH))
    from robomaster import robot

    model = YOLO(str(args.model))
    print(f"Model classes: {model.names}", flush=True)
    print("Connecting to EP in STA mode...", flush=True)
    ep = robot.Robot()
    try:
        if not ep.initialize(conn_type="sta"):
            print("Could not connect to the EP.")
            return 1
        camera = ep.camera
        if not camera.start_video_stream(display=False, resolution="720p"):
            print("Could not start the EP camera stream.")
            return 1

        try:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            print("Press Q or Esc in the video window to exit.")
            while True:
                try:
                    frame = camera.read_cv2_image(strategy="newest", timeout=5)
                except Empty:
                    frame = None
                if frame is None:
                    print("No EP video frame received within 5 seconds.")
                    return 1

                result = model.predict(frame, device=args.device, conf=0.4, verbose=False)[0]
                annotated_frame = result.plot(boxes=True, labels=True, conf=True, line_width=4)
                if result.boxes is not None and len(result.boxes) > 0:
                    cv2.putText(
                        annotated_frame, "Object detected", (12, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 180, 0), 2, cv2.LINE_AA,
                    )
                cv2.imshow(WINDOW, annotated_frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    return 0
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return 0
        finally:
            try:
                camera.stop_video_stream()
            finally:
                cv2.destroyAllWindows()
    finally:
        ep.close()


if __name__ == "__main__":
    try:
        current = Path(sys.executable).resolve()
        yolo_python = Path(r"C:\yolo\python.exe")
        project_python = SDK_PATH.parents[1] / "python.exe"
        if current == project_python.resolve() and yolo_python.is_file():
            print(f"Starting EP recognition with {yolo_python}", flush=True)
            raise SystemExit(subprocess.call(
                [str(yolo_python), str(Path(__file__).resolve()), *sys.argv[1:]]
            ))
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
