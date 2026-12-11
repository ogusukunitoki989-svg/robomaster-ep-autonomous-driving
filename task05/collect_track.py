# -*- coding: utf-8 -*-
"""键盘驾驶并采集赛道画面；控制与安全逻辑沿用 SDK 联合示例。"""

import importlib.util
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "RoboMaster-SDK" / "examples" / "04_camera" / "06_video_chassis_gimbal.py"
spec = importlib.util.spec_from_file_location("ep_control", str(SOURCE))
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)
original_loop = control.video_loop
original_run = control.run
recording_folder = None


def prepare_and_run(args):
    """连接小车之前先创建并验证保存目录。"""
    global recording_folder
    base = Path("C:/Users/Administrator/EP_track_recordings")
    recording_folder = base / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    recording_folder.mkdir(parents=True, exist_ok=False)
    print("[采集] 保存目录：{}".format(recording_folder), flush=True)
    return original_run(args)


def recording_loop(camera, targets, senders, seconds=0):
    """每秒保存一张原始图，每 0.1 秒最多写一帧录像。"""
    folder = recording_folder
    video_path = folder / "track.avi"
    original_read = camera.read_cv2_image
    writer = None
    last_video = float("-inf")
    last_image = float("-inf")
    count = 0

    def read_and_save(*args, **kwargs):
        nonlocal writer, last_video, last_image, count
        frame = original_read(*args, **kwargs)
        if frame is None:
            return None
        now = time.monotonic()
        if writer is None:
            height, width = frame.shape[:2]
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"),
                                     10.0, (width, height))
            if not writer.isOpened():
                raise RuntimeError("无法创建录像文件：{}".format(video_path))
        if now - last_video >= 0.1:
            writer.write(frame)
            last_video = now
        if now - last_image >= 1.0:
            count += 1
            path = folder / ("frame_{:05d}.jpg".format(count))
            if not cv2.imwrite(str(path), frame):
                raise RuntimeError("无法保存图片：{}".format(path))
            last_image = now
        return frame

    camera.read_cv2_image = read_and_save
    try:
        return original_loop(camera, targets, senders, seconds)
    finally:
        camera.read_cv2_image = original_read
        if writer is not None:
            writer.release()
        print("[采集] 已保存 {} 张图片".format(count), flush=True)
        if writer is not None and video_path.exists():
            print("[采集] 录像：{}".format(video_path), flush=True)
        print("[提示] 录像按固定 10 帧/秒播放；掉帧时播放时长可能变短。", flush=True)


if __name__ == "__main__":
    control.video_loop = recording_loop
    control.run = prepare_and_run
    sys.exit(control.main())
