# -*- coding: utf-8 -*-
"""
任务③ 演示视频生成

让一块 0.195 m 的靶板在相机视野里由远及近、左右摆动、俯仰变化，
每一帧都跑一遍 位姿解算.py，把解出来的靶板位姿、距离、yaw/pitch
和「真实值」一起画在画面上，直观展示解算精度。

产出：任务03_位姿解算_演示.mp4（放在本目录）

用法：
    python 生成演示视频.py
"""

import importlib.util
import math
import os
import shutil
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(HERE, "任务03_位姿解算_演示.mp4")

W, H = 1280, 720
FX = FY = 900.0
CX, CY = W / 2.0, H / 2.0
FPS = 30
FRAMES = 180


def load_module(filename, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def render(gen, K, rvec, tvec):
    img = np.full((H, W, 3), 200, dtype=np.uint8)
    plate2d = gen.project(gen.plate_points(), K, rvec, tvec).astype(np.int32)
    cv2.fillPoly(img, [plate2d], (35, 32, 30))
    for b in gen.bar_points():
        b2d = gen.project(b, K, rvec, tvec).astype(np.int32)
        cv2.fillPoly(img, [b2d], (235, 90, 25))
    return img


def main():
    pose = load_module("位姿解算.py", "pose_mod")
    gen = load_module("生成测试图.py", "gen_mod")

    K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=np.float64)
    pose.CAMERA_MATRIX = K
    pose.DIST_COEFFS = np.zeros((5, 1), dtype=np.float64)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    tmp = os.path.join(tempfile.gettempdir(), "robomini_task3_demo.mp4")
    writer = cv2.VideoWriter(tmp, fourcc, FPS, (W, H))
    if not writer.isOpened():
        print("[错误] 打不开 VideoWriter")
        return 1

    for frame in range(FRAMES):
        t = frame / float(FRAMES - 1)

        z = 2.40 - 0.80 * t                            # 2.40 m -> 1.60 m
        yaw_deg = -10.0 + 20.0 * t                     # -10° -> +10°
        pitch_deg = 3.0 * math.sin(2 * math.pi * t)    # ±3°

        x = z * math.tan(math.radians(yaw_deg))
        y = -z * math.tan(math.radians(pitch_deg))
        tvec = np.array([[x], [y], [z]], dtype=np.float64)
        rvec = np.array([[math.radians(pitch_deg)],
                         [math.radians(yaw_deg)], [0.0]], dtype=np.float64)

        img = render(gen, K, rvec, tvec)
        res = pose.analyze(img, K, pose.DIST_COEFFS)
        vis = pose.draw(img, res)

        # 右上角写真实值，方便和左边解算值对照
        truth = [
            "真实 yaw  = %+.2f°" % yaw_deg,
            "真实 pitch= %+.2f°" % pitch_deg,
            "真实距离  = %.3f m" % z,
        ]
        for i, s in enumerate(truth):
            cv2.putText(vis, s, (W - 420, 60 + i * 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 30), 2, cv2.LINE_AA)

        if res is not None:
            cv2.putText(vis, "frame %d" % frame, (30, H - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
        writer.write(vis)

    writer.release()
    shutil.move(tmp, OUT_PATH)
    print("已生成：%s" % OUT_PATH)
    print("时长 %.1f 秒，%d 帧" % (FRAMES / FPS, FRAMES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
