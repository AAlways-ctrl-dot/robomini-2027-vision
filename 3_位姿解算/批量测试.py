# -*- coding: utf-8 -*-
"""
任务③ 批量精度测试

在不同距离、不同偏航/俯仰下生成已知位姿的合成靶板图，
逐张跑位姿解算，统计误差。

用法：
    python 批量测试.py
"""

import importlib.util
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1280, 720
FX = FY = 900.0
CX, CY = W / 2.0, H / 2.0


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

    distances = [1.5, 1.95, 2.5, 3.0]
    yaw_list = [-8.0, -3.0, 0.0, 3.0, 8.0]
    pitch_list = [-3.0, 0.0, 3.0]

    rows = []
    for z in distances:
        for yaw_deg in yaw_list:
            for pitch_deg in pitch_list:
                x = z * math.tan(math.radians(yaw_deg))
                y = -z * math.tan(math.radians(pitch_deg))
                tvec_true = np.array([[x], [y], [z]], dtype=np.float64)
                rvec = np.array([[math.radians(pitch_deg)],
                                 [math.radians(yaw_deg)], [0.0]], dtype=np.float64)

                img = render(gen, K, rvec, tvec_true)
                res = pose.analyze(img, K, np.zeros((5, 1)))
                if res is None:
                    rows.append((z, yaw_deg, pitch_deg, None, None, None, None))
                    continue

                t = res["tvec"].ravel()
                pos_err = float(np.linalg.norm(t - tvec_true.ravel()))
                # 真值向量因带偏航/俯仰，模长本来就不等于 z，所以要和 ||t_true|| 比
                dist_err = abs(float(np.linalg.norm(t))
                               - float(np.linalg.norm(tvec_true.ravel())))
                yaw_err = abs(res["yaw"] - yaw_deg)
                pitch_err = abs(res["pitch"] - pitch_deg)
                rows.append((z, yaw_deg, pitch_deg, pos_err, dist_err,
                             yaw_err, pitch_err))

    print("距离   yaw   pitch |  位置误差(m)  距离误差(m)  yaw误差(°) pitch误差(°)")
    print("-" * 78)
    ok = 0
    max_pos = max_dist = max_yaw = max_pitch = 0.0
    for (z, yd, pd, pe, de, ye, pie) in rows:
        if pe is None:
            print("%4.2f  %5.1f  %5.1f |  未检出" % (z, yd, pd))
            continue
        ok += 1
        max_pos = max(max_pos, pe)
        max_dist = max(max_dist, de)
        max_yaw = max(max_yaw, ye)
        max_pitch = max(max_pitch, pie)
        print("%4.2f  %5.1f  %5.1f |   %7.4f      %7.4f     %7.3f     %7.3f"
              % (z, yd, pd, pe, de, ye, pie))

    print("-" * 78)
    print("共 %d 组，检出 %d 组" % (len(rows), ok))
    print("最大位置误差 %.4f m，最大距离误差 %.4f m，最大偏航误差 %.3f°，最大俯仰误差 %.3f°"
          % (max_pos, max_dist, max_yaw, max_pitch))
    return 0 if ok == len(rows) else 2


if __name__ == "__main__":
    sys.exit(main())
