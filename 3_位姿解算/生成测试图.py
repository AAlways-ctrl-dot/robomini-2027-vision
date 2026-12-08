# -*- coding: utf-8 -*-
"""
生成一张「已知真实位姿」的合成靶板图，用来验证 位姿解算.py 解得准不准。

做法：在 3D 里摆一块边长 0.195 m 的靶板（附带 4 条亮灯条），
用相机内参投影到 1280x720 的画面上，同时把真实位姿打印/存下来。

用法：
    python 生成测试图.py
输出：
    测试图/合成靶板.png
    测试图/真实位姿.txt
"""

import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "测试图")

W, H = 1280, 720
FX = FY = 900.0
CX, CY = W / 2.0, H / 2.0

PLATE_SIZE = 0.195

# 真实位姿（相机坐标系：x 右 / y 下 / z 前）
T_TRUE = np.array([0.100, -0.050, 1.950], dtype=np.float64)
R_TRUE = np.array([0.150, 0.250, 0.000], dtype=np.float64)   # 弧度


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def plate_points():
    half = PLATE_SIZE / 2.0
    return np.array([
        [-half, -half, 0.0],
        [half, -half, 0.0],
        [half, half, 0.0],
        [-half, half, 0.0],
    ], dtype=np.float32)


def bar_points():
    """4 条灯条：上下左右，每条是平面上的矩形。"""
    half = PLATE_SIZE / 2.0
    long_ = 0.060      # 沿径向长度
    wide = 0.014       # 宽度
    off = 0.040        # 距靶心距离
    bars = []

    def rect(cx, cy, w, h):
        return np.array([
            [cx - w / 2, cy - h / 2, 0.0],
            [cx + w / 2, cy - h / 2, 0.0],
            [cx + w / 2, cy + h / 2, 0.0],
            [cx - w / 2, cy + h / 2, 0.0],
        ], dtype=np.float32)

    bars.append(rect(0.0, -off, wide, long_))   # 上
    bars.append(rect(0.0, off, wide, long_))    # 下
    bars.append(rect(-off, 0.0, long_, wide))   # 左
    bars.append(rect(off, 0.0, long_, wide))    # 右
    return bars


def project(pts3d, K, rvec, tvec):
    p, _ = cv2.projectPoints(np.array(pts3d, dtype=np.float32), rvec, tvec, K, None)
    return p.reshape(-1, 2)


def main():
    ensure_dir(OUT_DIR)

    K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=np.float64)
    rvec = R_TRUE.reshape(3, 1)
    tvec = T_TRUE.reshape(3, 1)

    img = np.full((H, W, 3), 200, dtype=np.uint8)   # 浅灰背景

    plate2d = project(plate_points(), K, rvec, tvec).astype(np.int32)
    # 注意：不描边。描边会让靶板视觉上变大，PnP 会算错距离。
    cv2.fillPoly(img, [plate2d], (35, 32, 30))      # 深色靶板

    for b in bar_points():
        b2d = project(b, K, rvec, tvec).astype(np.int32)
        cv2.fillPoly(img, [b2d], (235, 90, 25))     # BGR：蓝
        cv2.polylines(img, [b2d], True, (255, 140, 60), 2, cv2.LINE_AA)

    path_img = os.path.join(OUT_DIR, "合成靶板.png")
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(path_img)

    path_txt = os.path.join(OUT_DIR, "真实位姿.txt")
    with open(path_txt, "w", encoding="utf-8") as f:
        f.write("相机内参\n")
        f.write("  fx=%.1f  fy=%.1f  cx=%.1f  cy=%.1f\n" % (FX, FY, CX, CY))
        f.write("真实位姿（相机系）\n")
        f.write("  x=%.4f  y=%.4f  z=%.4f  (m)\n" % tuple(T_TRUE))
        f.write("  rvec=(%.4f, %.4f, %.4f) rad\n" % tuple(R_TRUE))
        f.write("  距离=%.4f m\n" % float(np.linalg.norm(T_TRUE)))
        f.write("  理论 yaw  = %+.3f deg\n" % np.degrees(np.arctan2(T_TRUE[0], T_TRUE[2])))
        f.write("  理论 pitch= %+.3f deg\n"
                % np.degrees(np.arctan2(-T_TRUE[1], np.hypot(T_TRUE[0], T_TRUE[2]))))

    print("已生成：")
    print("  %s" % path_img)
    print("  %s" % path_txt)
    print("真实距离 %.4f m，理论 yaw %+.3f°，pitch %+.3f°"
          % (np.linalg.norm(T_TRUE),
             np.degrees(np.arctan2(T_TRUE[0], T_TRUE[2])),
             np.degrees(np.arctan2(-T_TRUE[1], np.hypot(T_TRUE[0], T_TRUE[2])))))


if __name__ == "__main__":
    main()
