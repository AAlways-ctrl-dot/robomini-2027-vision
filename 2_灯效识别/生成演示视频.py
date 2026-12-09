# -*- coding: utf-8 -*-
"""
任务① 演示视频生成

用程序画一个「模拟能量机关」：5 个靶板绕中心排布，状态随时间按
未激活 → 待激活 → 已激活 推进，同时整个机关缓慢旋转。
每一帧都跑一遍 灯效识别.py，把标注结果直接画进视频。

产出：任务01_灯效识别_演示.mp4（放在本目录）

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
OUT_PATH = os.path.join(HERE, "任务01_灯效识别_演示.mp4")

W, H = 1280, 720
HUB = (640, 360)
RING_R = 210
PLATE_R = 52
FPS = 30
FRAMES = 180

DARK_PLATE = (38, 36, 34)
UNLIT_BAR = (72, 70, 68)
LIT_BAR = (235, 90, 25)     # BGR 亮蓝


def load_recognizer():
    path = os.path.join(HERE, "灯效识别.py")
    spec = importlib.util.spec_from_file_location("light_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bar_polygon(cx, cy, angle_deg, length, width):
    """以 (cx,cy) 为中心、方向 angle_deg（屏幕上）的矩形四个角点。"""
    a = math.radians(angle_deg)
    ux, uy = math.cos(a), math.sin(a)      # 长度方向
    vx, vy = -uy, ux                       # 宽度方向
    hl, hw = length / 2.0, width / 2.0
    pts = []
    for su, sv in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        pts.append((cx + su * hl * ux + sv * hw * vx,
                    cy + su * hl * uy + sv * hw * vy))
    return np.array(pts, dtype=np.int32)


def draw_target(img, center, plate_r, to_hub_deg, state):
    cv2.circle(img, center, plate_r, DARK_PLATE, -1)

    # 十字 4 条灯条的局部方向：上、下、左、右
    local = [-90, 90, 180, 0]
    phi = to_hub_deg + 90.0          # 让「上」那条指向机关中心

    for k, alpha in enumerate(local):
        ang = alpha + phi
        radial = (k == 0)            # 指向中心的那条
        if state == "off":
            color = UNLIT_BAR
        elif state == "pending":
            color = LIT_BAR
        else:                         # active：仅两侧（非径向、非对侧）两条亮
            color = UNLIT_BAR if radial or k == 1 else LIT_BAR

        bar_len = plate_r * 0.52
        bar_w = plate_r * 0.16
        dist = plate_r * 0.36
        bx = center[0] + dist * math.cos(math.radians(ang))
        by = center[1] + dist * math.sin(math.radians(ang))
        poly = bar_polygon(bx, by, ang, bar_len, bar_w)
        cv2.fillPoly(img, [poly], color)


def main():
    rec = load_recognizer()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    tmp = os.path.join(tempfile.gettempdir(), "robomini_task1_demo.mp4")
    writer = cv2.VideoWriter(tmp, fourcc, FPS, (W, H))
    if not writer.isOpened():
        print("[错误] 打不开 VideoWriter")
        return 1

    cycle = [0, 1, 2, 3, 4]
    active = set()
    pending = 0
    change_every = 45          # 每 1.5 秒推进一次

    for frame in range(FRAMES):
        if frame > 0 and frame % change_every == 0:
            active.add(pending)
            remaining = [i for i in cycle if i not in active]
            pending = remaining[0] if remaining else -1
            if pending < 0:
                active.clear()
                pending = 0

        img = np.full((H, W, 3), 196, dtype=np.uint8)
        rotation = frame * 0.6        # 机关整体缓慢旋转（度）

        for i in range(5):
            theta = -90 + i * 72 + rotation
            rad = math.radians(theta)
            cx = HUB[0] + RING_R * math.cos(rad)
            cy = HUB[1] + RING_R * math.sin(rad)
            to_hub = (theta + 180.0) % 360.0

            if i in active:
                state = "active"
            elif i == pending:
                state = "pending"
            else:
                state = "off"
            draw_target(img, (int(cx), int(cy)), PLATE_R, to_hub, state)

        # 画完再识别，把结果叠上去
        vis, results, team = rec.analyze(img, "blue")
        cv2.putText(vis, "frame %d  pending=%d  active=%d/5"
                    % (frame, pending, len(active)),
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2, cv2.LINE_AA)
        writer.write(vis)

    writer.release()
    shutil.move(tmp, OUT_PATH)
    print("已生成：%s" % OUT_PATH)
    print("时长 %.1f 秒，%d 帧，%dx%d" % (FRAMES / FPS, FRAMES, W, H))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
