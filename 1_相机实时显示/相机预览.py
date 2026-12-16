# -*- coding: utf-8 -*-
"""
机甲杯 2027 · 算法考核 · 任务②
调用相机并实时显示相机画面（10 分）

运行：
    直接双击本目录下的「双击运行.bat」

按键：
    q / Esc  退出
    s        保存一张截图到「截图与录像」文件夹
    r        开始 / 停止录像（mp4）到「截图与录像」文件夹
"""

import os
import sys
import time

import cv2
import numpy as np

CAM_INDEX = 0
WIDTH, HEIGHT = 1280, 720

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP_DIR = os.path.join(HERE, "截图与录像")


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def open_camera(index=CAM_INDEX):
    """按 DSHOW -> 默认 的顺序尝试打开相机，返回 VideoCapture 或 None。"""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
                return cap
            cap.release()
    return None


def save_png(img, path):
    """中文路径安全写图（cv2.imwrite 在中文路径下会静默失败）。"""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return False
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True


def draw_hud(frame, fps, recording):
    text = "FPS %.1f   %dx%d" % (fps, frame.shape[1], frame.shape[0])
    cv2.putText(frame, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2, cv2.LINE_AA)
    if recording:
        cv2.circle(frame, (frame.shape[1] - 30, 30), 10, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (frame.shape[1] - 100, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)


def main():
    ensure_dir(SNAP_DIR)

    cap = open_camera()
    if cap is None:
        print("[错误] 打不开相机，请检查：")
        print("  1. 摄像头是否被其他程序占用（微信 / 腾讯会议 / 浏览器）")
        print("  2. Windows 设置 → 隐私和安全性 → 相机 → 允许桌面应用访问")
        return 1

    writer = None
    recording = False
    shot_no = 0
    frame_no = 0
    t0 = time.time()
    fps = 0.0

    print("[就绪] 按 q 退出，s 截图，r 录像")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[警告] 读帧失败，退出")
            break

        frame_no += 1
        elapsed = time.time() - t0
        if elapsed > 0.5:
            fps = frame_no / elapsed

        draw_hud(frame, fps, recording)
        cv2.imshow("Camera Preview", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("s"):
            shot_no += 1
            path = os.path.join(SNAP_DIR, "shot_%02d.png" % shot_no)
            ok2 = save_png(frame, path)
            print("[截图] %s %s" % (path, "成功" if ok2 else "失败"))
        if key == ord("r"):
            if not recording:
                name = "record_%s.mp4" % time.strftime("%Y%m%d_%H%M%S")
                path = os.path.join(SNAP_DIR, name)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(path, fourcc, 25.0,
                                         (frame.shape[1], frame.shape[0]))
                if writer.isOpened():
                    recording = True
                    print("[录像] 开始 -> %s" % path)
                else:
                    writer = None
                    print("[录像] 失败：无法创建 mp4 编码器")
            else:
                recording = False
                if writer is not None:
                    writer.release()
                    writer = None
                print("[录像] 停止 -> %s (%d KB)"
                      % (path, os.path.getsize(path) // 1024))

        if writer is not None and recording:
            writer.write(frame)

    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print("[退出] 共处理 %d 帧" % frame_no)
    return 0


if __name__ == "__main__":
    sys.exit(main())
