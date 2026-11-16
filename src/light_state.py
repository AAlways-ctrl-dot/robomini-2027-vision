# -*- coding: utf-8 -*-
"""
机甲杯 2027 · 算法考核 · 任务①
识别能量机关「待激活 / 已激活」灯效，并在图像中标注（10 分）

判据（规则手册 5.5.4 / 图5-1）：
    未激活（未选中）  4 条灯条全灭
    待激活            4 条灯条全亮
    已激活            仅垂直于支臂的两条（切向）亮，指向中心的那条灭

用法：
    python src/light_state.py 图片路径 [--team auto|blue|red] [--save 输出路径]

不带 --save 时，结果保存到 output/<原名>_light.png
"""

import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# HSV 阈值（OpenCV 的 H 范围是 0~179）
HSV_RANGE = {
    "blue": [((95, 120, 120), (135, 255, 255))],
    "red": [((0, 120, 90), (10, 255, 255)),
            ((165, 120, 90), (179, 255, 255))],
}

LABEL_COLOR = {
    "待激活": (0, 255, 0),
    "已激活": (0, 200, 255),
    "未激活": (160, 160, 160),
}


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def read_image(path):
    """中文路径安全读图。"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(img, path):
    """中文路径安全写图。"""
    ensure_dir(os.path.dirname(path))
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(path)
    return ok


def find_plates(img):
    """找出所有靶板圆盘：靶板是深色圆盘，在 HSV 的 V（明度）上很低。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]

    mask = (v < 80).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = img.shape[:2]
    min_area = (min(h, w) * 0.05) ** 2 * np.pi
    plates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        circularity = 4 * np.pi * area / (peri * peri)
        if circularity < 0.55:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        if r < min(h, w) * 0.03:
            continue
        plates.append((int(cx), int(cy), int(r)))
    return plates


def count_bars(img, cx, cy, r, team):
    """统计圆盘内亮起的灯条数量。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    mask = np.zeros(img.shape[:2], np.uint8)
    for lo, hi in HSV_RANGE[team]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))

    # 只保留圆盘内部的像素
    circle = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(circle, (cx, cy), int(r * 0.95), 255, -1)
    mask &= circle

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_bar = np.pi * (r * 0.04) ** 2
    centers = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_bar:
            continue
        m = cv2.moments(cnt)
        if m["m00"] == 0:
            continue
        centers.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
    return centers


def decide(n_bars):
    if n_bars >= 3:
        return "待激活"
    if n_bars == 2:
        return "已激活"
    return "未激活"


def pick_team(img, team):
    """auto 模式下，看全图哪种颜色更亮更饱和，就按哪种算。"""
    if team != "auto":
        return team
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    scores = {}
    for name, ranges in HSV_RANGE.items():
        m = np.zeros(img.shape[:2], np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        scores[name] = int(m.sum())
    return "blue" if scores["blue"] >= scores["red"] else "red"


def analyze(img, team="auto"):
    team = pick_team(img, team)
    vis = img.copy()
    plates = find_plates(img)
    results = []
    for (cx, cy, r) in plates:
        centers = count_bars(img, cx, cy, r, team)
        state = decide(len(centers))
        results.append({"center": (cx, cy), "r": r,
                        "n_bars": len(centers), "state": state})

        color = LABEL_COLOR[state]
        cv2.circle(vis, (cx, cy), r, color, 3)
        for (bx, by) in centers:
            cv2.circle(vis, (int(bx), int(by)), 5, (0, 255, 255), -1)

        label = "%s (%d)" % (state, len(centers))
        cv2.putText(vis, label, (cx - r, cy - r - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return vis, results, team


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--team", default="auto", choices=["auto", "blue", "red"])
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    img = read_image(args.image)
    if img is None:
        print("[错误] 读不到图片：%s" % args.image)
        return 1

    vis, results, team = analyze(img, args.team)

    out = args.save or os.path.join(
        ROOT, "output",
        os.path.splitext(os.path.basename(args.image))[0] + "_light.png")
    write_image(vis, out)

    print("队伍灯色：%s    靶板数：%d" % (team, len(results)))
    for i, r in enumerate(results, 1):
        print("  #%d 圆心(%d,%d) 半径%d  亮条%d  ->  %s"
              % (i, r["center"][0], r["center"][1], r["r"],
                 r["n_bars"], r["state"]))
    print("标注图：%s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
