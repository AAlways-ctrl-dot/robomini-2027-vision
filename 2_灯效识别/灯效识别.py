# -*- coding: utf-8 -*-
"""
机甲杯 2027 · 算法考核 · 任务①
识别能量机关「待激活 / 已激活」灯效，并在图像中标注（10 分）

判据（规则手册 5.5.4 / 图5-1）：
    未激活（未选中）  4 条灯条全灭
    待激活            4 条灯条全亮
    已激活            仅垂直于支臂的两条（切向）亮，指向中心的那条灭

用法：
    python 灯效识别.py 图片路径 [--team auto|blue|red] [--save 输出路径]

不带 --save 时，结果保存到本目录下的「识别结果」文件夹。
"""

import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "识别结果")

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
    """
    按「角度峰值」数亮条，返回 (数量, 峰值位置列表)。

    为什么不数连通块：
        画面小或透视斜的时候，4 条灯条会在中心粘成一整块，数连通块只会得到 1。
        但它们的角度方向依然是分开的，所以按角度分扇区数峰值更稳。
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    mask = np.zeros(img.shape[:2], np.uint8)
    for lo, hi in HSV_RANGE[team]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, []

    dx = xs.astype(np.float32) - cx
    dy = ys.astype(np.float32) - cy
    dist = np.hypot(dx, dy)

    # 只看圆盘内、且离靶心有一点距离的像素（避开中心粘连处）
    keep = (dist > r * 0.20) & (dist < r * 0.85)
    if not np.any(keep):
        return 0, []

    ang = (np.degrees(np.arctan2(dy[keep], dx[keep])) + 360.0) % 360.0
    hist = np.bincount(ang.astype(np.int32) % 360, minlength=360).astype(np.float64)

    # 环形平滑，压掉边缘噪点
    pad = np.r_[hist[-4:], hist, hist[:4]]
    hist = np.convolve(pad, np.ones(9) / 9.0, mode="same")[4:364]

    if hist.max() <= 0:
        return 0, []

    thr = hist.max() * 0.40
    peaks = [i for i in range(360)
             if hist[i] >= thr and hist[i] >= hist[i - 1] and hist[i] >= hist[(i + 1) % 360]]

    peaks.sort()
    merged = []
    for p in peaks:
        if not merged:
            merged.append(p)
        elif p - merged[-1] >= 20:
            merged.append(p)
    if len(merged) > 1 and (360 - merged[-1]) + merged[0] < 20:
        merged.pop()

    pts = []
    for p in merged:
        rad = np.radians(p)
        pts.append((cx + r * 0.55 * np.cos(rad), cy + r * 0.55 * np.sin(rad)))
    return len(merged), pts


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


def plate_brightness(img, cx, cy, r):
    """靶板圆内的平均明度，用来识别「机关轴心盘」这种亮很多的圆盘。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    h, w = v.shape
    y0, y1 = max(0, cy - r), min(h, cy + r)
    x0, x1 = max(0, cx - r), min(w, cx + r)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    patch = v[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    if not np.any(inside):
        return 0.0
    return float(patch[inside].mean())


def analyze(img, team="auto"):
    team = pick_team(img, team)
    vis = img.copy()
    plates = find_plates(img)

    # 先算每个圆盘的信息
    raw = []
    for (cx, cy, r) in plates:
        n_bars, bar_pts = count_bars(img, cx, cy, r, team)
        raw.append({
            "center": (cx, cy), "r": r, "n_bars": n_bars,
            "bar_pts": bar_pts,
            "brightness": plate_brightness(img, cx, cy, r),
        })

    # 过滤机关轴心盘：没有亮条、又明显比其它靶板亮的圆盘
    if raw:
        med = float(np.median([it["brightness"] for it in raw]))
        filtered = []
        for it in raw:
            if (it["n_bars"] == 0 and med > 0
                    and it["brightness"] > 60.0 and it["brightness"] > 1.5 * med):
                continue
            filtered.append(it)
        raw = filtered

    results = []
    for it in raw:
        cx, cy = it["center"]
        r = it["r"]
        n_bars = it["n_bars"]
        bar_pts = it["bar_pts"]
        state = decide(n_bars)
        results.append({"center": (cx, cy), "r": r,
                        "n_bars": n_bars, "state": state})

        color = LABEL_COLOR[state]
        cv2.circle(vis, (cx, cy), r, color, 3)
        for (bx, by) in bar_pts:
            cv2.circle(vis, (int(bx), int(by)), 5, (0, 255, 255), -1)

        label = "%s (%d)" % (state, n_bars)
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
        OUT_DIR,
        os.path.splitext(os.path.basename(args.image))[0] + "_识别结果.png")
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
