# -*- coding: utf-8 -*-
"""
机甲杯 2027 · 算法考核 · 任务③
解算待激活靶的位姿，并计算枪管由当前朝向瞄准目标所需的转角（10 分）

思路（三步）：
    1. 在图像里找到「待激活」那块靶板（4 条灯全亮的那块），拿到它的四个角点
    2. 靶板实际是边长 0.195 m 的正方形，用 solvePnP 由「图像角点 + 真实尺寸」
       反解出靶板相对相机的位姿（旋转 rvec + 平移 tvec）
    3. 由 tvec 算出相机（= 枪管方向）需要转多少偏航 / 俯仰才能对准靶心

相机坐标系约定（OpenCV）：
    x 向右、y 向下、z 向前（沿枪管）

用法：
    python 位姿解算.py 图片路径 [--fx 900 --fy 900 --cx 640 --cy 360]

不给内参时用一组演示值（1280x720、焦距 900）。
真实使用时请填相机标定值，或从相机 ROS 话题 /camera/camera_info 读取。
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "结果")

PLATE_SIZE = 0.195          # m，靶板边长（规则手册 图4-9：Ø195）
HSV_RANGE = {
    "blue": [((95, 120, 120), (135, 255, 255))],
    "red": [((0, 120, 90), (10, 255, 255)),
            ((165, 120, 90), (179, 255, 255))],
}


# ---------------------------------------------------------------- 基础工具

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


def pick_team(img, team="auto"):
    if team != "auto":
        return team
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    score = {}
    for name, ranges in HSV_RANGE.items():
        m = np.zeros(img.shape[:2], np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        score[name] = int(m.sum())
    return "blue" if score["blue"] >= score["red"] else "red"


def order_quad(pts):
    """把 4 个角点排成 左上、右上、右下、左下。"""
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


# ---------------------------------------------------------------- 找靶板

def count_bars(hsv, cx, cy, r, team):
    """
    数亮条：按「角度扇区」统计，而不是数连通块。

    原因：画面小或透视斜的时候，4 条灯条会在中心粘成一整块，
    数连通块会得到 1；但它们的角度方向依然分开，按角度分扇区就稳定了。
    """
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HSV_RANGE[team]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0

    dx = xs.astype(np.float32) - cx
    dy = ys.astype(np.float32) - cy
    dist = np.hypot(dx, dy)

    # 只保留圆盘内、且离靶心有一点点距离的像素（避开中心粘连处）
    keep = (dist > r * 0.20) & (dist < r * 0.85)
    if not np.any(keep):
        return 0

    ang = (np.degrees(np.arctan2(dy[keep], dx[keep])) + 360.0) % 360.0
    hist = np.bincount(ang.astype(np.int32) % 360, minlength=360).astype(np.float64)

    # 环形平滑，压掉边缘噪点
    pad = np.r_[hist[-4:], hist, hist[:4]]
    hist = np.convolve(pad, np.ones(9) / 9.0, mode="same")[4:364]

    if hist.max() <= 0:
        return 0

    # 数「峰值」：每条灯条在角度直方图上是一个峰，比数连续段更抗噪
    thr = hist.max() * 0.40
    peaks = []
    for i in range(360):
        if hist[i] >= thr and hist[i] >= hist[(i - 1) % 360] and hist[i] >= hist[(i + 1) % 360]:
            peaks.append(i)

    # 相隔不到 20° 的峰合并成一个（同一条灯条被噪声劈成两个峰的情况）
    peaks.sort()
    merged = []
    for p in peaks:
        if not merged:
            merged.append(p)
            continue
        if p - merged[-1] < 20:
            continue
        merged.append(p)
    # 首尾相接的情况
    if len(merged) > 1 and (360 - merged[-1]) + merged[0] < 20:
        merged.pop()

    return len(merged)


def find_pending_plate(img, team="auto"):
    """
    找出所有靶板，返回「待激活」那块：
        (quad, center, radius, info)
    找不到就返回 None。
    """
    team = pick_team(img, team)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]

    mask = (v < 80).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = img.shape[:2]
    min_area = (min(h, w) * 0.03) ** 2 * np.pi

    best = None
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
        if r < min(h, w) * 0.02:
            continue
        n_bars = count_bars(hsv, cx, cy, r, team)

        # 角点：优先用 approxPolyDP 取真实四边形（透视下比 minAreaRect 准得多）
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            quad = order_quad(approx.reshape(4, 2))
        else:
            rect = cv2.minAreaRect(cnt)
            quad = order_quad(cv2.boxPoints(rect))
        info = {"center": (int(cx), int(cy)), "r": int(r),
                "n_bars": n_bars, "fallback": False}
        if n_bars >= 3:          # 待激活：4 条全亮
            return quad, info, team
        if best is None:
            # 画面里没有任何「4 条灯全亮」的靶：退而解算这一块，但必须明确标出来，
            # 不能悄悄把它当成待激活靶交出去（任务③要解的就是待激活靶）。
            info["fallback"] = True
            best = (quad, info, team)
    return best


# ---------------------------------------------------------------- 位姿解算

def solve_pose(quad, camera_matrix, dist_coeffs=None):
    """由靶板四角点反解位姿，返回 (rvec, tvec)。"""
    half = PLATE_SIZE / 2.0
    # 与 order_quad 的 左上/右上/右下/左下 一一对应（靶板平面 z=0）
    obj = np.array([
        [-half, -half, 0.0],
        [half, -half, 0.0],
        [half, half, 0.0],
        [-half, half, 0.0],
    ], dtype=np.float32)

    if dist_coeffs is None:
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        obj, quad.astype(np.float64), camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, None
    return rvec, tvec


def angles_from_tvec(tvec):
    """
    由靶心在相机系中的坐标算所需转角。
        yaw   : 向右为正（绕 y 轴）
        pitch : 向上为正（绕 x 轴）
    """
    x, y, z = [float(v) for v in tvec.ravel()]
    if z <= 0:
        return None, None
    yaw = math.degrees(math.atan2(x, z))
    pitch = math.degrees(math.atan2(-y, math.hypot(x, z)))
    return yaw, pitch


# ---------------------------------------------------------------- 主流程

def analyze(img, camera_matrix, dist_coeffs=None, team="auto"):
    found = find_pending_plate(img, team)
    if found is None:
        return None
    quad, info, team = found

    rvec, tvec = solve_pose(quad, camera_matrix, dist_coeffs)
    if rvec is None:
        return None
    yaw, pitch = angles_from_tvec(tvec)

    return {
        "quad": quad, "info": info, "team": team,
        "rvec": rvec, "tvec": tvec,
        "yaw": yaw, "pitch": pitch,
    }


def draw(img, res):
    vis = img.copy()
    if res is None:
        cv2.putText(vis, "NO TARGET", (30, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 0, 255), 3, cv2.LINE_AA)
        return vis

    quad = res["quad"].astype(np.int32)
    fallback = bool(res["info"].get("fallback"))
    cv2.polylines(vis, [quad], True, (0, 165, 255) if fallback else (0, 255, 0), 3)
    if fallback:
        cv2.putText(vis, "NO PENDING TARGET (FALLBACK)", (30, 660),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2, cv2.LINE_AA)

    # 画靶板坐标系（x 红 / y 绿 / z 蓝），长度 0.08 m
    axis = np.float32([[0.08, 0, 0], [0, 0.08, 0], [0, 0, 0.08], [0, 0, 0]])
    pts2d, _ = cv2.projectPoints(axis, res["rvec"], res["tvec"],
                                 CAMERA_MATRIX, DIST_COEFFS)
    pts2d = pts2d.reshape(-1, 2).astype(int)
    o = tuple(pts2d[3])
    cv2.line(vis, o, tuple(pts2d[0]), (0, 0, 255), 3)
    cv2.line(vis, o, tuple(pts2d[1]), (0, 255, 0), 3)
    cv2.line(vis, o, tuple(pts2d[2]), (255, 0, 0), 3)

    t = res["tvec"].ravel()
    lines = [
        "yaw  = %+.2f deg" % res["yaw"],
        "pitch= %+.2f deg" % res["pitch"],
        "dist = %.3f m" % float(np.linalg.norm(t)),
        "xyz  = (%.3f, %.3f, %.3f) m" % (t[0], t[1], t[2]),
    ]
    for i, s in enumerate(lines):
        cv2.putText(vis, s, (30, 60 + i * 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
    return vis


CAMERA_MATRIX = None
DIST_COEFFS = None


def main():
    global CAMERA_MATRIX, DIST_COEFFS

    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--fx", type=float, default=900.0)
    ap.add_argument("--fy", type=float, default=900.0)
    ap.add_argument("--cx", type=float, default=None)
    ap.add_argument("--cy", type=float, default=None)
    ap.add_argument("--team", default="auto", choices=["auto", "blue", "red"])
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    img = read_image(args.image)
    if img is None:
        print("[错误] 读不到图片：%s" % args.image)
        return 1

    h, w = img.shape[:2]
    cx = args.cx if args.cx is not None else w / 2.0
    cy = args.cy if args.cy is not None else h / 2.0
    CAMERA_MATRIX = np.array([[args.fx, 0, cx],
                              [0, args.fy, cy],
                              [0, 0, 1]], dtype=np.float64)
    DIST_COEFFS = np.zeros((5, 1), dtype=np.float64)

    res = analyze(img, CAMERA_MATRIX, DIST_COEFFS, args.team)
    vis = draw(img, res)

    out = args.save or os.path.join(
        OUT_DIR, os.path.splitext(os.path.basename(args.image))[0] + "_位姿结果.png")
    write_image(vis, out)

    if res is None:
        print("[结果] 没找到靶板")
    else:
        t = res["tvec"].ravel()
        if res["info"].get("fallback"):
            print("[警告] 画面里没有「4 条灯全亮」的待激活靶，")
            print("       下面是退而求其次的靶板位姿，不代表它是待激活靶")
        print("队伍灯色：%s" % res["team"])
        print("靶板像素中心：(%.0f, %.0f)  亮条 %d 条"
              % (res["info"]["center"][0], res["info"]["center"][1],
                 res["info"]["n_bars"]))
        print("靶心相机坐标：x=%.3f  y=%.3f  z=%.3f m" % (t[0], t[1], t[2]))
        print("距离：%.3f m" % float(np.linalg.norm(t)))
        print("所需转角：yaw = %+.2f°   pitch = %+.2f°" % (res["yaw"], res["pitch"]))
    print("结果图：%s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
