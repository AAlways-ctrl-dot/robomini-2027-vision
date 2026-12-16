#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机甲杯 2027 · 算法考核 · 任务④ 视觉节点（仿真）

做什么：
    从**相机图像**里找出「待激活」靶（4 条灯全亮的那块），把它的中心反投影到
    世界坐标，再用官方弹道模型算云台 yaw/pitch，发布到 /vision_to_gimbal。

    选靶与开火判定全部来自图像，不读 /rune/state 的 target_states（那是裁判给的真值）。
    /rune/state 只在 select:=truth 的调试模式下才用到。

流程：
    /camera/image_raw ──► 圆检测定位靶板 ──► 数灯条 ──► 4 条亮的即待激活
                                                    │
                                              像素 (u,v)
                                                    ▼
    /gimbal_to_vision(q) ──► 相机姿态 R_cam = R_link · Rz(90°)
    /launcher/<team>/state(muzzle) ──► 相机世界位置 = muzzle + R_link · CAM_OFFSET
                                                    │
                                          射线 ∩ 靶板所在平面 y=axis_y
                                                    ▼
                                          靶心世界坐标 ──► solve_ballistic ──► yaw/pitch
                                                    ▼
                                    /vision_to_gimbal { mode: 1 或 2, yaw, pitch }

参数：
    side          blue / red
    bullet_speed  弹速，默认 12.0 m/s（优先用云台回传的实测弹速）
    fire          true 时开火（mode=2）；false 只瞄准
    dry_run       true 时只算不发（调试）
    select        vision（默认，图像选靶）/ truth（回退到裁判真值，仅调试用）

相机标定（2026-12-13，6 帧最小二乘，重投影 RMS 1.64 px）：
    相机相对枪口的偏移（pitch 链系） = (0.0011, -0.0520, +0.0746) m
    相机光轴 = 枪管轴；图像 u 向右、v 向下

用法：
    python3 视觉节点.py --ros-args -p side:=blue
"""

import json
import math

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from robomini_interfaces.msg import GimbalToVision, RuneState, VisionToGimbal
from robomini_sim import geometry

MODE_IDLE = 0
MODE_AIM = 1
MODE_AIM_AND_FIRE = 2

TARGET_PENDING = 1

# 相机相对枪口（muzzle_link 原点）的偏移，pitch 链坐标系，已标定
CAM_OFFSET = np.array([0.0011, -0.0520, 0.0746])
# 相机系基矢量在 pitch 链系里的表示：Xc=+Y_link, Yc=-X_link, Zc=+Z_link
RZ90 = np.array([[0.0, -1.0, 0.0],
                 [1.0, 0.0, 0.0],
                 [0.0, 0.0, 1.0]])

# 灯条颜色（HSV：蓝方蓝色，红方红色；与 2_灯效识别/灯效识别.py 的 HSV_RANGE 一致）
LIGHT_RANGES = {
    geometry.TEAM_BLUE: [((95, 120, 120), (135, 255, 255))],
    geometry.TEAM_RED: [((0, 120, 90), (10, 255, 255)),
                        ((165, 120, 90), (179, 255, 255))],
}


def msg_to_bgr(msg):
    """把 sensor_msgs/Image 转成 OpenCV 的 BGR。

    桥接出来的是 rgb8（气彩顺序是 R,G,B），直接当 BGR 用会让红蓝对调。
    """
    arr = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width, -1)
    if str(msg.encoding).lower() in ("rgb8", "rgba8"):
        return cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(arr[:, :, :3])


def quat_to_matrix(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class TargetDetector:
    """在相机图像里找靶板，并按亮灯条数量判断状态。"""

    def __init__(self, team, downscale=2):
        self.team = team
        self.ds = downscale
        self.ranges = LIGHT_RANGES.get(team, LIGHT_RANGES[geometry.TEAM_BLUE])

    def light_mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = None
        for lo, hi in self.ranges:
            m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        return mask

    def detect(self, bgr):
        """返回 [(cx, cy, r, bars), ...]，坐标为原图像素。"""
        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (w // self.ds, h // self.ds), interpolation=cv2.INTER_AREA)
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        circles = cv2.HoughCircles(
            gray_small, cv2.HOUGH_GRADIENT, dp=1.2,
            minDist=int(160 / self.ds), param1=110, param2=30,
            minRadius=int(45 / self.ds), maxRadius=int(80 / self.ds))
        if circles is None:
            return []

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lit = self.light_mask(bgr)
        out = []
        for x, y, r in np.round(circles[0]).astype(int):
            X, Y, R = int(x * self.ds), int(y * self.ds), int(r * self.ds)
            if X - R < 0 or Y - R < 0 or X + R >= w or Y + R >= h:
                continue          # 压在画面边缘的不要，半径会算歪
            # 靶板是深色圆盘
            yy, xx = np.ogrid[:h, :w]
            inside = (xx - X) ** 2 + (yy - Y) ** 2 <= (0.78 * R) ** 2
            if gray[inside].mean() > 80.0:
                continue
            roi = lit[Y - R:Y + R, X - R:X + R]
            cnts, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            bars = sum(1 for c in cnts if cv2.contourArea(c) > 30)
            out.append((float(X), float(Y), float(R), bars))
        return out

    @staticmethod
    def find_pending(plates):
        """4 条灯全亮 = 待激活；多个候选取最靠近画面中心的。"""
        cands = [p for p in plates if p[3] == 4]
        if not cands:
            return None
        return min(cands, key=lambda p: (p[0] - 640.0) ** 2 + (p[1] - 360.0) ** 2)


class VisionAimNode(Node):
    def __init__(self):
        super().__init__("robomini_vision_aim")

        self.side = self.declare_parameter("side", "blue").value
        self.base_speed = float(self.declare_parameter("bullet_speed", 12.0).value)
        self.fire_enabled = bool(self.declare_parameter("fire", True).value)
        self.dry_run = bool(self.declare_parameter("dry_run", False).value)
        self.select_mode = str(self.declare_parameter("select", "vision").value)

        if self.side not in (geometry.TEAM_BLUE, geometry.TEAM_RED):
            raise ValueError("side 只能是 blue 或 red")

        rune = geometry.RUNES[self.side]
        self.plane_y = float(rune["axis"][1])       # 靶板中心所在的平面 y = axis_y
        self.detector = TargetDetector(self.side)

        self.intrinsics = None                       # (fx, fy, cx, cy)
        self.image = None
        self.image_stamp = 0.0
        self.rune_state = None
        self.muzzle = None
        self.R_link = np.eye(3)
        self.speed = self.base_speed

        self.last_detect = 0.0
        self.last_seen = 0.0                         # 最近一次看到待激活靶的时刻
        self.detected_count = 0
        self.reacquire_until = 0.0
        self.target_world = None
        self.last_log = 0.0

        # 开火节流：两发之间留间隔（盖住飞行时间 + 图像/裁判刷新延迟，避免连射打空靶）
        self._last_fire = -1e9
        self._refire_gap = 0.5
        self._track = []                  # [(t, theta)] 同一块靶在圆周上的角度历史
        self._fire_theta = None           # 上次开火时该靶的角度
        self._fire_time = -1e9
        self._same_target_hold = 1.2
        self._omega = 0.0                 # 机关角速度估计（rad/s），由图像序列估出
        self._latency = 0.05              # 额外补偿的固定延迟（传输/处理）
        self.gimbal_yaw = None
        self.gimbal_pitch = None
        self._align_tol = math.radians(0.8)          # 云台与目标角的允许偏差

        self.create_subscription(Image, "/camera/image_raw", self.on_image, 5)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_camera_info, 5)
        self.create_subscription(GimbalToVision, "/gimbal_to_vision", self.on_gimbal, 20)
        self.create_subscription(
            String, "/launcher/%s/state" % self.side, self.on_launcher_state, 10)
        if self.select_mode == "truth":
            self.create_subscription(RuneState, "/rune/state", self.on_rune_state, 10)

        self.pub = self.create_publisher(VisionToGimbal, "/vision_to_gimbal", 10)
        self.create_timer(0.02, self.tick)          # 50 Hz

        self.get_logger().info(
            "视觉节点启动：side=%s select=%s fire=%s dry_run=%s"
            % (self.side, self.select_mode, self.fire_enabled, self.dry_run))

    # ---------------------------------------------------------------- 订阅

    def on_image(self, msg):
        self.image = msg_to_bgr(msg)
        self.image_stamp = self.get_clock().now().nanoseconds * 1e-9

    def on_camera_info(self, msg):
        self.intrinsics = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_gimbal(self, msg):
        if msg.bullet_speed > 1e-3:
            self.speed = float(msg.bullet_speed)
        self.R_link = quat_to_matrix(*msg.q)         # IMU 四元数 w,x,y,z
        self.gimbal_yaw = float(msg.yaw)             # 云台实测角，用于「对准才开火」
        self.gimbal_pitch = float(msg.pitch)

    def on_rune_state(self, msg):
        self.rune_state = msg

    def on_launcher_state(self, msg):
        try:
            muzzle = json.loads(msg.data).get("muzzle")
            if muzzle is not None and len(muzzle) == 3:
                self.muzzle = np.array([float(v) for v in muzzle])
        except (ValueError, TypeError):
            pass

    # ---------------------------------------------------------------- 图像 → 世界

    def pixel_to_world(self, u, v):
        """把像素点反投影成世界坐标：射线与靶板平面 y=axis_y 求交。"""
        if self.intrinsics is None or self.muzzle is None:
            return None
        fx, fy, cx, cy = self.intrinsics
        R_cam = self.R_link @ RZ90
        cam = self.muzzle + self.R_link @ CAM_OFFSET
        d_cam = np.array([1.0, -(u - cx) / fx, -(v - cy) / fy])
        d_world = R_cam @ d_cam
        if abs(d_world[1]) < 1e-6:
            return None
        t = (self.plane_y - cam[1]) / d_world[1]
        if t <= 0.0:
            return None                              # 平面在相机背后
        return cam + t * d_world

    def ring_center(self):
        axis = geometry.RUNES[self.side]["axis"]
        return np.array([axis[0], axis[1], axis[2]])

    # ---------------------------------------------------------------- 主循环

    def tick(self):
        if self.image is None or self.muzzle is None or self.intrinsics is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9

        # 识别节流：10 Hz（圆检测约 10~25 ms）
        if now - self.last_detect > 0.1:
            self.last_detect = now
            plates = self.detector.detect(self.image)
            pending = self.detector.find_pending(plates)
            if pending is not None:
                world = self.pixel_to_world(pending[0], pending[1])
                if world is not None:
                    self.target_world = world
                    self.last_seen = now
                    self.detected_count += 1
                    self._update_track(world, now)

        msg = VisionToGimbal()
        msg.yaw_vel = msg.yaw_acc = msg.pitch_vel = msg.pitch_acc = 0.0

        fresh = (self.target_world is not None) and (now - self.last_seen < 0.4)
        if not fresh:
            # 视野里没有待激活靶 → 回到机关中心重新找
            if now > self.reacquire_until:
                self.reacquire_until = now + 0.8
                self.get_logger().info("视野内没有待激活靶，转向机关中心重新搜索")
            yaw, pitch = geometry.solve_ballistic(
                self.side, self.muzzle, self.ring_center(), self.speed)
            msg.mode = MODE_AIM
            msg.yaw, msg.pitch = float(yaw), float(pitch)
        else:
            aim_point = self._lead_point(now)
            yaw, pitch = geometry.solve_ballistic(
                self.side, self.muzzle, aim_point, self.speed)
            allow = self._may_fire(now) and self._aligned(yaw, pitch)
            msg.mode = MODE_AIM_AND_FIRE if (self.fire_enabled and allow) else MODE_AIM
            msg.yaw, msg.pitch = float(yaw), float(pitch)
            if allow:
                self._last_fire = now
                self._fire_time = now
                self._fire_theta = self._track[-1][1] if self._track else None

            if now - self.last_log > 1.0:
                self.last_log = now
                dist = float(np.linalg.norm(self.target_world - self.muzzle))
                self.get_logger().info(
                    "靶心=(%.2f, %.2f, %.2f) 距离=%.2f m  yaw=%.2f°  pitch=%.2f°  识别次数=%d"
                    % (self.target_world[0], self.target_world[1], self.target_world[2],
                       dist, math.degrees(yaw), math.degrees(pitch), self.detected_count))

        if not self.dry_run:
            self.pub.publish(msg)

    def _update_track(self, world, now):
        """记录靶心在圆周上的角度，用来估计机关角速度。"""
        axis = self.ring_center()
        theta = math.atan2(world[2] - axis[2], world[0] - axis[0])
        if self._track:
            t_prev, th_prev = self._track[-1]
            if now - t_prev > 0.6 or abs(math.atan2(math.sin(theta - th_prev),
                                                   math.cos(theta - th_prev))) > 0.5:
                self._track = []          # 换靶或断档，重新开始
        self._track.append((now, theta))
        if len(self._track) > 10:
            self._track.pop(0)
        if len(self._track) >= 3:
            (t0, th0), (t1, th1) = self._track[0], self._track[-1]
            dt = t1 - t0
            if dt > 0.05:
                dth = math.atan2(math.sin(th1 - th0), math.cos(th1 - th0))
                if abs(dth) < math.pi:      # 超过半圈的跳变视为换靶，不当转速
                    self._omega = 0.7 * self._omega + 0.3 * (dth / dt)

    def _lead_point(self, now):
        """按角速度和「图像延迟 + 弹丸飞行时间」把瞄准点往前推。"""
        if not self._track or abs(self._omega) < 0.05:
            return self.target_world
        axis = self.ring_center()
        theta = self._track[-1][1]
        dist = float(np.linalg.norm(self.target_world - self.muzzle))
        t_flight = dist / max(self.speed, 1e-3)
        image_age = max(0.0, now - self.image_stamp) + self._latency
        theta_pred = theta + self._omega * (image_age + t_flight)
        radius = geometry.TARGET_RADIUS
        return np.array([axis[0] + radius * math.cos(theta_pred),
                         axis[1],
                         axis[2] + radius * math.sin(theta_pred)])

    def _aligned(self, yaw_cmd, pitch_cmd):
        """云台是否已经转到目标角：没对准就开火会打到上一块靶上。"""
        if self.gimbal_yaw is None:
            return False
        dyaw = math.atan2(math.sin(yaw_cmd - self.gimbal_yaw), math.cos(yaw_cmd - self.gimbal_yaw))
        dpitch = pitch_cmd - self.gimbal_pitch
        return abs(dyaw) < self._align_tol and abs(dpitch) < self._align_tol

    def _may_fire(self, now):
        """是否允许开火：两发之间至少间隔 _refire_gap。

        不使用 /rune/hit 之类的命中反馈——弹道正确时不需要它，
        而且那样就不算「只看图像」了。
        """
        if now - self._last_fire < self._refire_gap:
            return False
        # 已经打过这块靶就等它被裁判判掉：按角度比对（靶在转，不能按坐标）
        if (self._fire_theta is not None and self._track
                and now - self._fire_time < self._same_target_hold):
            theta_now = self._track[-1][1]
            theta_expect = self._fire_theta + self._omega * (now - self._fire_time)
            if abs(math.atan2(math.sin(theta_now - theta_expect),
                              math.cos(theta_now - theta_expect))) < 0.12:
                return False
        return True


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = VisionAimNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
