#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机甲杯 2027 · 算法考核 · 任务④ 视觉节点（仿真）

作用：
    订阅能量机关状态和枪口位置 → 找到当前「待激活」靶 →
    用官方几何模型算出该靶的世界坐标 → 弹道解算得到云台 yaw/pitch →
    发布到 /vision_to_gimbal，mode=2 时同时开火。

运行（Ubuntu，已 source ROS 2 与仿真工作区）：

    ros2 run robomini_sim 里没有这个节点，直接用 python 跑：

    python3 视觉节点.py --ros-args -p side:=blue

参数：
    side          blue / red（默认 blue）
    bullet_speed  弹速，默认 12.0 m/s（会优先用云台回传的实测弹速）
    fire          true 时 mode=2 开火；false 时只瞄准不开火
    dry_run       true 时只计算不发布（调试用）

依赖：
    robomini_interfaces（消息）、robomini_sim.geometry（官方几何，纯 Python）
"""

import json
import math

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from robomini_interfaces.msg import GimbalToVision, RuneState, VisionToGimbal
from robomini_sim import geometry

MODE_IDLE = 0
MODE_AIM = 1
MODE_AIM_AND_FIRE = 2

TARGET_PENDING = 1


class VisionAimNode(Node):
    def __init__(self):
        super().__init__("robomini_vision_aim")

        self.side = self.declare_parameter("side", "blue").value
        self.base_speed = float(self.declare_parameter("bullet_speed", 12.0).value)
        self.fire_enabled = bool(self.declare_parameter("fire", True).value)
        self.dry_run = bool(self.declare_parameter("dry_run", False).value)

        if self.side not in (geometry.TEAM_BLUE, geometry.TEAM_RED):
            raise ValueError("side 只能是 blue 或 red")

        self.rune_state = None
        self.muzzle = None
        self.speed = self.base_speed
        self._last_log = 0.0

        self.create_subscription(RuneState, "/rune/state", self.on_rune_state, 10)
        self.create_subscription(GimbalToVision, "/gimbal_to_vision", self.on_gimbal, 10)
        self.create_subscription(
            String, "/launcher/%s/state" % self.side, self.on_launcher_state, 10)

        self.pub = self.create_publisher(VisionToGimbal, "/vision_to_gimbal", 10)
        self.create_timer(0.02, self.tick)   # 50 Hz

        self.get_logger().info(
            "视觉节点启动：side=%s fire=%s dry_run=%s"
            % (self.side, self.fire_enabled, self.dry_run))

    # ---------------------------------------------------------------- 订阅

    def on_rune_state(self, msg: RuneState):
        self.rune_state = msg

    def on_gimbal(self, msg: GimbalToVision):
        if msg.bullet_speed > 1e-3:
            self.speed = float(msg.bullet_speed)

    def on_launcher_state(self, msg: String):
        try:
            data = json.loads(msg.data)
            muzzle = data.get("muzzle")
            if muzzle is not None and len(muzzle) == 3:
                self.muzzle = tuple(float(v) for v in muzzle)
        except (ValueError, TypeError):
            pass

    # ---------------------------------------------------------------- 核心

    def find_pending_index(self, states):
        for i, s in enumerate(states):
            if int(s) == TARGET_PENDING:
                return i
        return -1

    def compute_aim(self, target_angles, target_states, muzzle, speed):
        """纯计算：返回 (index, target_xyz, yaw, pitch) 或 None。"""
        idx = self.find_pending_index(target_states)
        if idx < 0:
            return None
        target = geometry.target_position(self.side, float(target_angles[idx]))
        yaw, pitch = geometry.solve_ballistic(self.side, muzzle, target, speed)
        return idx, target, yaw, pitch

    # ---------------------------------------------------------------- 主循环

    def tick(self):
        if self.rune_state is None or self.muzzle is None:
            return

        result = self.compute_aim(
            self.rune_state.target_angles,
            self.rune_state.target_states,
            self.muzzle,
            self.speed,
        )

        msg = VisionToGimbal()
        if result is None:
            msg.mode = MODE_IDLE
            msg.yaw = 0.0
            msg.pitch = 0.0
        else:
            idx, target, yaw, pitch = result
            msg.mode = MODE_AIM_AND_FIRE if self.fire_enabled else MODE_AIM
            msg.yaw = float(yaw)
            msg.pitch = float(pitch)
            msg.yaw_vel = 0.0
            msg.yaw_acc = 0.0
            msg.pitch_vel = 0.0
            msg.pitch_acc = 0.0

            now = self.get_clock().now().nanoseconds * 1e-9
            if now - self._last_log > 1.0:
                self._last_log = now
                self.get_logger().info(
                    "pending=%d  target=(%.2f, %.2f, %.2f)  yaw=%.2f°  pitch=%.2f°"
                    % (idx, target[0], target[1], target[2],
                       math.degrees(yaw), math.degrees(pitch)))

        if not self.dry_run:
            self.pub.publish(msg)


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
