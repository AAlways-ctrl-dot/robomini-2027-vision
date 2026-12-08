# -*- coding: utf-8 -*-
"""
任务④ 离线自检（不需要 ROS，不需要 Ubuntu）

做法：直接调用仿真仓库里的官方几何 geometry.py，
对蓝/红两方、多个机关角度、每一个待激活靶，算一遍 yaw/pitch，
然后按同样的物理模型「发射一颗球」，看它能不能穿过靶心。

判据：脱靶距离 < 1 mm 即认为弹道解算链路正确。

用法：
    python 自检.py
"""

import importlib.util
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_GEOMETRY = os.path.abspath(os.path.join(
    HERE, "..", "仿真环境", "robomini_sim", "ros2_ws", "src",
    "robomini_sim", "robomini_sim", "geometry.py"))
GRAVITY = 9.81
SPEED = 12.0


def load_geometry(path):
    spec = importlib.util.spec_from_file_location("robomini_geometry", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rotate_vector(q, v):
    """用四元数 (x,y,z,w) 旋转三维向量。"""
    qx, qy, qz, qw = q
    vx, vy, vz = v
    # t = 2 * cross(q_vec, v)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    # v' = v + qw * t + cross(q_vec, t)
    rx = vx + qw * tx + (qy * tz - qz * ty)
    ry = vy + qw * ty + (qz * tx - qx * tz)
    rz = vz + qw * tz + (qx * ty - qy * tx)
    return rx, ry, rz


def simulate_shot(geometry, team, muzzle, yaw, pitch, target, speed=SPEED):
    """按同样的物理模型发一颗球，返回与靶心的最近距离（m）。"""
    q = geometry.muzzle_quaternion(team, yaw, pitch)
    d = rotate_vector(q, (0.0, 1.0, 0.0))
    dx, dy, dz = d
    h = math.hypot(dx, dy)
    if h < 1e-9:
        return float("inf")

    # 到目标水平距离
    tx = float(target[0]) - float(muzzle[0])
    ty = float(target[1]) - float(muzzle[1])
    tz = float(target[2]) - float(muzzle[2])
    D = math.hypot(tx, ty)

    v_h = speed * h
    v_z = speed * dz
    if v_h < 1e-9:
        return float("inf")

    t = D / v_h
    x = float(muzzle[0]) + speed * dx * t
    y = float(muzzle[1]) + speed * dy * t
    z = float(muzzle[2]) + v_z * t - 0.5 * GRAVITY * t * t

    return math.sqrt((x - target[0]) ** 2 + (y - target[1]) ** 2 + (z - target[2]) ** 2)


def main():
    if not os.path.exists(SIM_GEOMETRY):
        print("[错误] 找不到仿真仓库的 geometry.py：%s" % SIM_GEOMETRY)
        return 1

    geometry = load_geometry(SIM_GEOMETRY)
    print("已加载官方几何：%s" % SIM_GEOMETRY)
    print("靶板边长 %.3f m，轨迹半径 %.3f m，轴心高 %.3f m\n"
          % (geometry.TARGET_PLATE_SIZE, geometry.TARGET_RADIUS, geometry.AXIS_HEIGHT))

    worst = 0.0
    worst_case = None
    cases = 0

    for team in (geometry.TEAM_BLUE, geometry.TEAM_RED):
        launcher_xy = geometry.RUNES[team]["launcher_xy"]
        table_z = geometry.RUNES[team]["table_z"]
        muzzle = (launcher_xy[0], launcher_xy[1], table_z + 0.15)   # 枪口约高台面 15 cm

        for hub in (0.0, 0.35, 0.7, 1.05):
            angles = geometry.target_angles(team, hub)
            for pending in range(geometry.TARGET_COUNT):
                target = geometry.target_position(team, angles[pending])
                yaw, pitch = geometry.solve_ballistic(team, muzzle, target, SPEED)
                miss = simulate_shot(geometry, team, muzzle, yaw, pitch, target)
                cases += 1
                if miss > worst:
                    worst = miss
                    worst_case = (team, hub, pending, yaw, pitch, target)

    print("共测 %d 个组合（蓝/红 × 4 个机关角 × 5 个靶）" % cases)
    print("最大脱靶距离：%.6f m" % worst)
    if worst_case:
        team, hub, pending, yaw, pitch, target = worst_case
        print("最差组合：%s hub=%.2f pending=%d  yaw=%.3f° pitch=%.3f°  靶心=(%.2f,%.2f,%.2f)"
              % (team, hub, pending, math.degrees(yaw), math.degrees(pitch),
                 target[0], target[1], target[2]))

    if worst < 0.001:
        print("\n[通过] 弹道解算链路正确，按算出的角度发射能穿过靶心")
        return 0
    print("\n[未通过] 脱靶超过 1 mm，需要检查角度约定")
    return 2


if __name__ == "__main__":
    sys.exit(main())
