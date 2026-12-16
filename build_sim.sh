#!/usr/bin/env bash
# 编译 robomini_sim（Gazebo 插件 + ROS 2 工作区）。
# 用法：bash build_sim.sh
#
# ★ 仓库必须放在【纯英文路径】下编译：rosidl 生成接口时不支持中文路径，
#   会报 "list index: 1 out of range" / "Target dependency '2027' does not exist"。
#   所以默认用 ~/robomini_sim（是 仿真环境/robomini_sim 的副本），
#   也可以用环境变量指定：ROBOMINI_SIM_DIR=/path/to/robomini_sim bash build_sim.sh
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
SIM="${ROBOMINI_SIM_DIR:-$HOME/robomini_sim}"
if [ ! -d "$SIM" ]; then
  SIM="$HERE/仿真环境/robomini_sim"
  echo "[warn] 没找到 ~/robomini_sim，回退到项目内副本：$SIM"
  echo "[warn] 这个路径含中文，colcon build 很可能失败，建议先 cp -r 到 $HOME/robomini_sim"
fi

echo "[build] SIM=$SIM"
source /opt/ros/jazzy/setup.bash

cd "$SIM"
chmod +x scripts/build.sh
exec scripts/build.sh "$@"
