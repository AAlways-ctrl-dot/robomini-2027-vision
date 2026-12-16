#!/usr/bin/env bash
# 启动 robomini_sim 仿真。
# 用法：bash start_sim.sh [gui:=true] [side:=red] [render_backend:=cpu]
#
# 默认从 ~/robomini_sim 启动（英文路径，见 build_sim.sh 顶部说明）。
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
SIM="${ROBOMINI_SIM_DIR:-$HOME/robomini_sim}"
[ -d "$SIM" ] || SIM="$HERE/仿真环境/robomini_sim"

if [ ! -f "$SIM/ros2_ws/install/setup.bash" ]; then
  echo "[ERROR] 还没编译：bash $HERE/build_sim.sh"
  exit 1
fi

source /opt/ros/jazzy/setup.bash
source "$SIM/ros2_ws/install/setup.bash"

exec ros2 launch robomini_sim sim.launch.py "$@"
