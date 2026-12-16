#!/usr/bin/env bash
# 跑视觉节点（任务④），需要仿真已经在跑。
# 用法：bash run.sh [-p side:=red] [-p dry_run:=true] [-p fire:=false]
#
# 仿真工作区默认在 ~/robomini_sim（英文路径，见 build_sim.sh 顶部说明）。
set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
SIM="${ROBOMINI_SIM_DIR:-$HOME/robomini_sim}"
[ -d "$SIM" ] || SIM="$HERE/../仿真环境/robomini_sim"

if [ ! -f "$SIM/ros2_ws/install/setup.bash" ]; then
  echo "[ERROR] 还没编译：bash $HERE/../build_sim.sh"
  exit 1
fi

source /opt/ros/jazzy/setup.bash
source "$SIM/ros2_ws/install/setup.bash"

cd "$HERE"
exec python3 "$HERE/视觉节点.py" --ros-args -p side:=blue "$@"
