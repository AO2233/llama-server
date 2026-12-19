#!/usr/bin/env bash
# ./start.sh = 菜单；./start.sh ink-3090 [-q ...] = 直接启动预设
exec python3 "$(dirname "$0")/run.py" run "$@"
