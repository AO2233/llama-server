#!/usr/bin/env bash
# ./start.sh = 菜单；./start.sh muse-dual [-q ...] = 直接启动预设
exec python3 "$(dirname "$0")/run.py" run "$@"
