#!/usr/bin/env bash
# 把 RTX 3090 的功率上限固定为默认值的 75%（350 W -> 262 W），开机和扩展坞热插拔后自动生效。
#   sudo tools/install_power_limit.sh          # 安装并立即生效
#   sudo tools/install_power_limit.sh remove   # 卸载，恢复默认上限
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "请用 sudo 运行" >&2; exit 1; }
UNIT=/etc/systemd/system/rtx3090-power-limit.service
RULE=/etc/udev/rules.d/90-rtx3090-power-limit.rules
BIN=/usr/local/sbin/rtx3090-power-limit

if [ "${1:-}" = remove ]; then
  systemctl disable --now rtx3090-power-limit.service 2>/dev/null || true
  rm -f "$UNIT" "$RULE" "$BIN"
  systemctl daemon-reload && udevadm control --reload
  nvidia-smi --query-gpu=index,name,power.default_limit --format=csv,noheader,nounits |
    awk -F', ' '/3090/ {print $1, int($3)}' | while read -r i w; do nvidia-smi -i "$i" -pl "$w"; done
  exit 0
fi

cat > "$BIN" <<'SH'
#!/bin/sh
# 按型号名找 3090（编号会随扩展坞插拔变化），上限 = 默认值 × 75%
nvidia-smi --query-gpu=index,name,power.default_limit --format=csv,noheader,nounits |
  awk -F', ' '/3090/ {print $1, int($3 * 0.75)}' |
  while read -r i w; do nvidia-smi -i "$i" -pl "$w"; done
SH
chmod 755 "$BIN"

cat > "$UNIT" <<SH
[Unit]
Description=RTX 3090 power limit 75%
After=nvidia-persistenced.service

[Service]
Type=oneshot
ExecStart=$BIN

[Install]
WantedBy=multi-user.target
SH

# 3090 = 10de:2204；驱动绑定到设备时（开机、USB4 扩展坞重新插上）重新设置一次
cat > "$RULE" <<'SH'
ACTION=="bind", SUBSYSTEM=="pci", ATTR{vendor}=="0x10de", ATTR{device}=="0x2204", RUN+="/usr/bin/systemctl restart --no-block rtx3090-power-limit.service"
SH

systemctl daemon-reload && udevadm control --reload
systemctl enable rtx3090-power-limit.service
systemctl restart rtx3090-power-limit.service
nvidia-smi --query-gpu=name,power.limit,power.default_limit --format=csv
