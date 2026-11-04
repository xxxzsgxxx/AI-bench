#!/usr/bin/env bash
# =============================================================================
#  服务器 硬件 + 软件 全量信息采集脚本
#  产出: 每项命令的原始输出 + 清单(manifest) + Markdown 汇总报告 + tar.gz 归档
#  用法: ./yj-collect-all.sh [输出根目录]     默认 /data/scott-test/inventory
#  说明: 全部为只读采集，除写自身输出目录外不改动系统。
# =============================================================================
set -uo pipefail
# 强制 C locale：本机默认为 zh_CN，命令输出会被本地化（如 lscpu 显示"型号名称"），
# 导致英文关键词解析失败、且日志满屏 setlocale 告警。统一 C locale 保证输出可比对可解析。
export LC_ALL=C LANG=C LANGUAGE=C

OUT_ROOT="${1:-/data/scott-test/inventory}"
TS="$(date +%Y%m%d-%H%M%S)"
HOST="$(hostname -s 2>/dev/null || hostname)"
OUT="$OUT_ROOT/${HOST}-${TS}"
LOG="$OUT/00-collect.log"
MANIFEST="$OUT/00-manifest.tsv"
MISSING="$OUT/00-missing-tools.txt"
mkdir -p "$OUT"
# 预建各分节目录（部分节用直接重定向写文件，不预建会因目录不存在而丢失）
mkdir -p "$OUT"/{01-system,02-cpu,03-memory,04-pcie,05-numa,06-gpu,07-network,08-storage,09-firmware,10-ipmi,11-software,12-runtime,13-services,14-security,15-logs,16-inventory}
: > "$LOG"; : > "$MANIFEST"; : > "$MISSING"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
have() { command -v "$1" >/dev/null 2>&1; }
# 缺工具时登记一次，便于事后判断"某段为空"是环境缺失还是真无数据
need() { have "$1" || { echo "$1" >> "$MISSING"; return 1; }; }

# 采集一条命令到文件：capture <相对路径> <命令及参数...>
# 状态: OK=退出码0; WARN=退出码非0但已产出数据(多为"组件不存在/无该项"或工具末尾语句报错); FAIL=无任何输出
capture() {
  local f="$1"; shift
  local path="$OUT/$f"; mkdir -p "$(dirname "$path")"
  local cmdline; cmdline="$(printf '%s' "$*" | tr '\n\t' '  ')"
  {
    echo "# CMD : $cmdline"
    echo "# TIME: $(date --iso-8601=seconds)"
    echo "# ----------------------------------------------------------------------"
  } > "$path"
  local before after rc st
  before=$(wc -c < "$path")
  "$@" >> "$path" 2>&1
  rc=$?
  after=$(wc -c < "$path")
  if [ "$rc" -eq 0 ]; then st=OK; elif [ "$after" -gt "$before" ]; then st=WARN; else st=FAIL; fi
  printf '%s\t%s\t%s\n' "$f" "$st" "$cmdline" >> "$MANIFEST"
  return 0
}
# 采集一段 shell（需要管道/重定向时用）
capture_sh() {
  local f="$1"; shift
  local path="$OUT/$f"; mkdir -p "$(dirname "$path")"
  local cmdline; cmdline="$(printf '%s' "$1" | tr '\n\t' '  ')"
  {
    echo "# SH  : $cmdline"
    echo "# TIME: $(date --iso-8601=seconds)"
    echo "# ----------------------------------------------------------------------"
  } > "$path"
  local before after rc st
  before=$(wc -c < "$path")
  bash -c "$1" >> "$path" 2>&1
  rc=$?
  after=$(wc -c < "$path")
  if [ "$rc" -eq 0 ]; then st=OK; elif [ "$after" -gt "$before" ]; then st=WARN; else st=FAIL; fi
  printf '%s\t%s\t%s\n' "$f" "$st" "$cmdline" >> "$MANIFEST"
  return 0
}
# 超时包装（避免个别命令卡死整轮采集）
T() { timeout "${TMO:-120}" "$@"; }

log "采集开始 host=$HOST out=$OUT"
log "主机链路: jumper pi@192.168.201.246 -> root@192.168.1.18"

# =============================================================================
# 01 系统标识 / SMBIOS / 机器详尽信息
# =============================================================================
log "[01] 系统标识与 SMBIOS"
capture   01-system/01-hostnamectl.out        hostnamectl
capture   01-system/02-os-release.out         cat /etc/os-release
capture   01-system/03-uname.out              uname -a
capture   01-system/04-kernel-cmdline.out     cat /proc/cmdline
capture   01-system/05-timedatectl.out        timedatectl
capture   01-system/06-uptime.out             uptime
capture_sh 01-system/07-dmi-id.out            'for f in /sys/class/dmi/id/*; do [ -f "$f" ] || continue; case "$f" in *_raw|*/modalias) continue;; esac; printf "%-28s %s\n" "$(basename "$f")" "$(cat "$f" 2>/dev/null)"; done'
have dmidecode && T dmidecode -t bios,system,baseboard,chassis > "$OUT/01-system/08-dmidecode-bios-sys-board-chassis.out" 2>&1 \
  && echo "01-system/08-dmidecode-bios-sys-board-chassis.out	OK	dmidecode -t bios,system,baseboard,chassis" >> "$MANIFEST"
need dmidecode && capture 01-system/09-dmidecode-full.out dmidecode
have lsb_release && capture 01-system/10-lsb_release.out lsb_release -a
have fwupdmgr   && capture 01-system/11-fwupd-devices.out fwupdmgr get-devices

# 快速取键值（供汇总报告使用）
SYS_VENDOR="$(cat /sys/class/dmi/id/sys_vendor 2>/dev/null)"
SYS_PRODUCT="$(cat /sys/class/dmi/id/product_name 2>/dev/null)"
SYS_VERSION="$(cat /sys/class/dmi/id/product_version 2>/dev/null)"
SYS_SERIAL="$(cat /sys/class/dmi/id/product_serial 2>/dev/null)"
SYS_UUID="$(cat /sys/class/dmi/id/product_uuid 2>/dev/null)"
BOARD_NAME="$(cat /sys/class/dmi/id/board_name 2>/dev/null)"
BOARD_SERIAL="$(cat /sys/class/dmi/id/board_serial 2>/dev/null)"
BIOS_VENDOR="$(cat /sys/class/dmi/id/bios_vendor 2>/dev/null)"
BIOS_VER="$(cat /sys/class/dmi/id/bios_version 2>/dev/null)"
BIOS_DATE="$(cat /sys/class/dmi/id/bios_date 2>/dev/null)"

# =============================================================================
# 02 CPU
# =============================================================================
log "[02] CPU"
capture 02-cpu/01-lscpu.out            lscpu
capture 02-cpu/02-lscpu-extended.out   lscpu -e
capture 02-cpu/03-cpuinfo-full.out     cat /proc/cpuinfo
have dmidecode && T dmidecode -t processor > "$OUT/02-cpu/04-dmidecode-processor.out" 2>&1 \
  && echo "02-cpu/04-dmidecode-processor.out	OK	dmidecode -t processor" >> "$MANIFEST"
have dmidecode && T dmidecode -t cache     > "$OUT/02-cpu/05-dmidecode-cache.out" 2>&1 \
  && echo "02-cpu/05-dmidecode-cache.out	OK	dmidecode -t cache" >> "$MANIFEST"
capture_sh 02-cpu/06-cpufreq-governor.out 'for p in /sys/devices/system/cpu/cpu*/cpufreq; do [ -d "$p" ] || continue; echo "== $p"; for k in scaling_driver scaling_governor scaling_cur_freq scaling_max_freq scaling_min_freq; do printf "  %-20s %s\n" "$k" "$(cat "$p/$k" 2>/dev/null)"; done; done'
capture_sh 02-cpu/07-thermal-throttle.out 'dmesg 2>/dev/null | grep -iE "cpu|mce|thermal|throttl" | tail -50'

# =============================================================================
# 03 内存
# =============================================================================
log "[03] 内存"
have dmidecode && T dmidecode -t memory > "$OUT/03-memory/01-dmidecode-memory.out" 2>&1 \
  && echo "03-memory/01-dmidecode-memory.out	OK	dmidecode -t memory" >> "$MANIFEST"
capture 03-memory/02-free.out         free -h
capture 03-memory/03-meminfo.out      cat /proc/meminfo
capture_sh 03-memory/04-dimm-summary.out 'dmidecode -t memory 2>/dev/null | awk -F: "/Locator:|Size:|Type:|Speed:|Manufacturer:|Part Number:|Rank|Configured Memory Speed|Serial Number:/ {gsub(/^ +/,\"\",\$2); printf \"%-28s %s\n\", \$1, \$2}"'
capture_sh 03-memory/05-ecc-errors.out 'grep -iE "edac|ecc|corrected|uncorrected" /var/log/messages /var/log/syslog /var/log/kern.log 2>/dev/null | tail -60; echo "--- sysfs ---"; ls /sys/devices/system/edac 2>/dev/null'

# =============================================================================
# 04 PCIe 拓扑
# =============================================================================
log "[04] PCIe 拓扑"
have lspci || need lspci
capture 04-pcie/01-lspci-nn.out       lspci -nn
capture 04-pcie/02-lspci-tree.out     lspci -tv
capture 04-pcie/03-lspci-vvv.out      lspci -vvv
capture 04-pcie/04-lspci-kernel.out   lspci -k
capture_sh 04-pcie/05-pcie-link-speed-width.out 'for d in /sys/bus/pci/devices/*; do s=$(cat "$d/current_link_speed" 2>/dev/null); w=$(cat "$d/current_link_width" 2>/dev/null); ms=$(cat "$d/max_link_speed" 2>/dev/null); mw=$(cat "$d/max_link_width" 2>/dev/null); [ -n "$s" ] || continue; printf "%-16s %-10s %-28s %-12s %-28s %s\n" "$(basename "$d")" "$(cat "$d/class" 2>/dev/null)" "" "cur:${s}x${w}" "max:${ms}x${mw}" "$(cat "$d/uevent" 2>/dev/null | grep -m1 DRIVER= | cut -d= -f2)"; done | head -120'
capture_sh 04-pcie/06-pci-device-slots.out 'for d in /sys/bus/pci/slots/*; do [ -e "$d" ] || continue; printf "%-16s %s\n" "$(basename "$d")" "$(cat "$d" 2>/dev/null)"; done'

# =============================================================================
# 05 NUMA 与拓扑
# =============================================================================
log "[05] NUMA 拓扑"
capture_sh 05-numa/01-numa-nodes.out 'for n in /sys/devices/system/node/node*; do [ -d "$n" ] || continue; echo "== $(basename "$n")"; echo "  cpulist: $(cat "$n/cpulist" 2>/dev/null)"; echo "  distance: $(cat "$n/distance" 2>/dev/null)"; grep -E "MemTotal|MemFree" "$n/meminfo" 2>/dev/null | sed "s/^/  /"; done'
capture 05-numa/02-numa-possible.out cat /sys/devices/system/node/possible
have numactl && capture 05-numa/03-numactl-hardware.out numactl --hardware
have numastat && capture 05-numa/04-numastat.out numastat -m

# =============================================================================
# 06 GPU / 加速卡
# =============================================================================
log "[06] GPU / 加速卡"
if have nvidia-smi; then
  capture      06-gpu/01-nvidia-smi-L.out              nvidia-smi -L
  capture      06-gpu/02-nvidia-smi-q-full.out         T nvidia-smi -q
  capture      06-gpu/03-nvidia-smi-topo-matrix.out    T nvidia-smi topo -m
  capture_sh   06-gpu/04-gpu-inventory-csv.out         'nvidia-smi --query-gpu=index,name,serial,uuid,vbios_version,driver_version,memory.total,pci.bus_id,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current --format=csv'
  capture_sh   06-gpu/05-gpu-links.out                 'nvidia-smi --query-gpu=index,name --format=csv,noheader | while read -r idx nm; do echo "== GPU $idx"; nvidia-smi nvlink -s -i "${idx%%,*}" 2>/dev/null | head -30; done'
  capture_sh   06-gpu/06-gpu-ecc-remap.out             'nvidia-smi -q -d ECC,PAGE_RETIREMENT,REMAPPED_ROWS 2>/dev/null | head -200'
  capture_sh   06-gpu/07-gpu-power-thermal-clock.out   'nvidia-smi --query-gpu=index,name,temperature.gpu,temperature.memory,power.draw,power.limit,clocks.sm,clocks.mem,utilization.gpu,fan.speed --format=csv'
  capture_sh   06-gpu/08-gpu-throttle-mig.out          'nvidia-smi --query-gpu=index,clocks_throttle_reasons.active,clocks_throttle_reasons.gpu_idle,clocks_throttle_reasons.hw_slowdown,mig.mode.current --format=csv 2>/dev/null'
  capture      06-gpu/09-nvidia-version-proc.out       cat /proc/driver/nvidia/version
  capture_sh   06-gpu/10-nvidia-gpus-proc.out          'for g in /proc/driver/nvidia/gpus/*/information; do [ -f "$g" ] || continue; echo "== $g"; cat "$g"; done'
  # 注意：只做轻量查询，不跑 dcgmi diag（会对 GPU 施加负载）
  have dcgmi && capture 06-gpu/11-dcgmi-discovery.out   T dcgmi discovery -l
  have dcgmi && capture 06-gpu/12-dcgmi-group.out       T dcgmi group -l
  capture_sh   06-gpu/13-gpu-lspci.out                  'lspci -nn | grep -i nvidia'
  capture_sh   06-gpu/14-gpu-dmesg.out                  'dmesg 2>/dev/null | grep -iE "nvidia|nvrm|xid" | tail -80'
  capture_sh   06-gpu/15-nvidia-persistenced.out        'systemctl status nvidia-persistenced --no-pager 2>&1 | head -12; nvidia-smi --query-gpu=index,persistence_mode --format=csv 2>/dev/null'
else
  echo "nvidia-smi" >> "$MISSING"
fi

# =============================================================================
# 07 网络 / RDMA
# =============================================================================
log "[07] 网络与 RDMA"
capture    07-network/01-ip-link.out       ip -br link
capture    07-network/02-ip-addr.out       ip -br addr
capture    07-network/03-ip-route.out      ip route show table all
capture    07-network/04-ip-stats.out      ip -s link
capture    07-network/05-ip-neigh.out      ip neigh
capture    07-network/06-resolvconf.out    cat /etc/resolv.conf
capture    07-network/07-network-interfaces.out cat /etc/network/interfaces
capture_sh 07-network/08-nic-driver-fw.out 'for i in $(ls /sys/class/net | grep -v lo); do
  echo "=================== $i ==================="
  echo "--- driver/version/fw ---"; ethtool -i "$i" 2>/dev/null
  devpci=$(basename "$(readlink -f "/sys/class/net/$i/device" 2>/dev/null)" 2>/dev/null)
  echo "--- pci $devpci ---"; [ -n "$devpci" ] && lspci -nn -s "$devpci" 2>/dev/null
  echo "--- speed/duplex/link ---"; ethtool "$i" 2>/dev/null | grep -iE "speed|duplex|link detected|supported ports|port:|auto-negotiation"
  echo "--- stats(head) ---"; ethtool -S "$i" 2>/dev/null | grep -iE "err|drop|discard" | head -20
  echo "--- udev/mac ---"; cat "/sys/class/net/$i/address" 2>/dev/null; cat "/sys/class/net/$i/mtu" 2>/dev/null
done'
capture_sh 07-network/09-rdma-infiniband.out 'echo "=== /sys/class/infiniband ==="; ls -l /sys/class/infiniband 2>/dev/null; for d in /sys/class/infiniband/*; do [ -d "$d" ] || continue; echo "== $(basename "$d")"; printf "  fw_ver   : %s\n" "$(cat "$d/fw_ver" 2>/dev/null)"; printf "  hw_ver   : %s\n" "$(cat "$d/hw_ver" 2>/dev/null)"; printf "  node_type: %s\n" "$(cat "$d/node_type" 2>/dev/null)"; printf "  board_id : %s\n" "$(cat "$d/board_id" 2>/dev/null)"; for p in "$d"/ports/*; do [ -d "$p" ] || continue; printf "  port %s: state=%s rate=%s phys=%s\n" "$(basename "$p")" "$(cat "$p/state" 2>/dev/null)" "$(cat "$p/rate" 2>/dev/null)" "$(cat "$p/phys_state" 2>/dev/null)"; done; done'
have ibstat  && capture 07-network/10-ibstat.out    ibstat
have ibv_devices && capture 07-network/11-ibv-devices.out ibv_devices
have ibv_devinfo && capture 07-network/12-ibv-devinfo.out  ibv_devinfo -v
have mlxconfig && capture 07-network/13-mlxconfig.out T mlxconfig -d /dev/mst/* q 2>/dev/null || true
capture_sh 07-network/14-nic-fw-summary.out 'echo "== ethtool firmware-version =="; for i in $(ls /sys/class/net | grep -v lo); do printf "%-20s %s\n" "$i" "$(ethtool -i "$i" 2>/dev/null | awk -F": " "/firmware-version/{print \$2}")"; done; echo; echo "== /sys/class/infiniband fw_ver =="; for d in /sys/class/infiniband/*; do [ -d "$d" ] && printf "%-20s %s\n" "$(basename "$d")" "$(cat "$d/fw_ver" 2>/dev/null)"; done'
capture_sh 07-network/15-net-firewall.out 'echo "== iptables =="; iptables -S 2>/dev/null | head -60; echo "== nftables =="; nft list ruleset 2>/dev/null | head -60; echo "== ufw =="; ufw status verbose 2>/dev/null'

# =============================================================================
# 08 存储
# =============================================================================
log "[08] 存储"
capture    08-storage/01-lsblk-all.out   lsblk -o NAME,MAJ:MIN,RM,SIZE,RO,TYPE,FSTYPE,MOUNTPOINTS,MODEL,SERIAL,WWN,PHY-SEC,LOG-SEC,DISC-GRAN,DISC-MAX,ROTA,SCHED
capture    08-storage/02-blkid.out       blkid
capture    08-storage/03-df.out          df -hT
capture    08-storage/04-mount.out       cat /proc/mounts
capture 08-storage/05-fstab.out      cat /etc/fstab
have nvme && capture 08-storage/06-nvme-list.out    nvme list
have nvme && capture 08-storage/07-nvme-subsys.out  nvme list-subsys
if have nvme; then
  mkdir -p "$OUT/08-storage/nvme"
  for d in /dev/nvme?n1; do
    [ -e "$d" ] || continue
    n="${d##*/}"
    T nvme id-ctrl "$d" > "$OUT/08-storage/nvme/$n-id-ctrl.out" 2>&1; echo "08-storage/nvme/$n-id-ctrl.out	OK	nvme id-ctrl $d" >> "$MANIFEST"
    T nvme id-ns   "$d" > "$OUT/08-storage/nvme/$n-id-ns.out"   2>&1; echo "08-storage/nvme/$n-id-ns.out	OK	nvme id-ns $d" >> "$MANIFEST"
    T nvme smart-log   "$d" > "$OUT/08-storage/nvme/$n-smart-log.out" 2>&1; echo "08-storage/nvme/$n-smart-log.out	OK	nvme smart-log $d" >> "$MANIFEST"
    T nvme error-log   "$d" > "$OUT/08-storage/nvme/$n-error-log.out" 2>&1; echo "08-storage/nvme/$n-error-log.out	OK	nvme error-log $d" >> "$MANIFEST"
    T nvme fw-log      "$d" > "$OUT/08-storage/nvme/$n-fw-log.out" 2>&1; echo "08-storage/nvme/$n-fw-log.out	OK	nvme fw-log $d" >> "$MANIFEST"
  done
fi
if have smartctl; then
  mkdir -p "$OUT/08-storage/smart"
  capture 08-storage/08-smartctl-scan.out smartctl --scan
  for d in /dev/nvme?n1 /dev/sd?; do
    [ -e "$d" ] || continue
    n="${d##*/}"
    T smartctl -x "$d" > "$OUT/08-storage/smart/$n-smartctl-x.out" 2>&1; echo "08-storage/smart/$n-smartctl-x.out	OK	smartctl -x $d" >> "$MANIFEST"
  done
fi
have mdadm && capture 08-storage/09-mdraid-scan.out mdadm --detail --scan
have mdadm && capture 08-storage/10-mdstat.out cat /proc/mdstat
have pvs && capture_sh 08-storage/11-lvm.out 'pvs -a 2>/dev/null; vgs -a 2>/dev/null; lvs -a 2>/dev/null'
capture_sh 08-storage/12-nvme-fw-summary.out 'echo "== NVMe 型号/序列号/固件版本 =="; printf "%-12s %-24s %-22s %-6s %s\n" DEVICE MODEL SERIAL FW SIZE; for d in /dev/nvme?n1; do [ -e "$d" ] || continue; c=$(nvme id-ctrl "$d" 2>/dev/null); printf "%-12s %-24s %-22s %-6s\n" "$d" "$(echo "$c" | awk -F: "/^mn /{gsub(/ +$/,\"\",\$2);print \$2}")" "$(echo "$c" | awk -F: "/^sn /{gsub(/ +$/,\"\",\$2);print \$2}")" "$(echo "$c" | awk -F: "/^fr /{gsub(/ +$/,\"\",\$2);print \$2}")"; done; echo; echo "== 磁盘占用 =="; df -hT | grep -vE "tmpfs|overlay"'

# =============================================================================
# 09 固件版本汇总（BIOS / BMC / NVMe / GPU / NIC）
# =============================================================================
log "[09] 固件版本汇总"
mkdir -p "$OUT/09-firmware"
{
  echo "# 固件版本汇总  $(date --iso-8601=seconds)"
  echo; echo "## 系统 / BIOS"
  echo "BIOS 厂商        : $BIOS_VENDOR"
  echo "BIOS 版本        : $BIOS_VER"
  echo "BIOS 日期        : $BIOS_DATE"
  echo "主板型号         : $BOARD_NAME"
  echo "系统厂商/型号    : $SYS_VENDOR / $SYS_PRODUCT $SYS_VERSION"
  echo; echo "## BMC"
  ipmitool mc info 2>/dev/null | grep -iE "Firmware Revision|Manufacturer|Product|IPMI Version|Aux"
  echo; echo "## GPU 驱动 / VBIOS"
  nvidia-smi --query-gpu=index,name,vbios_version,driver_version --format=csv 2>/dev/null
  echo; echo "## NVMe 固件"
  for d in /dev/nvme?n1; do [ -e "$d" ] || continue; c=$(nvme id-ctrl "$d" 2>/dev/null); printf "%-12s %-24s fw=%-8s sn=%s\n" "$d" "$(echo "$c" | awk -F: '/^mn /{gsub(/ +$/,"",$2);print $2}')" "$(echo "$c" | awk -F: '/^fr /{gsub(/ +$/,"",$2);print $2}')" "$(echo "$c" | awk -F: '/^sn /{gsub(/ +$/,"",$2);print $2}')"; done
  echo; echo "## 网卡 驱动/固件"
  for i in $(ls /sys/class/net | grep -v lo); do
    drv=$(ethtool -i "$i" 2>/dev/null | awk -F': ' '/^driver:/{print $2}')
    dv=$(ethtool -i "$i" 2>/dev/null | awk -F': ' '/^version:/{print $2}')
    fw=$(ethtool -i "$i" 2>/dev/null | awk -F': ' '/^firmware-version:/{print $2}')
    printf "%-20s driver=%s/%s fw=%s\n" "$i" "$drv" "$dv" "$fw"
  done
  for d in /sys/class/infiniband/*; do [ -d "$d" ] && printf "%-20s (IB) fw=%s hw=%s\n" "$(basename "$d")" "$(cat "$d/fw_ver" 2>/dev/null)" "$(cat "$d/hw_ver" 2>/dev/null)"; done
} > "$OUT/09-firmware/01-firmware-summary.out" 2>&1
echo "09-firmware/01-firmware-summary.out	OK	固件版本汇总" >> "$MANIFEST"
capture 09-firmware/02-dmidecode-bios.out T dmidecode -t bios

# =============================================================================
# 10 IPMI / BMC / 传感器
# =============================================================================
log "[10] IPMI 与传感器"
if have ipmitool; then
  capture 10-ipmi/01-mc-info.out        T ipmitool mc info
  capture 10-ipmi/02-chassis-status.out T ipmitool chassis status
  capture 10-ipmi/03-power-status.out   T ipmitool power status
  capture 10-ipmi/04-fru-print.out      T ipmitool fru print
  capture 10-ipmi/05-sensor-list.out    T ipmitool sensor list
  capture 10-ipmi/06-sdr-list.out       T ipmitool sdr list
  capture 10-ipmi/07-sdr-elist.out      T ipmitool sdr elist
  capture 10-ipmi/08-sdr-info.out       T ipmitool sdr info
  capture 10-ipmi/09-sel-info.out       T ipmitool sel info
  capture 10-ipmi/10-sel-list.out       T ipmitool sel list
  capture 10-ipmi/11-lan-print.out      T ipmitool lan print 1
  capture 10-ipmi/12-user-list.out      T ipmitool user list 1
  capture_sh 10-ipmi/13-sensor-by-type.out 'for t in Temperature Fan Voltage Current "Power Supply" "Power Unit" Processor Memory; do echo "======== $t ========"; ipmitool sdr type "$t" 2>/dev/null; done'
  capture_sh 10-ipmi/14-sensor-organize.out 'ipmitool sensor 2>/dev/null | sed "s/|/ /g" | awk "{printf \"%-26s %-10s %-8s %s\n\", \$1, \$2, \$4, \$9}" | head -120'
  capture 10-ipmi/15-mc-selftest.out    T ipmitool mc selftest
  capture 10-ipmi/16-mc-guid.out        T ipmitool mc guid
  have ipmi-sensors && capture 10-ipmi/18-freeipmi-sensors.out T ipmi-sensors
else
  echo "ipmitool" >> "$MISSING"
fi

# =============================================================================
# 11 软件：OS / 内核 / 驱动
# =============================================================================
log "[11] 软件: OS/内核/驱动"
capture 11-software/01-kernel-version.out  uname -srm
capture 11-software/02-kernel-taint.out    cat /proc/sys/kernel/tainted
capture 11-software/03-proc-version.out    cat /proc/version
capture 11-software/04-proc-modules.out    cat /proc/modules
have lsmod && capture 11-software/05-lsmod.out lsmod
capture_sh 11-software/06-modinfo-key-drivers.out 'for m in nvidia nvidia_uvm nvidia_modeset nvidia_peermem mlx5_core mlx5_ib nvme nvme_core ixgbe igb i40e ice bnxt_en mpt3sas megaraid_sas ast drm; do echo "======== $m ========"; modinfo "$m" 2>/dev/null | grep -E "^filename|^version|^srcversion|^description|^license|^parm" | head -12; done'
capture_sh 11-software/07-driver-versions.out 'echo "== NVIDIA =="; cat /proc/driver/nvidia/version 2>/dev/null; for g in /proc/driver/nvidia/gpus/*/information; do [ -f "$g" ] && cat "$g"; done; echo; echo "== RDMA/NIC =="; for i in $(ls /sys/class/net | grep -v lo); do echo "$i: $(ethtool -i "$i" 2>/dev/null | tr "\n" " ")"; done'
capture 11-software/08-dpkg-list.out dpkg -l
capture_sh 11-software/09-kernel-packages.out 'dpkg -l 2>/dev/null | grep -E "linux-image|linux-headers" ; echo; uname -r'
have apt && capture 11-software/10-apt-sources.out cat /etc/apt/sources.list

# =============================================================================
# 12 运行环境（CUDA / Python / 容器 / 编译器）
# =============================================================================
log "[12] 运行环境"
# 组件存在性探测：明确列出装了哪些、缺哪些（缺组件时后续 capture 不会生成文件，此文件是唯一完整视图）
capture_sh 12-runtime/00-components.out 'probe() { local c="$1"; shift; local p; p="$(command -v "$c" 2>/dev/null)"; if [ -n "$p" ]; then printf "%-16s %-28s %s\n" "$c" "$p" "$("$@" 2>&1 | head -1 | cut -c1-90)"; else printf "%-16s %-28s %s\n" "$c" "-" "未安装"; fi; }
printf "%-16s %-28s %s\n" 组件 路径 版本
echo "--------------------------------------------------------------------------"
probe nvidia-smi nvidia-smi --version
probe dcgmi dcgmi --version
probe nvcc nvcc --version
probe python3 python3 --version
probe pip3 pip3 --version
probe conda conda --version
probe docker docker --version
probe podman podman --version
probe nerdctl nerdctl --version
probe containerd containerd --version
probe nvidia-ctk nvidia-ctk --version
probe gcc gcc --version
probe g++ g++ --version
probe make make --version
probe cmake cmake --version
probe git git --version
probe curl curl --version
probe wget wget --version
probe ipmitool ipmitool -V
probe smartctl smartctl --version
probe nvme nvme version
probe ethtool ethtool --version
probe lspci lspci --version
probe dmidecode dmidecode --version
probe hwinfo hwinfo --version
probe lshw lshw -version
probe sensors sensors -v
probe numactl numactl --version
probe ibstat ibstat -V
probe mst mst version
probe ofed_info ofed_info -s
probe nvidia-fabricmanager nvidia-fm-ctrl --version
probe jq jq --version
probe htop htop --version
probe vim vim --version
probe tmux tmux -V
probe screen screen --version
probe rsync rsync --version
probe tar tar --version
probe gzip gzip --version
probe zstd zstd --version
probe openssl openssl version
probe chronyc chronyc --version
probe ntpq ntpq --version
probe ssh ssh -V
probe java java -version
probe go go version
probe rustc rustc --version
probe node node --version
echo
echo "== 关键库文件 =="
for f in /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1 /usr/lib/x86_64-linux-gnu/libnccl.so.2 /usr/local/cuda/lib64/libnccl.so; do [ -e "$f" ] && ls -l "$f" || echo "未安装: $f"; done
echo
echo "== CUDA 目录 =="
ls -d /usr/local/cuda* 2>/dev/null || echo "无 /usr/local/cuda*"
echo
echo "== Python 版本 =="
python3 -V 2>&1
echo
echo "== 已装 GPU/Python 相关 pip 包 =="
python3 -m pip list 2>/dev/null | grep -iE "torch|tensor|vllm|sglang|transformers|flash|nccl|cuda|numpy|triton|xformers" || echo "(无 pip 或无相关包)"'
have python3 && capture 12-runtime/01-python-version.out python3 --version
have python3 && capture_sh 12-runtime/02-pip-list.out 'python3 -m pip list 2>/dev/null || python3 -m pip freeze 2>/dev/null'
have nvcc && capture 12-runtime/03-nvcc-version.out nvcc --version
capture_sh 12-runtime/04-cuda-dirs.out 'ls -ld /usr/local/cuda* 2>/dev/null; echo; for f in /usr/local/cuda/version.json /usr/local/cuda/version.txt /usr/local/cuda/targets/*/include/cuda.h; do [ -e "$f" ] && echo "== $f" && head -20 "$f"; done; echo; echo "== CUDA/DL 库 =="; ldconfig -p 2>/dev/null | grep -iE "libcuda|libcudart|libcublas|libcudnn|libnccl|libnvidia|libcufft|libcurand|libcusolver|libcusparse|libnvrtc|libnvjitlink" | head -40'
capture_sh 12-runtime/05-nccl-version.out 'echo "== NCCL 库文件 =="; ls -l /usr/lib/x86_64-linux-gnu/libnccl* /usr/local/lib/libnccl* 2>/dev/null; echo "== strings 版本 =="; for f in $(ls /usr/lib/x86_64-linux-gnu/libnccl.so* /usr/local/lib/libnccl.so* 2>/dev/null); do echo "-- $f"; strings "$f" 2>/dev/null | grep -oE "NCCL version [0-9.]+" | head -2; done; echo "== torch 报告 =="; python3 -c "import torch;print(\"torch\",torch.__version__,\"cuda\",torch.version.cuda,\"nccl\",torch.cuda.nccl.version())" 2>/dev/null'
have docker && capture 12-runtime/06-docker-version.out docker version
have docker && capture 12-runtime/07-docker-info.out    docker info
have podman && capture 12-runtime/08-podman-info.out    podman info
have nvidia-ctk && capture 12-runtime/09-nvidia-ctk-version.out nvidia-ctk --version
capture_sh 12-runtime/10-containers.out 'echo "== docker ps =="; docker ps -a 2>/dev/null; echo "== podman ps =="; podman ps -a 2>/dev/null; echo "== images =="; docker images 2>/dev/null; podman images 2>/dev/null'
have gcc && capture 12-runtime/11-gcc-version.out gcc --version
have g++ && capture 12-runtime/12-g++-version.out g++ --version
capture 12-runtime/13-glibc-version.out ldd --version
have make && capture 12-runtime/14-make-version.out make --version
have cmake && capture 12-runtime/15-cmake-version.out cmake --version
capture_sh 12-runtime/16-conda-envs.out 'for c in conda mamba; do command -v $c >/dev/null && { echo "== $c =="; $c env list 2>/dev/null; }; done; ls -d /opt/conda /root/miniconda3 2>/dev/null'
capture 12-runtime/17-systemd-version.out systemctl --version
capture_sh 12-runtime/18-ssh-version.out 'ssh -V 2>&1; sshd -V 2>&1 | head -2; openssl version 2>/dev/null'

# =============================================================================
# 13 服务 / 端口 / 计划任务
# =============================================================================
log "[13] 服务与端口"
capture 13-services/01-systemctl-running.out systemctl list-units --type=service --state=running --no-pager
capture 13-services/02-systemctl-failed.out  systemctl --failed --no-pager
capture 13-services/03-systemctl-unitfiles.out systemctl list-unit-files --no-pager
capture 13-services/04-ss-listen.out         ss -tulnp
capture 13-services/05-crontab.out           crontab -l
capture 13-services/06-etc-crontab.out       cat /etc/crontab
capture 13-services/07-cron-dir.out          ls -la /etc/cron.d /etc/cron.daily /etc/cron.hourly 2>/dev/null
capture 13-services/08-systemd-timers.out    systemctl list-timers --all --no-pager

# =============================================================================
# 14 安全与账号（不采集口令散列）
# =============================================================================
log "[14] 账号与安全"
capture 14-security/01-passwd.out      cat /etc/passwd
capture 14-security/02-group.out       cat /etc/group
capture_sh 14-security/03-sudoers.out  'ls -la /etc/sudoers.d/ 2>/dev/null; echo "--- /etc/sudoers ---"; grep -vE "^\s*#|^$" /etc/sudoers 2>/dev/null; for f in /etc/sudoers.d/*; do [ -f "$f" ] && { echo "--- $f ---"; cat "$f"; }; done'
capture_sh 14-security/04-sshd-config.out 'grep -vE "^\s*#|^$" /etc/ssh/sshd_config 2>/dev/null | head -60'
capture_sh 14-security/05-shadow-meta.out 'echo "（仅统计，不采集散列）"; awk -F: "\$2 !~ /^[!*]/{c++} END{print \"有口令账号数: \" c+0}" /etc/shadow 2>/dev/null; echo "空口令账号:"; awk -F: "\$2==\"\"{print \$1}" /etc/shadow 2>/dev/null'
capture_sh 14-security/06-selinux-apparmor.out 'getenforce 2>/dev/null; aa-status 2>/dev/null | head -5'

# =============================================================================
# 15 日志与内核消息
# =============================================================================
log "[15] dmesg 与日志摘要"
capture 15-logs/01-dmesg-full.out       T dmesg -T
capture_sh 15-logs/02-dmesg-err-warn.out 'dmesg -T --level=err,warn 2>/dev/null | tail -300'
capture_sh 15-logs/03-journal-errors.out 'journalctl -b -p err --no-pager 2>/dev/null | tail -200'
capture_sh 15-logs/04-boot-times.out 'journalctl --list-boots --no-pager 2>/dev/null | tail -10'

# =============================================================================
# 16 hwinfo / lshw 全量
# =============================================================================
log "[16] hwinfo / lshw 全量"
have hwinfo && capture 16-inventory/01-hwinfo-short.out hwinfo --short
have hwinfo && capture 16-inventory/02-hwinfo-all.out   T hwinfo --all
have lshw   && capture 16-inventory/03-lshw-short.out   lshw -short
have lshw   && capture 16-inventory/04-lshw-json.out    lshw -json
have lshw   && capture 16-inventory/05-lshw-full.out    T lshw

# =============================================================================
# 17 汇总报告（Markdown）
# =============================================================================
log "[17] 生成汇总报告"
REPORT="$OUT/REPORT.md"
{
  echo "# YJ 服务器 硬件/软件 信息采集报告"
  echo
  echo "- 采集时间: $(date '+%F %T %Z')"
  echo "- 主机名  : $HOST"
  echo "- 采集脚本: /data/scott-test/yj-collect-all.sh"
  echo "- 输出目录: $OUT"
  echo "- 采集项数: $(wc -l < "$MANIFEST")"
  echo
  echo "## 1. 机器身份"
  echo
  echo '| 项 | 值 |'
  echo '|---|---|'
  echo "| 主机名 | $HOST |"
  echo "| 制造商 | $SYS_VENDOR |"
  echo "| 产品型号 | $SYS_PRODUCT |"
  echo "| 产品版本 | $SYS_VERSION |"
  echo "| 序列号 | $SYS_SERIAL |"
  echo "| UUID | $SYS_UUID |"
  echo "| 主板 | $BOARD_NAME |"
  echo "| 主板序列号 | $BOARD_SERIAL |"
  echo "| BIOS 厂商 | $BIOS_VENDOR |"
  echo "| BIOS 版本 | $BIOS_VER |"
  echo "| BIOS 日期 | $BIOS_DATE |"
  echo
  echo "## 2. 操作系统与内核"
  echo
  echo '| 项 | 值 |'
  echo '|---|---|'
  echo "| 发行版 | $(. /etc/os-release 2>/dev/null; echo "$PRETTY_NAME") |"
  echo "| 内核 | $(uname -r) |"
  echo "| 架构 | $(uname -m) |"
  echo "| 启动时间 | $(uptime -s 2>/dev/null) |"
  echo "| 运行时长 | $(uptime -p 2>/dev/null) |"
  echo
  echo "## 3. CPU / 内存"
  echo
  echo '| 项 | 值 |'
  echo '|---|---|'
  echo "| CPU 型号 | $(lscpu 2>/dev/null | awk -F: '/^Model name/{sub(/^[ \t]+/,"",$2);print $2;exit}') |"
  echo "| 逻辑 CPU | $(nproc --all 2>/dev/null) |"
  echo "| 插槽数 | $(lscpu 2>/dev/null | awk -F: '/^Socket\(s\)/{gsub(/[ \t]/,"",$2);print $2}') |"
  echo "| 每插槽核数 | $(lscpu 2>/dev/null | awk -F: '/^Core\(s\) per socket/{gsub(/[ \t]/,"",$2);print $2}') |"
  echo "| 线程/核 | $(lscpu 2>/dev/null | awk -F: '/^Thread\(s\) per core/{gsub(/[ \t]/,"",$2);print $2}') |"
  echo "| NUMA 节点 | $(lscpu 2>/dev/null | awk -F: '/^NUMA node\(s\)/{gsub(/[ \t]/,"",$2);print $2}') |"
  echo "| 内存总量 | $(free -h 2>/dev/null | awk '/^Mem:/{print $2}') |"
  echo "| DIMM 条数 | $(dmidecode -t memory 2>/dev/null | grep -cE '^[[:space:]]+Size: [0-9]') |"
  echo "| DIMM 速率 | $(dmidecode -t memory 2>/dev/null | awk -F: '/^[ \t]+Configured Memory Speed/{gsub(/[ \t]/,"",$2);print $2}' | sort -u | tr '\n' ' ') |"
  echo
  echo "## 4. GPU"
  echo
  echo '| GPU | 型号 | 显存 | VBIOS | 驱动 | 序列号 | PCI |'
  echo '|---|---|---|---|---|---|---|'
  nvidia-smi --query-gpu=index,name,memory.total,vbios_version,driver_version,serial,pci.bus_id --format=csv,noheader 2>/dev/null | awk -F', ' '{printf "| %s | %s | %s | %s | %s | %s | %s |\n",$1,$2,$3,$4,$5,$6,$7}'
  echo
  echo "GPU 拓扑矩阵: 见 \`06-gpu/03-nvidia-smi-topo-matrix.out\`"
  echo
  echo "## 5. 存储"
  echo
  echo '| 设备 | 型号 | 序列号 | 固件 | 容量 | 挂载 |'
  echo '|---|---|---|---|---|---|'
  for d in /dev/nvme?n1; do
    [ -e "$d" ] || continue
    c=$(nvme id-ctrl "$d" 2>/dev/null)
    mn=$(echo "$c" | awk -F: '/^mn /{gsub(/ +$/,"",$2);print $2}')
    sn=$(echo "$c" | awk -F: '/^sn /{gsub(/ +$/,"",$2);print $2}')
    fr=$(echo "$c" | awk -F: '/^fr /{gsub(/ +$/,"",$2);print $2}')
    sz=$(lsblk -dno SIZE "$d" 2>/dev/null)
    mp=$(lsblk -no MOUNTPOINTS "$d" 2>/dev/null | tr '\n' ' ' | sed 's/  */ /g')
    printf "| %s | %s | %s | %s | %s | %s |\n" "$d" "$mn" "$sn" "$fr" "$sz" "$mp"
  done
  for d in /dev/sd?; do
    [ -e "$d" ] || continue
    printf "| %s | %s | %s | %s | %s | %s |\n" "$d" "$(lsblk -dno MODEL "$d" 2>/dev/null)" "$(lsblk -dno SERIAL "$d" 2>/dev/null)" "" "$(lsblk -dno SIZE "$d" 2>/dev/null)" "$(lsblk -no MOUNTPOINTS "$d" 2>/dev/null | tr '\n' ' ')"
  done
  echo
  echo "## 6. 网络"
  echo
  echo '| 接口 | 状态 | 地址 | 驱动 | 版本 | 固件 |'
  echo '|---|---|---|---|---|---|'
  for i in $(ls /sys/class/net 2>/dev/null | grep -v lo); do
    st=$(cat "/sys/class/net/$i/operstate" 2>/dev/null)
    ad=$(ip -br addr show "$i" 2>/dev/null | awk '{$1="";$2="";print}' | sed 's/^ *//')
    dr=$(ethtool -i "$i" 2>/dev/null | awk -F': ' '/^driver:/{print $2}')
    dv=$(ethtool -i "$i" 2>/dev/null | awk -F': ' '/^version:/{print $2}')
    fw=$(ethtool -i "$i" 2>/dev/null | awk -F': ' '/^firmware-version:/{print $2}')
    printf "| %s | %s | %s | %s | %s | %s |\n" "$i" "$st" "$ad" "$dr" "$dv" "$fw"
  done
  echo
  echo "## 7. BMC / IPMI"
  echo
  echo '```'
  ipmitool mc info 2>/dev/null | head -12
  echo '```'
  echo
  echo "温度/风扇/电压 传感器读数: 见 \`10-ipmi/05-sensor-list.out\`、\`10-ipmi/07-sdr-elist.out\`"
  echo
  echo "## 8. 运行环境"
  echo
  echo '| 项 | 值 |'
  echo '|---|---|'
  echo "| NVIDIA 驱动 | $(nv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1); echo "${nv:-未安装}") |"
  echo "| GPU 数量 | $(nvidia-smi -L 2>/dev/null | wc -l) |"
  echo "| CUDA (nvcc) | $(c=$(nvcc --version 2>/dev/null | awk -F'release ' '/release/{split($2,a,",");print a[1]}'); echo "${c:-未安装}") |"
  echo "| CUDA 目录 | $(c=$(ls -d /usr/local/cuda* 2>/dev/null | tr '\n' ' '); echo "${c:-无}") |"
  echo "| Python | $(p=$(python3 --version 2>/dev/null); echo "${p:-未安装}") |"
  echo "| Docker | $(d=$(docker --version 2>/dev/null); echo "${d:-未安装}") |"
  echo "| Podman | $(d=$(podman --version 2>/dev/null); echo "${d:-未安装}") |"
  echo "| gcc | $(g=$(gcc -dumpversion 2>/dev/null); echo "${g:-未安装}") |"
  echo "| glibc | $(ldd --version 2>/dev/null | head -1 | awk '{print $NF}') |"
  echo
  echo "## 9. 采集清单"
  echo
  echo "- 明细清单(每项命令+状态): \`00-manifest.tsv\`"
  echo "- 缺失工具: \`00-missing-tools.txt\`"
  echo "- 采集日志: \`00-collect.log\`"
  echo
  echo "清单状态含义: \`OK\`=命令退出码 0；\`WARN\`=退出码非 0 但已取到数据（多为组件未安装/无该项）；\`FAIL\`=无任何输出。"
  echo
  echo "## 9.1 需关注状态"
  echo
  echo '```'
  awk -F'\t' '$2!="OK"{printf "[%s] %s  <- %s\n", $2, $1, $3}' "$MANIFEST"
  echo '```'
  echo
  echo "## 9.2 系统事件日志(SEL)使用率"
  echo
  echo '```'
  ipmitool sel info 2>/dev/null | head -10
  echo '```'
  echo
  echo "## 9.3 磁盘挂载（/data 相关）"
  echo
  echo '```'
  lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS 2>/dev/null
  echo
  findmnt /data 2>/dev/null
  echo
  grep -v '^#' /etc/fstab 2>/dev/null | grep -v '^$'
  echo '```'
  echo
  echo "## 10. 目录结构"
  echo
  echo '```'
  find "$OUT" -type f | sed "s|$OUT/||" | sort | head -200
  echo '```'
} > "$REPORT" 2>&1
echo "REPORT.md	OK	Markdown 汇总报告" >> "$MANIFEST"

# 归档
ARCHIVE="$OUT_ROOT/${HOST}-${TS}.tar.gz"
tar czf "$ARCHIVE" -C "$OUT_ROOT" "$(basename "$OUT")" 2>/dev/null \
  && echo "ARCHIVE	OK	$ARCHIVE" >> "$MANIFEST"

log "采集完成"
echo
echo "=============================================================="
echo "输出目录 : $OUT"
echo "汇总报告 : $REPORT"
echo "归档文件 : $ARCHIVE"
echo "采集项数 : $(wc -l < "$MANIFEST")  OK:$(awk -F'\t' '$2=="OK"' "$MANIFEST" | wc -l)  WARN:$(awk -F'\t' '$2=="WARN"' "$MANIFEST" | wc -l)  FAIL:$(awk -F'\t' '$2=="FAIL"' "$MANIFEST" | wc -l)"
echo "缺失工具 : $(sort -u "$MISSING" | tr '\n' ' ')"
echo "=============================================================="
echo
echo "--- 采集项状态统计 ---"
awk -F'\t' '{c[$2]++} END{for(k in c) printf "  %-6s %d\n", k, c[k]}' "$MANIFEST"
echo
echo "--- 需关注项（WARN：退出码非0但已取到数据；FAIL：无输出）---"
awk -F'\t' '$2!="OK"{print "  ["$2"] "$1"  <- "$3}' "$MANIFEST"
