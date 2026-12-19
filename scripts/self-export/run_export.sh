#!/usr/bin/env bash
# run_export.sh — 自导出 Flare core 的启动脚本（默认 = 合格配置，方法见 docs/model-export.md §2.2）
#   来源：导出机 /root/flare1214_export_1217/run_qual_1219.sh 的参数化版本（2026-12-19 导出现役 core 的那条命令）。
# 用法：bash run_export.sh <checkpoint目录或配方别名> [GPU列表，默认 0-3] [额外 ignition export 参数...]
#   合格配置（默认）：--prefill-chunk-size 16384 --row-shard-prefill --row-shard-attention --packed-prefill，autotune default
#   环境变量：
#     Q       导出役根目录（默认 /root/qwen4_export_1211；recipes 检出在 $Q/src，venv 在 $Q/src/.venv）
#     D       任务目录（默认 /root/self_export_ops），放日志与标记
#     FLAGS   导出旗标；设为空串则导默认 core
#     DRYRUN=1  只打印命令不起导
#     FORCE=1   跳过「所选 GPU 必须空闲」的检查
#   标记：$D/DONE-<名字> / $D/FAIL-<名字>；日志 $D/export_<名字>.log（名字 = checkpoint 路径末段）
#   后台跑：远程起 nohup 会让通道挂到 EOF（启动其实成功），一律 DRYRUN 之外再用标记文件 + pgrep 事后确认。
set -u
CKPT=${1:?用法: bash run_export.sh <checkpoint目录或配方别名> [GPU列表] [额外参数...]}
GPUS=${2:-0-3}
shift $(( $# > 1 ? 2 : 1 ))
Q=${Q:-/root/qwen4_export_1211}
D=${D:-/root/self_export_ops}
FLAGS=${FLAGS-"--prefill-chunk-size 16384 --row-shard-prefill --row-shard-attention --packed-prefill"}
NAME=$(basename "$CKPT")
LOG=$D/export_$NAME.log
mkdir -p "$D"
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }

# "0-3,5" -> "0,1,2,3,5"
expand_gpus() {
  local out=() part a b i
  local IFS=,
  for part in $1; do
    if [[ $part == *-* ]]; then
      a=${part%-*}; b=${part#*-}
      for ((i = a; i <= b; i++)); do out+=("$i"); done
    else
      out+=("$part")
    fi
  done
  echo "${out[*]}"
}
LIST=$(expand_gpus "$GPUS")

export PATH=/root/.local/bin:/usr/local/bin:$PATH:$Q/rustenv/bin
export PROTOC=$Q/protoc/bin/protoc CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PKG_CONFIG_PATH=$Q/local/lib/pkgconfig
export LD_LIBRARY_PATH=$Q/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

cd "$Q/src" || { log "FAIL: recipes checkout missing: $Q/src"; exit 2; }
[ -x .venv/bin/ignition ] || { log "FAIL: ignition missing in $Q/src/.venv (uv sync first)"; exit 2; }

# 两处提交号写进日志头，事后可追溯是哪个 ignition / flashinfer 组合导的
REVS=$(grep -E 'hyperflare-inference.git|flashinfer.git' uv.lock | grep -oE '#[0-9a-f]{8,}' | awk '!seen[$0]++' | paste -sd' ' -)
if [ "${DRYRUN:-0}" = 1 ]; then
  echo "DRYRUN: (cd $Q/src && .venv/bin/ignition export $CKPT --gpus $GPUS $FLAGS $* --verbose)"
  exit 0
fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$LIST" 2>/dev/null | sort -n | tail -1)
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$LIST" 2>/dev/null | paste -sd+ -)
log "export START: $CKPT | gpus $GPUS | recipes $(git log -1 --format=%h 2>/dev/null || echo unknown) | uv.lock $REVS | flags: $FLAGS $* | gpu free MiB: $FREE"
if [ "${FORCE:-0}" != 1 ] && [ "${USED:-999999}" -gt 2048 ]; then
  log "FAIL: GPUs $GPUS in use (max used ${USED:-?} MiB); set FORCE=1 to override"
  exit 3
fi

rm -f "$D/DONE-$NAME" "$D/FAIL-$NAME"
ulimit -n 65536 2>/dev/null
# shellcheck disable=SC2086  # $FLAGS 需要按空格拆成多个参数
.venv/bin/ignition export "$CKPT" --gpus "$GPUS" $FLAGS "$@" --verbose >> "$LOG" 2>&1
rc=$?
log "export END rc=$rc | $(grep -oE 'Exported cache entry: \S+' "$LOG" | tail -1)"
[ "$rc" = 0 ] && touch "$D/DONE-$NAME" || touch "$D/FAIL-$NAME"
exit "$rc"
