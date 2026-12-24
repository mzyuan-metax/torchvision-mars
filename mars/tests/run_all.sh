#!/usr/bin/env bash
# run_all.sh — torchvision-mars 功能测试一键 runner（真机 Mars GPU）
#
# 用法：
#   bash mars/tests/run_all.sh                # 默认 GPU1（CUDA_VISIBLE_DEVICES=1）
#   CUDA_VISIBLE_DEVICES=0 bash mars/tests/run_all.sh
#   PYTHON=/path/to/python bash mars/tests/run_all.sh
#
# 条件（文件头注明；缺失项自动 SKIP 并计入汇总）：
#   - Mars GPU + HTHPCC SDK（HPCC_PATH，默认 /opt/hpcc；本脚本自动 export，
#     且先于任何 import torch）
#   - 已安装 torchvision-mars wheel（_C / image / video_reader 三扩展）
#   - test_video：需要 ffmpeg 二进制（SDK ffmpeg 或系统 ffmpeg）+ pyav（参考解码）
#   - GPU 排队：存在 $HOME/.gpu-test.lock 时自动 flock（可用 GPU_LOCK 覆盖）
#
# 判定：各测试文件内 CUDA vs CPU / vs PIL / vs pyav 参考对拍，容差见各文件头。
# 退出码：0 = 全部通过（含 SKIP 不算失败）；1 = 存在 FAIL。
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

# ---- 环境（HPCC_PATH 先于 import torch；相对路径自检：ROOT 必须含 torchvision/）----
if [ ! -d "$ROOT/torchvision" ]; then
    echo "ERROR: $ROOT 不是 torchvision-mars 仓库根（缺 torchvision/）" >&2
    exit 2
fi
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export HPCC_CLANG_PATH="${HPCC_CLANG_PATH:-$HPCC_PATH/htgpu_llvm/bin}"
export CUDA_HOME="${CUDA_HOME:-$HPCC_PATH/tools/cu-bridge}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
# 源码树目录不得遮蔽已安装 wheel（仓库根含 torchvision/ 源码目录）
export PYTHONSAFEPATH=1

PY="${PYTHON:-python}"
command -v "$PY" >/dev/null 2>&1 || { echo "ERROR: python 不可用: $PY" >&2; exit 2; }

# GPU 排队锁（存在锁文件才排队；GPU_LOCK 可覆盖路径）
GPU_LOCK="${GPU_LOCK:-$HOME/.gpu-test.lock}"
LOCK_CMD=()
if [ -e "$GPU_LOCK" ] || [ -w "$(dirname "$GPU_LOCK" 2>/dev/null)" ]; then
    if command -v flock >/dev/null 2>&1 && [ -w "$(dirname "$GPU_LOCK")" ]; then
        LOCK_CMD=(flock -w "${GPU_LOCK_TIMEOUT:-7200}" "$GPU_LOCK")
    fi
fi

TESTS=(
    test_env_probe.py
    test_ops.py
    test_image.py
    test_video.py
    test_transforms.py
    test_models.py
    test_datasets_utils.py
    test_api_surface.py
)

cd "$HERE"   # 测试文件所在目录入 sys.path[0]；不含 torchvision/ 源码，用已安装 wheel
PASS=0; FAIL=0; SKIP=0
declare -a SUMMARY
for t in "${TESTS[@]}"; do
    echo ""
    echo "==================== $t ===================="
    if [ ${#LOCK_CMD[@]} -gt 0 ]; then
        "${LOCK_CMD[@]}" "$PY" "$HERE/$t"
    else
        "$PY" "$HERE/$t"
    fi
    rc=$?
    case $rc in
        0) PASS=$((PASS+1)); SUMMARY+=("PASS  $t") ;;
        2) SKIP=$((SKIP+1)); SUMMARY+=("SKIP  $t") ;;
        *) FAIL=$((FAIL+1)); SUMMARY+=("FAIL  $t (rc=$rc)") ;;
    esac
done

echo ""
echo "==================== SUMMARY ===================="
for s in "${SUMMARY[@]}"; do echo "$s"; done
echo "files: PASS=$PASS FAIL=$FAIL SKIP=$SKIP (total ${#TESTS[@]})"
[ "$FAIL" -eq 0 ] || exit 1
exit 0