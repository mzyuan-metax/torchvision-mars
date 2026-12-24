#!/usr/bin/env bash
# install_deps.sh — torchvision-mars 依赖安装（离线感知）
#
# 用法：
#   bash mars/scripts/install_deps.sh                 # 自动探测 venv 与 wheelhouse
#   WHEELHOUSE=/path/to/wheels bash mars/scripts/install_deps.sh
#
# 离线真卡机：pip --no-index --find-links <wheelhouse>；
# 在线环境回退 PyPI（仅开发机，真机必须离线口径）。
set -eu

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
REQ="$ROOT/mars/requirements.txt"

PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || { echo "ERROR: python 不可用" >&2; exit 1; }

# wheelhouse 探测：环境变量 > 常见离线路径
WHEELHOUSE="${WHEELHOUSE:-}"
if [ -z "$WHEELHOUSE" ]; then
    for c in "$HOME/wheels" "$HOME/wheelhouse" "$HOME/mars-build/pip_deps"; do
        [ -d "$c" ] && WHEELHOUSE="$c" && break
    done
fi

if [ -n "$WHEELHOUSE" ] && [ -d "$WHEELHOUSE" ]; then
    echo "[install_deps] offline mode: wheelhouse=$WHEELHOUSE"
    "$PY" -m pip install --no-index --find-links "$WHEELHOUSE" -r "$REQ"
else
    echo "[install_deps] WARNING: 未找到 wheelhouse，回退 PyPI（真机禁用此路径）" >&2
    "$PY" -m pip install -r "$REQ"
fi

echo "[install_deps] done. 可选：av 缺失时 VideoReader 用例将 SKIP。"