#!/bin/bash
set -euo pipefail

function usage() {
    echo
    echo "Usage: $(basename "$0") [options ...]"
    echo
    echo "Options:"
    echo " --remove_cache. Default: 0"
    echo " --hpcc_path <hpcc_path>. Default: /opt/hpcc"
    echo " --hpcc_version. <hpcc_version>"
    echo " --build_type. <release|debug>. Default: release"
    echo " --enable_ninja. Default: 1"
    echo " --set_max_jobs. Default: 0"
    echo " --py_setup_cmd. <install|bdist_wheel>. Default: install"
    return 0
}

function err_msg() {
    echo "Error when parsing args. Abort"
}

vision_path="$(cd "$(dirname "$0")" && pwd)/../"
remove_cache=0
hpcc_path="/opt/hpcc"
hpcc_version=""
build_type="release"
enable_ninja=1
set_max_jobs=0
py_setup_cmd="install"

function print_info() {
    echo "====== CONFIG ======"
    echo "remove_cache: ${remove_cache}"
    echo "hpcc_path: ${hpcc_path}"
    echo "hpcc_version: ${hpcc_version}"
    echo "build_type: ${build_type}"
    echo "enable_ninja: ${enable_ninja}"
    echo "set_max_jobs: ${set_max_jobs}"
    echo "py_setup_cmd: ${py_setup_cmd}"
    echo "====== CONFIG ======"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --remove_cache)
            remove_cache=1
            shift 1
            ;;
        --hpcc_path)
            hpcc_path="$2"
            shift 2
            ;;
        --hpcc_version)
            hpcc_version="$2"
            shift 2
            ;;
        --build_type)
            build_type="$2"
            shift 2
            ;;
        --enable_ninja)
            enable_ninja=1
            shift 1
            ;;
        --set_max_jobs)
            set_max_jobs="$2"
            shift 2
            ;;
        --py_setup_cmd)
            py_setup_cmd="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            err_msg
            usage
            exit 1
            ;;
    esac
done

if [[ -z "${PYTORCH_BUILD_ARCH:-}" ]]; then
    export CUCC_TARGETS="htcore1000"
    echo "PYTORCH_BUILD_ARCH is empty, and CUCC_TARGETS is set by default htcore1000"
else
    export CUCC_TARGETS="${PYTORCH_BUILD_ARCH}"
    echo "CUCC_TARGETS is set by PYTORCH_BUILD_ARCH"
fi

print_info

pip install -r "${vision_path}/requirements.txt"

export HPCC_PATH="${hpcc_path%/}"
if [[ ! -d "${HPCC_PATH}" ]]; then
    echo "HPCC path does not exist: ${HPCC_PATH}"
    exit 1
fi

export PATH="${HPCC_PATH}/ffmpeg/bin:${HPCC_PATH}/tools/cu-bridge/tools:${PATH}"
export HPCC_CLANG_PATH="${HPCC_PATH}/htgpu_llvm/bin"
export LD_LIBRARY_PATH="${HPCC_PATH}/ffmpeg/lib:${HPCC_PATH}/ffmpeg/thirdparty/lib:${HPCC_PATH}/htgpu_llvm/lib:${HPCC_PATH}/lib:${HPCC_PATH}/ompi/lib:${LD_LIBRARY_PATH:-}"

cd "${vision_path}"
if [[ "${remove_cache}" != 0 ]]; then
    python setup.py clean
fi

if [[ "${build_type}" == "debug" ]]; then
    export DEBUG=1
fi
if [[ "${enable_ninja}" == 1 ]]; then
    export USE_NINJA=1
else
    export USE_NINJA=0
fi
if [[ "${set_max_jobs}" != 0 ]]; then
    export MAX_JOBS="${set_max_jobs}"
fi
if [[ "${hpcc_version}" != "" ]]; then
    export VISION_BUILD_HPCC_VERSION="${hpcc_version}"
fi

read -r -a py_setup_args <<< "${py_setup_cmd}"
if ! python setup.py "${py_setup_args[@]}"; then
    echo "Failed to build torchvision!"
    if [[ "${remove_cache}" != 0 ]]; then
        python setup.py clean
    fi
    exit 1
fi

if [[ "${remove_cache}" != 0 ]]; then
    python setup.py clean
fi

exit 0
