#!/usr/bin/env bash
#
# build-server.sh — build tqserve from this checkout, inside a CUDA container.
#
# The host needs no compiler, CMake, CUDA toolkit or NCCL: they come from the
# image. The checkout is mounted READ-ONLY (the build cannot modify your
# sources) and only the binary directory is writable, so the result lands in
# <repo>/build/tqserve for run-server.sh to serve. Re-running it is incremental:
# only the files you changed recompile.
#
#   git clone <repo> ~/tqllm-kvunified && cd ~/tqllm-kvunified
#   bash tools/launch/build-server.sh
#   bash tools/launch/run-server.sh           # port 8080, see that script's header
#
# The binary directory is configured for /src inside the container, so never run
# cmake or ninja on it from the host (CMake refuses the cached source path, ninja
# tries to mkdir /src). The host tests need no CUDA: give them a build of their own
# (CONTRIBUTING.md, "CPU-only build"):
#   cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DTQLLM_CUDA=OFF
#   cmake --build build-cpu -j && ctest --test-dir build-cpu -L cpu --output-on-failure
#
# Env:
#   DOCKER [podman, else docker]  container CLI
#   IMAGE  [nvidia/cuda:13.0.1-devel-ubuntu24.04]
#   ARCH   []     CMAKE_CUDA_ARCHITECTURES ("86", "86;89;120", "native"); default:
#                 this GPU's compute capability, or the portable list when there is
#                 no GPU on the machine (a pure build box)
#   JOBS   [nproc]  parallel compile jobs
#   BUILD  [<repo>/build]  binary directory; may be outside the repo
#
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BUILD=${BUILD:-"$REPO/build"}
IMAGE=${IMAGE:-nvidia/cuda:13.0.1-devel-ubuntu24.04}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 4)}

die() { echo "FAIL: $*" >&2; exit 1; }

if [ -z "${DOCKER:-}" ]; then
    if command -v podman >/dev/null 2>&1; then DOCKER=podman
    elif command -v docker >/dev/null 2>&1; then DOCKER=docker
    else die "neither podman nor docker is on PATH (set DOCKER=...)"; fi
fi
command -v "$DOCKER" >/dev/null 2>&1 || die "no '$DOCKER' on PATH"

# Build for the GPU that is here: the binary stays small and every kernel it
# contains is one this card runs. Without a GPU (a build box, CI) use the
# portable list the Dockerfile ships.
if [ -z "${ARCH:-}" ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ' || true)"
    fi
    case "${ARCH:-}" in
        ''|*[!0-9]*) ARCH="86;89;120" ;;
    esac
fi

mkdir -p "$BUILD"

# The container-side steps as a plain file (no nested quoting). $BUILD is
# mounted at /src/build, the checkout read-only at /src.
STEP="$BUILD/.container-build.sh"
cat > "$STEP" <<'EOS'
set -euo pipefail
# The devel image has nvcc, g++ and the NCCL runtime; it lacks cmake/ninja and the
# NCCL headers. The noble mirror has flaked before (CDN 521s), so retry the whole
# update+install a few times instead of failing on the first try.
need=''
command -v cmake   >/dev/null 2>&1 || need="$need cmake"
command -v ninja   >/dev/null 2>&1 || need="$need ninja-build"
command -v g++     >/dev/null 2>&1 || need="$need g++"
command -v python3 >/dev/null 2>&1 || need="$need python3"
nccpkg=libnccl-dev
nccver="$(dpkg-query -W -f='${Version}' libnccl2 2>/dev/null || true)"
if [ -n "$nccver" ]; then nccpkg="libnccl-dev=$nccver"; fi
dpkg -s libnccl-dev >/dev/null 2>&1 || need="$need $nccpkg"
if [ -n "$need" ]; then
    ok=0
    for i in 1 2 3; do
        echo "== apt attempt $i:$need"
        if timeout 900 apt-get update && timeout 600 apt-get install -y --no-install-recommends $need; then ok=1; break; fi
        sleep 20
    done
    [ "$ok" = 1 ] || { echo "FAIL: apt failed 3 times (host network?)"; exit 1; }
    rm -rf /var/lib/apt/lists/*
fi

# A checkout that was moved (or a different tree) leaves an absolute source path in
# the cache and CMake refuses to reuse it; drop the cache and configure afresh.
if [ -f /src/build/CMakeCache.txt ]; then
    cached="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' /src/build/CMakeCache.txt | head -1)"
    if [ "$cached" != /src ]; then
        echo "== the build directory was configured for '$cached': reconfiguring"
        rm -rf /src/build/CMakeFiles /src/build/CMakeCache.txt
    fi
fi

echo "== configure (CUDA architectures: $ARCH)"
cmake -S /src -B /src/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$ARCH"
echo "== build tqserve (-j $JOBS)"
cmake --build /src/build --target tqserve -j "$JOBS"
ls -la /src/build/tqserve
EOS

echo "== tqserve: $REPO"
echo "   image  $IMAGE"
echo "   arch   $ARCH"
echo "   build  $BUILD"

# label=disable: the checkout keeps its host labels (nothing is relabelled), which
# is what a rootless container needs on an SELinux host such as Fedora. The GPU is
# passed only for a native-arch build (an explicit arch needs no device).
GPU=()
case "$ARCH" in *native*) if [ "$DOCKER" = docker ]; then GPU=(--gpus all); else GPU=(--device nvidia.com/gpu=all); fi ;; esac
"$DOCKER" run --rm \
    --security-opt label=disable \
    "${GPU[@]}" \
    -v "$REPO:/src:ro" \
    -v "$BUILD:/src/build" \
    -w /src \
    -e "ARCH=$ARCH" \
    -e "JOBS=$JOBS" \
    "$IMAGE" \
    bash /src/build/.container-build.sh

[ -x "$BUILD/tqserve" ] || die "the build ran but $BUILD/tqserve is missing"
echo "== BUILD OK: $BUILD/tqserve ($(du -h "$BUILD/tqserve" | cut -f1))"
echo "   serve it:  bash $HERE/run-server.sh"
