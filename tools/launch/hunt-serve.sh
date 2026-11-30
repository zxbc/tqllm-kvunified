#!/usr/bin/env bash
#
# hunt-serve.sh — serve one arm of the tool-call corruption hunt (see
# docs/dev/tool-use-corruption-bug.md). Builds the binary first if needed
# (build-server.sh), then runs it in a container like run-server.sh, on port
# 8080, in the same production geometry (one slot, 242144 tokens, tq3, park 8
# / 16 GiB, production model, drafter, template and sampling). Only the arm's
# flags differ.
#
#   bash tools/launch/hunt-serve.sh base      # production config (the suspect)
#   bash tools/launch/hunt-serve.sh nocache   # --prompt-cache off (control: no reuse at all)
#   bash tools/launch/hunt-serve.sh exact     # base + --exact on (boundary resumes only, no live end)
#   bash tools/launch/hunt-serve.sh nodraft   # base without the drafter
#   bash tools/launch/hunt-serve.sh eager     # base + --graph-cache 0 (no captured graphs)
#   bash tools/launch/hunt-serve.sh flat      # flat store, sharing off (paged is the base arm)
#   bash tools/launch/hunt-serve.sh build     # build only, do not serve
#   bash tools/launch/hunt-serve.sh stop      # remove the hunt container
#
# The container is named tqllm-hunt (the production container is tqllm); the
# script refuses to start while the GPU holds more than 2 GiB, so it will not
# shadow the production server. Test it with:
#   python3 tools/launch/hunt_test.py --base-url http://127.0.0.1:8080 --side 1
#
# Env (same defaults as run-server.sh): PORT NP SLOT_CTX KV MODELS MODEL
# HEAD_HOST BIN DOCKER IMAGE PARK_MB, plus NO_BUILD=1 to skip the build step,
# and TQLLM_DEBUG / TQLLM_KV_DUMP / TQLLM_KV_HASH (passed through to the
# container; the dumps land in the container's /tmp, copy them out with:
# podman cp tqllm-hunt:/tmp/FILE .)
#
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

ARM="${1:-}"
MODEL=${MODEL:-thinklite-27B.i1-IQ4_XS.gguf}
DRAFT=Qwen3.8-27B-DFlash2-TQ3.gguf
VOCAB=atx_65536.txt
TEMPLATE=chat_template_oneline.txt
if [ -z "${MODELS:-}" ]; then
    if [ -f "$REPO/models/$MODEL" ]; then MODELS="$REPO/models"; else MODELS="$HOME/models"; fi
fi
BIN=${BIN:-"$REPO/build/tqserve"}
IMAGE=${IMAGE:-nvidia/cuda:13.0.1-devel-ubuntu24.04}
PORT=${PORT:-8080}
NP=${NP:-1}
SLOT_CTX=${SLOT_CTX:-242144}
KV=${KV:-tq3}
HEAD_HOST=${HEAD_HOST:-off}
PARK_MB=${PARK_MB:-16384}
CONTEXT=$((NP * SLOT_CTX))

die() { echo "FAIL: $*" >&2; exit 1; }

if [ -z "${DOCKER:-}" ]; then
    if command -v podman >/dev/null 2>&1; then DOCKER=podman
    elif command -v docker >/dev/null 2>&1; then DOCKER=docker
    else die "neither podman nor docker is on PATH (set DOCKER=...)"; fi
fi
command -v "$DOCKER" >/dev/null 2>&1 || die "no '$DOCKER' on PATH"

if [ "$ARM" = stop ]; then
    "$DOCKER" rm -f tqllm-hunt >/dev/null 2>&1 || true
    echo "stopped (container tqllm-hunt removed)"
    exit 0
fi
case "$ARM" in build) : ;; base|nocache|exact|nodraft|eager|flat) : ;; *)
    die "usage: $0 {base|nocache|exact|nodraft|eager|flat|build|stop}"
    ;; esac

# ---- build (skip with NO_BUILD=1; incremental, so cheap when up to date) ----
if [ "$ARM" != build ] && [ -z "${NO_BUILD:-}" ]; then
    if [ ! -x "$BIN" ]; then
        echo "== binary missing, building"
        bash "$HERE/build-server.sh"
    else
        stale="$(find "$REPO/src" "$REPO/tools" "$REPO/CMakeLists.txt" -newer "$BIN" \
            \( -name '*.cpp' -o -name '*.hpp' -o -name '*.cu' -o -name '*.cuh' -o -name 'CMakeLists.txt' \) \
            -print -quit 2>/dev/null || true)"
        if [ -n "$stale" ]; then
            echo "== $stale is newer than the binary, rebuilding"
            bash "$HERE/build-server.sh"
        fi
    fi
fi
if [ "$ARM" = build ]; then
    [ -z "${NO_BUILD:-}" ] && bash "$HERE/build-server.sh" || true
    [ -x "$BIN" ] || die "no server binary at $BIN"
    echo "build step done"
    exit 0
fi

# ---- arm flags (everything else is the production config) ----
SHARE=on; KVSTORE=paged; DRAFT_ON=1; PCARGS=(--prompt-cache on --prompt-park 8 --prompt-park-mb "$PARK_MB" --exact off); EXTRA=()
case "$ARM" in
    nocache)  PCARGS=(--prompt-cache off --prompt-park 0) ;;
    exact)    PCARGS=(--prompt-cache on --prompt-park 8 --prompt-park-mb "$PARK_MB" --exact on) ;;
    nodraft)  DRAFT_ON=0 ;;
    eager)    EXTRA+=(--graph-cache 0) ;;
    flat)     KVSTORE=flat; SHARE=off ;;
esac
[ "$KVSTORE" = paged ] || [ "$KVSTORE" = flat ] || die "KVSTORE must be paged or flat"
if [ "$SHARE" = on ] && [ "$KVSTORE" != paged ]; then
    die "the $ARM arm sets SHARE=on but KVSTORE=$KVSTORE (use flat with SHARE=off)"
fi
for f in "$MODEL" "$VOCAB" "$TEMPLATE"; do
    [ -f "$MODELS/$f" ] || die "no $f in $MODELS (set MODELS=...)"
done
if [ "$DRAFT_ON" = 1 ]; then
    [ -f "$MODELS/$DRAFT" ] || die "no $DRAFT in $MODELS (set MODELS=... or NO draft arm)"
fi
[ -x "$BIN" ] || die "no server binary at $BIN — build first: bash $HERE/hunt-serve.sh build"

if "$DOCKER" ps -a --format '{{.Names}}' | grep -qx tqllm-hunt; then
    die "a container named 'tqllm-hunt' already exists (stop it first: $0 stop)"
fi
USED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
case "$USED" in ''|*[!0-9]*) USED=0 ;; esac
if [ "$USED" -gt 2048 ]; then
    die "the GPU holds ${USED} MB — stop the other server first (this one wants the card to itself)"
fi

DRAFT_ARGS=()
if [ "$DRAFT_ON" = 1 ]; then
    DRAFT_ARGS=(-md "/models/$DRAFT" --draft-vocab "/models/$VOCAB" --draft-max 7)
fi

GPU=()
if [ "$DOCKER" = docker ]; then GPU=(--gpus all); else GPU=(--device nvidia.com/gpu=all); fi
DBG=()
if [ -n "${TQLLM_DEBUG:-}" ]; then DBG+=(-e "TQLLM_DEBUG=$TQLLM_DEBUG"); fi
if [ -n "${TQLLM_KV_DUMP:-}" ]; then DBG+=(-e "TQLLM_KV_DUMP=$TQLLM_KV_DUMP"); fi
if [ -n "${TQLLM_KV_HASH:-}" ]; then DBG+=(-e "TQLLM_KV_HASH=$TQLLM_KV_HASH"); fi
if [ -n "${TQLLM_PARK_HASH:-}" ]; then DBG+=(-e "TQLLM_PARK_HASH=$TQLLM_PARK_HASH"); fi

echo "== hunt arm: $ARM"
echo "   binary   $BIN"
echo "   model    $MODELS/$MODEL"
echo "   slots    $NP x $SLOT_CTX tokens, KV $KV, $KVSTORE store, share $SHARE"
echo "   flags    ${PCARGS[*]} ${EXTRA[*]:-}"
echo "   port     $PORT (container tqllm-hunt)"
echo

exec "$DOCKER" run --rm --name tqllm-hunt \
    --security-opt label=disable \
    "${GPU[@]}" \
    -p "$PORT:$PORT" \
    -v "$MODELS:/models:ro" \
    -v "$(dirname "$BIN"):/tqbin:ro" \
    -w /tmp \
    -e TQLLM_KV_SHARE="$SHARE" \
    "${DBG[@]}" \
    "$IMAGE" \
    "/tqbin/$(basename "$BIN")" \
        --host 0.0.0.0 --port "$PORT" \
        --model "/models/$MODEL" \
        "${DRAFT_ARGS[@]}" \
        --context "$CONTEXT" \
        --np "$NP" \
        --kv "$KV" \
        --kv-store "$KVSTORE" \
        "${PCARGS[@]}" \
        "${EXTRA[@]}" \
        -ub 2048 \
        --max-tokens 32768 \
        --embed-host on \
        --head-host "$HEAD_HOST" \
        --jinja \
        --reasoning on \
        --reasoning-effort xhigh \
        --reasoning-budget 16384 \
        --reasoning-budget-message "... STOP reasoning right now and act." \
        --top-k 20 --top-p 0.95 \
        --chat-template-file "/models/$TEMPLATE"
