#!/usr/bin/env bash
#
# run-server.sh — serve the binary build-server.sh produced, on port 8080.
#
# Same model, drafter, chat template and sampling as the production tqllm.sh, on
# the branch-sharing build: paged KV, TQLLM_KV_SHARE=on, the prompt park, and the
# prompt cache on. Defaults are the production geometry — one slot, 242144 tokens,
# tq3 KV — so this is a drop-in replacement for the current server.
#
#   bash tools/launch/run-server.sh          # foreground; Ctrl-C stops it
#   bash tools/launch/run-server.sh stop     # or remove a leftover container
#
# One slot cannot fork (a fork needs the parent's slot plus a second FREE slot), but
# it still keeps the conversation: when a request displaces the slot — a subagent
# with its own system prompt — the chat is parked whole and resumes at its end
# instead of re-reading its body. Raise NP to also fork:
#   NP=2 -> 121072 tokens per conversation, one branch at a time
#   NP=3 ->  80714 tokens per conversation, two branches
#
# Env (defaults in brackets):
#   PORT [8080]            published and served port
#   NP [1]                 slots (>= 2 to actually fork)
#   SLOT_CTX [242144]      tokens per conversation (--context is NP * SLOT_CTX)
#   KV [tq3]               KV codec (tq3 = production; bf16 = exact, ~4x the VRAM)
#   KVSTORE [paged]        paged (sharing) or flat (production clone; needs SHARE=off)
#   SHARE [on]             TQLLM_KV_SHARE; off = production behaviour
#   PARK_MB [16384]        host RAM cap for parked conversations (must exceed one
#                          conversation: ~20 KB/token at tq3, so ~5 GiB at 242k)
#   MODELS [$HOME/models]  where the model, drafter, vocab and template live
#   MODEL  [thinklite-27B.i1-IQ4_XS.gguf]
#   HEAD_HOST [off]        on = ~1 GB less VRAM (same answers)
#   BIN  [<repo>/build/tqserve]   the server binary
#   DOCKER [podman, else docker]
#   IMAGE  [nvidia/cuda:13.0.1-devel-ubuntu24.04]
#
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

MODEL=${MODEL:-thinklite-27B.i1-IQ4_XS.gguf}
# models/ in the checkout when it holds this model (the README's layout), else ~/models
if [ -z "${MODELS:-}" ]; then
    if [ -f "$REPO/models/$MODEL" ]; then MODELS="$REPO/models"; else MODELS="$HOME/models"; fi
fi
BIN=${BIN:-"$REPO/build/tqserve"}
IMAGE=${IMAGE:-nvidia/cuda:13.0.1-devel-ubuntu24.04}
PORT=${PORT:-8080}
NP=${NP:-1}
SLOT_CTX=${SLOT_CTX:-242144}
KV=${KV:-tq3}
KVSTORE=${KVSTORE:-paged}
SHARE=${SHARE:-on}
HEAD_HOST=${HEAD_HOST:-off}
PARK_MB=${PARK_MB:-16384}
DRAFT=Qwen3.8-27B-DFlash2-TQ3.gguf
VOCAB=atx_65536.txt
TEMPLATE=chat_template_oneline.txt
CONTEXT=$((NP * SLOT_CTX))

die() { echo "FAIL: $*" >&2; exit 1; }

if [ -z "${DOCKER:-}" ]; then
    if command -v podman >/dev/null 2>&1; then DOCKER=podman
    elif command -v docker >/dev/null 2>&1; then DOCKER=docker
    else die "neither podman nor docker is on PATH (set DOCKER=...)"; fi
fi
command -v "$DOCKER" >/dev/null 2>&1 || die "no '$DOCKER' on PATH"

if [ "${1:-}" = stop ]; then
    "$DOCKER" rm -f tqllm >/dev/null 2>&1 || true
    echo "stopped (container tqllm removed)"
    exit 0
fi
[ $# -eq 0 ] || die "usage: $0 [stop]"

[ -x "$BIN" ] || die "no server binary at $BIN — build it first:
    bash $HERE/build-server.sh"
[ "$KVSTORE" = paged ] || [ "$KVSTORE" = flat ] || die "KVSTORE must be paged or flat"
[ "$SHARE" = on ] || [ "$SHARE" = off ] || die "SHARE must be on or off"
if [ "$SHARE" = on ] && [ "$KVSTORE" != paged ]; then
    die "SHARE=on needs KVSTORE=paged (a shared page must never change; the flat store
    rewrites one page per conversation)"
fi
for f in "$MODEL" "$DRAFT" "$VOCAB" "$TEMPLATE"; do
    [ -f "$MODELS/$f" ] || die "no $f in $MODELS (set MODELS=...)"
done

# a source file newer than the binary means the build is stale
stale="$(find "$REPO/src" "$REPO/tools" "$REPO/CMakeLists.txt" -newer "$BIN" \
    \( -name '*.cpp' -o -name '*.hpp' -o -name '*.cu' -o -name '*.cuh' -o -name 'CMakeLists.txt' \) \
    -print -quit 2>/dev/null || true)"
if [ -n "$stale" ]; then
    echo "WARN: $stale is newer than the binary — run tools/launch/build-server.sh to pick it up"
fi

if "$DOCKER" ps -a --format '{{.Names}}' | grep -qx tqllm; then
    die "a container named 'tqllm' already exists (the production server?).
    stop and remove it first:   bash $HERE/run-server.sh stop   (or: $DOCKER rm -f tqllm)"
fi
USED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
case "$USED" in ''|*[!0-9]*) USED=0 ;; esac
if [ "$USED" -gt 2048 ]; then
    die "the GPU holds ${USED} MB — stop the other server first (this one wants the card to itself)"
fi

echo "== tqllm (v1.8.4 + branch sharing)"
echo "   binary   $BIN"
echo "   models   $MODELS/$MODEL"
echo "   slots    $NP x $SLOT_CTX tokens (--context $CONTEXT total), KV $KV, $KVSTORE store"
if [ "$SHARE" = on ]; then
    if [ "$NP" -ge 2 ]; then
        echo "   sharing  on — a branch forks into a free slot; park ${PARK_MB} MiB host"
    else
        echo "   sharing  on, one slot: a side request (subagent) parks this conversation and"
        echo "            the chat resumes at its end when it returns; park ${PARK_MB} MiB host"
        echo "            (NP=2 also forks instead of parking)"
    fi
else
    echo "   sharing  off — production behaviour"
fi
echo "   port     $PORT (0.0.0.0), head-host $HEAD_HOST"
echo

# The binary directory is mounted rather than the whole checkout: the container
# needs the executable and nothing else from the tree. label=disable keeps the
# host's SELinux labels untouched (a rootless container on Fedora needs this).
GPU=()
if [ "$DOCKER" = docker ]; then GPU=(--gpus all); else GPU=(--device nvidia.com/gpu=all); fi
DBG=()
if [ -n "${TQLLM_DEBUG:-}" ]; then DBG=(-e "TQLLM_DEBUG=$TQLLM_DEBUG"); fi
exec "$DOCKER" run --rm --name tqllm \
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
        -md "/models/$DRAFT" \
        --draft-vocab "/models/$VOCAB" \
        --draft-max 7 \
        --context "$CONTEXT" \
        --np "$NP" \
        --kv "$KV" \
        --kv-store "$KVSTORE" \
        --prompt-park 8 --prompt-park-mb "$PARK_MB" \
        --prompt-cache on \
        --exact off \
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
