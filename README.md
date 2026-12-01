<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tqllm-logo-dark.png">
    <img src="docs/assets/tqllm-logo.png" alt="tqllm" width="360">
  </picture>
</p>

# tqLLM — branching conversations

A fork of [tqLLM](https://github.com/turbo-tan/tqllm) that shares the K/V cache across branching
conversations. A chat and its side requests — a subagent with its own system prompt, a side question,
an alternative reply — share one long prefix (the system prompt, the history, the task); today each
re-reads that prefix from scratch, so a side request's time-to-first-token is a full prefill of the
shared history. This fork shares the computed K/V so each request pays only for its own suffix. Every
addition is opt-in and off by default; with nothing enabled the server behaves exactly as upstream.

## Branching K/V — fork instead of re-prefill

When a request's prompt matches another conversation's stored prefix up to a kept turn boundary, the
server forks the branch into a free slot and **aliases the shared K/V pages** instead of re-prefilling
them. The branch computes only the suffix after the shared prefix; the parent keeps its state
untouched.

- **Opt-in:** set `TQLLM_KV_SHARE=on`.
- **Needs `--kv-store paged`** (or `tiered`) and **two or more slots** (`--np`). The load refuses a
  flat store or `--kv-compact` (TqCache rewrites old rows in place), naming the conflict.
- A request only forks when it shares a kept boundary of **at least 4096 tokens** with an idle
  conversation; a request that diverges before that prefills from the start.

## The park — keep a conversation whole while it is out

A request that displaces the slot's conversation (a subagent with its own system prompt, a side
question) **parks** it whole, at its live end — every K/V row plus the recurrent state — into host
memory. When the conversation returns, it **resumes there**, prefilling only what arrived in between.
This is the cached context that makes re-prefill instant, and it works at any slot count, including
`--np 1` where forking is impossible. Several conversations can be parked at once, and the server
switches between them as they return.

- Size the park above one conversation's rows: `--prompt-park-mb` must exceed roughly `tokens × 20 KB`
  at tq3, or the park refuses and the conversation is re-read from its last kept boundary.
- The prompt cache must be on; at one slot it is off by default, so pass `--prompt-cache on` (the load
  warns if it is missing).

## What it buys

On a long conversation, a side request's time-to-first-token drops from "prefill the whole history" to
"prefill the delta" — everything up to the kept boundary is reused byte-for-byte (shared pages are
read-only and identical, so outputs are unchanged). The gain grows with the shared prefix and is largest
exactly where agentic serving hurts: many short requests over one long shared conversation. A parked
conversation resumes at its live end instead of re-reading its body — on the one-slot production
geometry, continuing a chat after a subagent went from a full re-prefill to a ~0.3 s host→device
restore. It does not speed up a cold first request, and it only engages between conversations the
server can match.

## Enable it

```sh
TQLLM_KV_SHARE=on tqserve --model models/model.gguf --kv-store paged \
  --prompt-park 8 --prompt-park-mb 4096 --prompt-cache on --context 32768 --np 4 --port 8086
```

The load prints what it chose — the `KV share: on` line, how many extra full-context conversations
the K/V pool holds beyond the slots, and the park byte budget. Forks and park/resume events log under
`TQLLM_DEBUG=park` (`slot 1 forks slot 0's conversation at 6647`).

The repo ships container build and launch scripts that turn the feature on:

```sh
bash tools/launch/build-server.sh    # -> build/tqserve, built for this GPU
bash tools/launch/run-server.sh      # branch sharing on, one slot, 242k context
```

## Upstream: tqLLM

This is a fork of [tqLLM](https://github.com/turbo-tan/tqllm) — C++ inference for Qwen models on
NVIDIA GPUs (CUDA) and Apple Silicon (Metal) with an OpenAI-compatible HTTP server. See the upstream
repo for the full feature set, supported models, weight formats, GPU memory usage, the monitor, and
setup guides. The `docs/` here are the upstream docs at the base version (1.8.4); build and serve this
fork the same way, then add the flags above.
