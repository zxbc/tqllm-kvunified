# Bug hunt: tool-call arguments corrupted after a prefix-cache resume

Status: in progress. The prefix-cache machinery was traced end to end and most of it verified
internally consistent (see "Ruled out"). What remains are narrow leads that need host-side
experiments; the A/B plan at the end runs through `tools/launch/hunt-serve.sh` (one server start
per arm) and `tools/launch/hunt_test.py` (the two-turn canary test). Treat this hunt as the same
family as `docs/dev/bug-hunt-repeat-output.md` (repeat/stop after a park restore) until proven
otherwise: both are fluent-wrong output that only appears once a conversation has been resumed.

## Symptom

Session "Jellyfish animation" (`the session`, read via `session.messages`):
turn 1 is clean; turn 2 ("zoom in to one jellyfish and use vision critique") writes files with
garbled tool-call arguments — `359` where `cam` / `1` belongs, missing quotes, `in23 batches`.
The tokens are valid vocabulary tokens; the *content* is wrong, and the surrounding text is
otherwise coherent. Onset is from turn 2 on, i.e. the first time the conversation is resumed
from the prefix cache instead of prefilled cold.

This is a different surface from the repeat bug (whole blocks repeated): here single tokens are
substituted or dropped inside structured output. Both point at the same place — the target's
state after a resume — because verify only accepts tokens the target's own argmax agrees with,
so the target's logits must already be wrong.

## Geometry of the production server (`tools/launch/run-server.sh`)

NP=1, SLOT_CTX=242144, KV=tq3, `--kv-store paged`, `TQLLM_KV_SHARE=on`, `--prompt-park 8
--prompt-park-mb 16384`, `--prompt-cache on`, `--exact off`, `-ub 2048`, DFlash2 drafter, GB10
(cc >= 10, so `defer` is on). The 3090 test host is cc 8.6, `defer` off — every repro must note
which host ran it.

## `--prompt-cache on` is effective, and it is the switch the bug rides on

`pc_on = opt.prompt_cache_set ? opt.prompt_cache : (slots > 1 || kv_cmp)`
(`src/models/qwen/qwen35/qwen35_engine.hpp:162`). At one slot without the flag the cache is off
by default, so `--prompt-cache on` is the master switch for every prefix reuse. The "old
prompt-cache on path is turned off" note the user recalled is: README.md:64-65 ("at one slot it
is off by default, so pass `--prompt-cache on` (the load warns if it is missing)") and the
load-time warning at `src/models/qwen/qwen35/qwen35_load.cpp:460-462` (KV share without the
prompt cache: "nothing can fork or be parked"). The production script passes the flag, so the
mechanism is live; the bug, which only appears when a resume happens, is directly tied to it.

## What can actually move state at NP=1

No forks (a fork needs the parent's slot plus a second free slot), no protected stores, no
cross-slot machinery. Two resume mechanisms exist:

1. **Live-end resume** — the same conversation's next turn finds its state still in the slot
   (`pc_match` returns the live end, `which == 1`, `qwen35_forward.cpp:261`). Nothing is copied.
2. **Park round trip** — a side request displaces the conversation: `park_live` saves it to the
   park, the side request runs, `park_swap` → `restore_kept` brings it back
   (`qwen35_forward.cpp:2044-2138`).

`evict_slot` (pool pressure) is the third path but it drops every kept boundary
(`pc_drop()`, `qwen35_forward.cpp:2337`), so its next request only re-prefills or resumes from
the park; it cannot resume stale in-slot state.

## Ruled out by code reading

1. **Boundary token mismatch.** `pc_best` verifies token equality with `std::equal` before
   accepting a boundary (`qwen35_engine.hpp:247-268`); the image gate only shortens the reuse.
   Rows [0, P0) were written from exactly the tokens the resume claims.
2. **Boundary state capture.** The recurrent state at a boundary is copied right after the
   chunk that ends exactly there (`qwen35_spec.cpp:373-375`), and the prefill loop splits the
   chunk exactly at `snap` (`qwen35_spec.cpp:331`), so the capture point always exists.
3. **`kv_kept_rows` layout.** Save and restore are the same function, symmetric; the partial
   page's row count is computed identically in both directions (`qwen35_forward.cpp:1959-1993`).
   The blob is in logical row order (== the flat layout), so writing it back through the slot's
   *current* page table is well-defined whether the store is paged or flat, and pool pages are
   never relocated for a store's life (comment at `qwen35_forward.cpp:1957`).
4. **The conv ring `cur`** (lead 2 in `bug-hunt-repeat-output.md`). The conv buffer is
   position-independent — "state read from `in`, final state written to `out`"
   (`qwen35_kernels.cuh:108-129`) — and both save and restore anchor to the buffer the current
   `cur` names (`pc_copy_dir`, `qwen35_forward.cpp:228-237`); the next eager kernel reads the
   buffer of the same `cur` (`qwen35_spec.cpp:105`). The blob does not need to carry `cur`.
   `NSLOT = 2` is a pipeline double buffer (`qwen35_spec.cpp:122`), not a positional ring, and
   `flush_pending` mirrors the kernel replay (`qwen35_forward.cpp:1757-1778`). A `cur` desync
   would cost at most one stale conv step (~3 tokens of small conv error) — not garbling.
5. **Deferred commit (cc >= 10).** `verify_async` flushes the pending path before *every*
   verify, prefill chunks included (`qwen35_engine.hpp:1089`); `park_live` flushes before
   saving (`qwen35_forward.cpp:2052`, fix `b656886`); `dflash_step` flushes at its start
   (`qwen35_spec.cpp:468`). The live-end resume path reaches the flush through the prefill's
   first `verify_async`, so the last step's deferred path is always materialized at the right
   position before new tokens are processed.
6. **Stale bookkeeping after eviction.** `evict_active_slot` `pc_drop()`s every boundary
   (`qwen35_forward.cpp:2337`); with all boundaries zero, `pc_best` cannot return a nonzero
   resume, so a rebuilt store is only ever prefilled from 0 (or restored whole from the park).
7. **Drafter ring bytes.** The park saves the drafter ring whole (`dfl_park_bytes` =
   `ring * kvheads * hd * 2`, `qwen35_engine.hpp:413-415`), which matches the allocation
   (`qwen35_load.cpp:1066-1069`); no overflow. The ring is indexed by absolute
   `pos % ring` (`qwen35_kernels.cuh:162`), so a verbatim copy is self-consistent. A bad
   restored draft can only lower acceptance — the target verifies every token.
8. **A refused park put.** `park_live` ignores the put result (`(void)park_->put`,
   `qwen35_forward.cpp:2058`); on refusal the conversation simply stays in the slot, and the
   next request's `pc_seq.assign` (`qwen35_spec.cpp:277`) replaces the bookkeeping wholesale.
   That loses the cache (re-prefill), it does not corrupt.
9. **Shared-prefix side requests** (a subagent inheriting the system prompt). The resume
   boundary is always ≤ the shared prefix, where the rows are token-identical for both
   conversations, so they are valid for the incoming prompt.
10. **The accept path.** `accept` (`qwen35_spec.cpp:446-465`) is strict in both branches:
    greedy accepts a draft token only while `draft[j] == res[j]` (the target's own argmax at
    that column) and the bonus token is the target's prediction; the sampling branch draws every
    column's exact Gumbel sample keyed by the sampled token's position, so each output token is
    an exact sample of the target at its own prefix. A garbled token therefore implies the
    target's state (or the `res` source) was wrong at that prefix, not the accept logic.
11. **The prefill head handoff under a resume.** A resume changes the final chunk's shape
    (P0 > 0), and `verify_async` places the head output shape-aware: `v_tok[0]` when the chunk
    is longer than NVER (the head pass runs on the last position only, into column 0) and
    `v_tok[n-1]` when it is not (`engine.hpp:1132-1134`), with `next = h_tok[0]`
    (`qwen35_spec.cpp:401`) matching the `final_top16` layout comment (`qwen35_spec.cpp:323-326`).
12. **The fork `detach_shared` path.** The whole block in `dflash_begin`
    (`qwen35_spec.cpp:245-266`) is guarded by `kv_seq->shared_upto() > 0`; at one slot nothing
    ever forks (a fork needs the parent's slot plus a free second slot), so it is dead code in
    the production geometry. Even where it does run, its `fill_kv_pages()` bumps `kv_gen`
    internally (`qwen35_load.cpp:549`), so a captured graph cannot outlive the page-table
    rebuild.
13. **`kv_gen` bookkeeping.** The generation and the table it guards travel as one unit:
    `swap_seq` swaps `kv_pages`, `kv_gen` and every state buffer together
    (`qwen35_forward.cpp:535-562`), and every path that rebuilds or destroys the table goes
    through a bump — `fill_kv_pages` (`qwen35_load.cpp:549`) and the eviction
    (`qwen35_forward.cpp:2342`). A parked conversation's graphs are keyed by the generation that
    re-attaches to the same table on restore.

## What remains, ranked

1. **Restored-state fidelity of the park round trip (proven reproducible, shared with the repeat
   bug).** The park copy is byte-exact for KV rows in code, but the recurrent state at the
   boundary is only as good as its capture plus the in-place update paths (`gdn_whole` vs
   stash-replay, deferred replay). The 3090 run of 2026-11-30 (progress log) proved it: the
   live-end resume is clean 5/5, the park round trip garbles 5/5. The defect is in the
   save/restore, and is now to be *localized* (rows vs conv/rec state vs drafter ring vs
   bookkeeping; the +56 boundary anomaly below is a further clue).
2. **Graph-replay staleness on the decode verify.** Decode runs on captured graphs keyed by
   `(n, cur, sp, bucket, kv_gen, active, tree_step, ...)` (`qwen35_engine.hpp:1110-1114`);
   `kv_gen` was the P1 fix (`9fe88d8`). Every *content* the graph reads — stash buffers,
   pending path, state buffers — is addressed by keyed identity, which holds today, but this is
   the one class of bug a code read cannot close. The `--graph-cache 0` arm tests it directly.
3. **Chunk-grid drift as an amplifier, not a cause.** A resume at a live end (off the cold
   chunk grid, `qwen35_spec.cpp:289-297`) prefills the suffix with different chunk boundaries
   than a cold run; that only changes bf16 accumulation order. It cannot garble by itself, but
   it could tip a boundary case sitting on top of a small state error.

## `--prompt-park` / `--prompt-park-mb` review (no conflict, three design notes)

The two flags compose: the park is the *only* save/restore at NP=1 (the fork path needs
≥ 2 slots), so `--prompt-park` with `--prompt-cache on` is the intended production pair.
Explicit `--prompt-park 8` skips the auto-sizing guard (`park_init`,
`qwen35_forward.cpp:1881-1911`, the `n < 0` path); per-space buffers are allocated to fit when
used, and the 16 GiB byte budget is enforced in `LocalStore::put`
(`src/kv/conversation_state.cpp:27-37`): a single blob over the budget is refused outright,
otherwise victims are dropped in park order (dead/retired first, then the oldest live one no
queued request waits for; never the conversation being put).

Notes, not proven bugs:

1. **Refusals are invisible.** `park_live` discards the put result and the debug print of put
   outcomes was reverted (`15e09bb`). A conversation whose live-end blob exceeds 16 GiB
   (reachable at a 242K context) is never parked, silently; the next side request then destroys
   its state and the conversation re-prefills. Check the monitor's `LocalStore::Stats`
   (`refused` / `no_room`) on the production host.
2. **Every side request re-parks the whole conversation** — a full `[0, pos)` KV copy to host
   and back per displacement. Correct, but a throughput cliff at long contexts.
3. **`--prompt-park 0` + `TQLLM_KV_SHARE=on` at NP=1** passes the load checks (the warning at
   `qwen35_load.cpp:460-462` only fires when the prompt cache is off) yet a side request
   destroys the live state with nowhere to park it. A warning here would be cheap.

## Hunt scripts (host-side)

Two scripts in `tools/launch/` carry the A/B plan; they were pre-checked in the sandbox
(`bash -n`, `py_compile`, the test's `--selftest`, and an end-to-end run against a mock server
that mimics the real response shape — both the clean path, exit 0, and a corrupted echo, exit 1
with positioned snippets).

`bash tools/launch/hunt-serve.sh <arm>` — one server start per arm. Builds the binary if
missing or stale (same `build-server.sh` as production; `NO_BUILD=1` skips), checks the model,
drafter and template files are present, refuses to start while the GPU holds more than 2 GiB,
and runs the server in a container named `tqllm-hunt` (production is `tqllm`) on port 8080 with
the full production geometry — one slot × 242144, KV tq3, paged, share on, park 8 / 16 GiB, the
production model, drafter and template, reasoning on — changing only the arm's flags:

| arm | differs from production by | isolates |
|---|---|---|
| `base` | nothing | the production configuration itself (the suspect) |
| `nocache` | `--prompt-cache off --prompt-park 0` | the whole cache: if it still garbles, the bug is not the cache |
| `exact` | `--exact on` (on top of the rest) | live-end vs boundary-only resumes (`pc_best` skips the live end) |
| `nodraft` | no drafter (no `-md`, no draft vocab, no `--draft-max`) | target state vs the draft/verify path |
| `eager` | `--graph-cache 0` | captured-graph staleness (lead 2 above) |
| `flat` | `TQLLM_KV_SHARE=off`, flat KV store | paged page tables vs a flat layout |

`python3 tools/launch/hunt_test.py ...` — the test. Two turns plus an optional side request:
turn 1 makes the model save a deterministic ~4 KiB canary (confusable words, numbers and hex,
seeded by the run number) through a `write_file` tool call; the assistant's turn-1 reply is
echoed back in full (content, `reasoning_content`, the tool calls verbatim with the raw
arguments string, one `role:tool` result per call — the shape a real client sends, so the
turn-2 prompt matches the stored conversation all the way to the live end); `--side 1` fires
one unrelated request in a different conversation, which at one slot parks the test
conversation whole; turn 2 must re-emit the same canary byte for byte. The canary lives in the
user message, so the expected text is ground truth independent of the model's turn-1 output.
Exit 0: every turn matched and the runs resumed; 1: a mismatch (garble), with positioned
`expected/got` snippets; 2: everything matched but no run resumed (inconclusive).

- `--side 0` — turn 2 resumes the still-live end (no park round trip).
- `--side 1` — turn 2 resumes after a park save/restore round trip.
- `--echo full|stub` — `full` (default) is the real-client echo; `stub` is the old short echo
  (`{"role":"assistant","content":...}` only), kept for A/B.
- `--runs N` — N fresh conversations (default 3).
- `--tag NAME` — labels the summary line; use it to record which arm/config produced it.
- Each run self-checks its resume from the telemetry and prints a verdict (`live-end`,
  `prompt-end`, `shallow=N`, `none`): a run whose turn 2 did not resume (the park arm of the
  old stub echo always did) is flagged as testing nothing, not counted as a pass.
- Telemetry line per run: `pt`/`ct` token counts, `reused` = `timings.prompt_reused` (the
  resume size — `live-end` needs `t2_reused ≈ pt1 + ct1`; a zero means the resume did not
  happen and the run does not test the suspect path), `draft=x/y` the drafter's
  proposes/accepts, `fin` the finish reason.

## A/B plan (host-side; note the host — 3090 cc 8.6 defer off vs GB10 cc >= 10 defer on)

One server start per arm (`bash tools/launch/hunt-serve.sh <arm>`), then the test for both
resume shapes once it is healthy. Run `base` first — if its `--side 1` passes clean on the
test host, note the host and the arm in every later run.

With the full echo, both arms are expected to show a deep `t2_reused` (≈ `pt1 + ct1`, the
whole turn-1 conversation) — that is the resume depth production actually hits. If a park arm
prints `none` or `shallow`, the echo diverged from the tokens the model generated (formatting
drift between the generated stream and the template re-render of the echoed message); the run
is then inconclusive — retry (the canary changes per run) before drawing any conclusion, and
if it persists, capture `TQLLM_DEBUG=pcimg` to see the boundary the server actually matched.

```bash
bash tools/launch/hunt-serve.sh stop
bash tools/launch/hunt-serve.sh base          # then, once /health answers:
python3 tools/launch/hunt_test.py --side 0 --runs 5 --tag base-live
python3 tools/launch/hunt_test.py --side 1 --runs 5 --tag base-park
bash tools/launch/hunt-serve.sh stop
```

Then, one at a time (each with both `--side 0` and `--side 1`):

1. `nocache` — control; the garbling must vanish. If it does not, the bug is not the cache.
2. `exact` — boundary-only resumes; separates the live-end save/restore from the boundary one.
3. `nodraft` — separates the target's state from the draft/verify path (the accept path is
   strict, see "Ruled out" 10, so this should not change anything — a surprise here points at
   `res` being computed on the wrong columns).
4. `eager` — no captured graphs; the direct test of lead 2 (graph-replay staleness).
5. `flat` — no paged table, no sharing; if the garbling survives, the damage is in the model
   state itself, not in the KV machinery.

On every arm where it garbles, add `TQLLM_DEBUG=pcimg,steps,draft` to the serve command (it is
passed through to the container) and keep the server log: `pcimg` logs each request's resume
boundary, `steps` the accept decisions. For the two arms that disagree, byte-diff the prefix
with `TQLLM_KV_DUMP=FILE` (dumped after every prefill, `qwen35_spec.cpp:393`), and localize
with `TQLLM_DEBUG=tf_dump:FILE` (teacher-forced argmax per position; the first divergence
splits the damage into the prefix, the first positions after P0, or later).

Correlate every garbled run with: the resume boundary (`pcimg`), whether a park put happened
(monitor `LocalStore` stats), the host's cc (`defer`), and the arm.

## Open questions

- Does the garbling need the park round trip, or does it hit the pure live-end resume too?
  — **Answered 2026-11-30 (3090): it needs the round trip.** The pure live-end resume is clean
  5/5 at the same resume depth; the park arm garbles 5/5.
- What was the +56 boundary? — **Answered 2026-11-30 (pcimg log): a telemetry artifact.** All
  five park-arm T2s resumed exactly at the parked live end (5961/5896/5919/5959/5850, each
  "resume at N (last message)" + "N of M prompt tokens reused"). The 6017/5952 the client saw in
  runs 1–2 are those runs' *own* T2 `pc_snap` values, reported instead of P0 because the
  `dflash_finish` extension of `pc_seq` did not happen when T2 ended with a tool call (see the
  bookkeeping item below). No resume past the stored boundary.
- **Separate bookkeeping defect: some tool-call finishes skip the `pc_seq` extension.** On the
  runs whose T2 ended with a tool call (runs 1–2), the next request's log shows the slot "kept
  <prompt only>" with `pc_live` false — the decode finished (the rows and tokens exist) but the
  live boundary was never extended past the prompt end (the extension is
  qwen35_spec.cpp:921-923, gated on `pc_seq.size() == P && gen.pos - P <= gen.out.size()`), so
  the next turn would resume at a prompt boundary, not the live end. Runs 3–5 (stop-finished)
  extended normally. Note the T1s *were* extended (the park held the 5961-token live end, so the
  side-request swap took the `park_live` path), which makes the skip condition-specific rather
  than "every tool-call finish". Chase after the main bug; it explains the +56 telemetry but
  does not by itself corrupt anything (the rows are all present).
- Do the park arm and the control agree on `tf_dump` at the first position after the resume?
- Is the repeat bug (`bug-hunt-repeat-output.md`) the same defect at another severity?
- Does the production park ever hit the 16 GiB budget (monitor `refused` / `no_room`)?

## Progress log

- **2026-11-30 — hunt scripts delivered.** `tools/launch/hunt-serve.sh` (per-arm server start,
  production geometry, container `tqllm-hunt`, port 8080) and `tools/launch/hunt_test.py`
  (two-turn canary test, `--selftest`, exit code = verdict). Pre-checked without a GPU:
  `bash -n`, `py_compile`, `--selftest`, and a full end-to-end pass against a mock server with
  the real response shape (usage/timings top-level, `arguments` a JSON string) — clean run
  exits 0, a `cam`→`359` + dropped-quote corruption (the production signature) exits 1 with
  positioned snippets.
- **2026-11-30 — accept path and prefill head handoff ruled out.** `accept` is strict in both
  branches (greedy: `draft[j] == res[j]` only; sampling: position-keyed exact draws); the
  resumed-prefill head placement is shape-aware (`verify_async`, `final_top16`). A garbled
  token requires the target's state or the `res` source to be wrong. The fork
  `detach_shared` path is dead at NP=1 (guarded by `shared_upto() > 0`) and bumps `kv_gen`
  through `fill_kv_pages` where it does run; `swap_seq` keeps the generation and the page
  table swapped together, so no stale-graph path shows in the code. Leads 1 (restored-state
  fidelity) and 2 (graph staleness) remain the suspects the arms will separate.
- **2026-11-30 — first host run (base arm): the park arm was invalid; test client fixed.**
  Host result: `--side 0` clean with `t2_reused ≈ pt1` (≈3175 of ≈3180 — a resume at the end
  of the turn-1 *prompt*, the assistant's ~2.8K-token turn itself not in the matched prefix);
  `--side 1` clean but with `t2_reused = 0` — the park arm never resumed, so it passed
  trivially and says nothing about the park round trip. Root cause was the test client, not
  the server: it echoed only `{"role":"assistant","content":"saved"}`, so the turn-2 prompt
  diverged from the stored conversation right after the first user message (shared prefix
  ≈ pt1). The only boundary at or below that depth that a park holds is gone after the
  round trip (the park carries the live end, ≈ pt1 + ct1, which the diverged prefix can never
  reach), hence `t2_reused = 0`. Note the live arm's ≈3175 boundary exists only in the live
  slot — the side request overwrote it, which is consistent with the observation.
  Fix, in `hunt_test.py`: the assistant's turn-1 reply is now echoed back in full (content +
  `reasoning_content` + tool calls verbatim + a tool result per call, the real-client shape),
  each run self-checks its resume depth from the telemetry and prints a verdict, and the exit
  code is 2 when everything matched but nothing resumed. Re-checked without a GPU:
  `--selftest`, plus mock-server runs for clean (exit 0), corrupted (exit 1, positioned
  snippets) and no-resume (exit 2). **Next: re-run the `base` arm — both shapes should now
  show `t2_reused ≈ pt1 + ct1`; anything else is flagged by the client itself.**
- **2026-11-30 — reproduced: the bug is the park round trip.** Host re-run of the `base` arm
  (3090, cc 8.6, defer off) with the full-echo client. `--side 0`: 5/5 clean, every run
  resuming exactly at the stored live end (`t2_reused` == `pt1 + ct1`, e.g. 5961/5961).
  `--side 1`: **5/5 wrong** — two runs garbled the canary inside the tool arguments with the
  exact production signature (`batcher`→`camera`, `0016`→`0026`, `quorum19`→`camber39`,
  `# 0x359`→`# 0伴`), three runs dropped the tool call entirely (plain `saved` / empty reply,
  one runaway to 12.8K tokens). The production symptom is now reproducible on demand, and the
  live-end resume is exonerated at the same resume depth: the damage happens in the park
  save/restore.
  **The +56 anomaly.** On the two garbled runs `t2_reused` was stored + 56 (6017 against a
  stored 5961; 5952 against 5896) — a resume boundary *beyond* the stored conversation, ~5
  tokens short of the entire turn-2 prompt. `pc_best` only returns positions within the slot's
  `pc_seq` (engine.hpp: `n <= seq.size()`), and `last_reused = P0` is written once, before the
  prefill (qwen35_spec.cpp:433) — so at the turn-2 match the slot must have held a 6017-token
  live conversation (the turn-2 prompt minus a 5-token tail), which no static read of
  park_swap / park_live / pc_match produces: for run 1 the park held exactly one 5961-token
  blob and the slot's own state was that blob restored. The next run captures the server log
  (`TQLLM_DEBUG=pcimg`, now passed through by `hunt-serve.sh`; `TQLLM_KV_DUMP` is passed
  through too) to see what the slot actually held, and can byte-diff the restored rows against
  a live run's rows if the log does not settle it.
- **2026-11-30 — pcimg log analyzed; next round armed (TQLLM_KV_HASH).** The log from the
  park-arm run overturns the "+56 anomaly": all five T2s resumed exactly at the parked live end
  ("resume at N (last message)" at 5961/5896/5919/5959/5850, "N of M prompt tokens reused").
  The 6017/5952 the client saw in runs 1–2 are those runs' own T2 `pc_snap` values, reported in
  place of P0 because the `pc_seq` extension was skipped when T2 ended with a tool call (the
  bookkeeping item above) — a telemetry artifact, no resume past the stored boundary. Side
  request facts: 73-token prompt, 192-token conversation (the model reasoned ~119 tokens before
  "ok" — `max_tokens=8` caps content only), last-message boundary 68.
  Static elimination, this round: `kv_table_h` staleness (the single-slot scenario never
  remaps the slot's pages; `fill_kv_pages` re-runs on every re-reserve/detach), conv/rec parity
  (`cur` flips on every conv_step / conv_multi / commit / flush_pending, so "live conv is in
  `conv_slot(l, cur)`" holds at every capture and restore point; `pc_copy_dir` targets
  `conv_slot(l, cur)` symmetrically), and the `kv_kept_rows` branch choice (in the paged store
  `kv_seq->base()` is null, so the flat contiguous-copy branch never fires). What remains
  unprovable statically: byte fidelity of the park round trip itself (rows / conv / rec /
  drafter ring).
  New hook: `TQLLM_KV_HASH=PATH[:ROWS]` (default 8192), called after every prefill next to
  `TQLLM_KV_DUMP` — one FNV-1a line per KV row of [0, rows) across all own attention layers
  (K then V), one line per recurrent layer (the state the prefill left in `conv_slot(l, cur)`
  + `rec_buf(l)`), plus a `# prompt=… reused=…` trailer. The full-store `kv_dump` is ~25 GB at
  production context; this is a few hundred KB. `hunt-serve.sh` passes the variable through.
  Next host run (two arms, same run numbers, greedy sampling makes T1 token-identical across
  arms, so the comparison is valid): live arm `--side 0` then park arm `--side 1`, each with
  `TQLLM_KV_HASH=/tmp/kvh.txt:6100` and `--runs 2`, copying the dump out between arms
  (`podman cp tqllm-hunt:/tmp/kvh.txt /tmp/kvh-<arm>.txt`). The file holds the last prefill's
  state (each run's T2). Diffing the two: rows [0, P0) differing → row round-trip defect,
  first differing row localizes it; rows equal and rec lines differ → conv/rec restore defect;
  everything equal → the resume state is identical and the defect is in the T2 decode (next
  step then: the `nodraft` arm, zero new code).
- **2026-11-30 — first hash round: the defect is in the KV rows, not the recurrent state.**
  Both dump files are the run-2 T2 prefill (trailers: prompt=5957 reused=5896, 6100 rows each;
  the per-prefill `kv_hash` lines in the server logs confirm the prefill sequence: the park arm
  has the two extra side-request prefills). The park arm garbled again (run 1 T2 ran away to
  16384 tokens, run 2 dropped the tool call), the live arm is clean 2/2. All 6100 row hashes
  differ between the arms — but the rec lines do not: layers 00–02 are bit-identical, the first
  difference is layer 03. The first three linear-attention layers never touch the KV rows (their
  conv/rec state is a pure function of the token stream), so three agreeing layers mean the token
  stream and the trunk through them agreed, and the divergence enters exactly at the first
  full-attention layer: **the corrupted component is the KV rows; the conv/rec state at the
  resume is fine.** All-rows-differ at this stage is expected to be accumulated damage (the
  park arm's R1 T2 ran away, so everything after it diverges), not the first round trip's own
  footprint. One loose end the next round must settle: with R2 T1 a cold start in both arms
  (reused=0, and `reset_state()` at pos 0 re-zeroes the recurrent state), rows [0,5896) should
  be byte-identical across arms, so if they still differ the suspect is the restore *or* the
  dump's row addressing itself. The hook now appends one block per prefill (header
  `== prefill prompt=… reused=…`, rows capped at the prompt length, then the rec lines): the
  R1 T1 block is a cold prefill in both arms with no park involvement, so it must agree — it is
  the dump's own control — and the R1 T2 block is the first round trip (park: rows through
  save+restore; live: in place), which localizes the damage on the rows vs. confirms them.
- **2026-11-30 — round 2 of the hashes: the blob's KV bytes are wrong between save and restore.**
  Per-prefill blocks landed. Control (R1 T1, a cold prefill in both arms, no park involved) is
  **bit-identical** — the dump itself is sound. The first round trip (R1 T2): every restored row
  differs from the original, from row 0 on; the offset probe (the hashes of restored rows 100 / 3000
  / 5900) finds them **nowhere** in the original block — not a shifted copy; and the first 73
  restored rows are not the side conversation's rows either (its own block P.2), so the restore did
  not simply skip page 0. The rec lines of the same block match across arms again (layers 00-02
  identical): the conv/rec state restore is correct. The defect is in the parked blob's KV bytes
  alone — either the save captured garbage, or the buffer was clobbered while parked.
- **2026-11-30 — round 3: hash the blob itself at save / take / restore (`TQLLM_PARK_HASH=PATH`).**
  The static review closed the store and the pool: the local store moves blobs by `unique_ptr`
  (contents are never touched); a buffer returns to `park_pool_` only when the blob's last
  `shared_ptr` dies (`ParkOwn`); `park_swap` protects the incoming conversation before parking the
  outgoing one, so even a single-space store cannot evict the blob it is about to take; `HostBuf`
  is a per-instance `cudaHostAlloc` (no aliasing); the page table is built once at load (`reserve`
  maps every page of the context; the slot is neither evicted nor forked in the single-slot
  scenario), so save and restore address the same physical pages; `sync_ck` drains the stream
  around every copy. What static review cannot prove is *which* of the remaining steps loses the
  bytes, so the hook now logs, per park event: the FNV of the blob's KV part (at save and at take)
  and a fresh read of the device rows at save and immediately after the restore (FNV of the whole
  row region, plus per-row hashes in the kv_hash dump's format so they diff directly against the
  dump blocks). The decision tree: `save rows == save dev` → the capture is faithful, else the D2H
  fill itself is wrong; `save part == take part` → the buffer survived the store, else something
  wrote into the pinned buffer while parked; `restored prow == save prow` → the restore landed
  where the save read, else the host table and the device table the kernels read diverged (the
  `tbl=` flag cross-checks the two tables directly). If all three hold and the post-prefill dump is
  still garbage, the T2 prefill itself overwrote rows [0, P0) — the write path, not the park.
  Run: park arm only (the live arm never parks) with `TQLLM_KV_HASH=/tmp/kvh.txt:8192
  TQLLM_PARK_HASH=/tmp/ph.txt`; send the small `ph` file, the `kvh` file is the ground truth for
  the prow comparison.
- **2026-11-30 — root cause found: the drafter's ring overwrote the KV rows in the parked blob.**
  The round-3 hashes decided it in one line: at save, the blob's row bytes (`rows=b6b494be…`)
  already disagreed with a fresh device read of the same rows at the same instant
  (`dev_rows=d7b39855…`), while `save part == take part` (the buffer survived the store intact),
  `restored rows == save rows` (the restore faithfully round-trips what was saved), and `tbl=1`
  (host and device page tables agree). The store, the pool, the table and the restore were
  innocent from the start — the save itself captured wrong bytes. The defect: `kv_kept_rows`
  takes `h` by value and returns the position past the rows, but `kept_blob_at` (and
  symmetrically `restore_kept`) discarded the return value, so the drafter's K/V ring copies
  started at the buffer beginning and clobbered the first `2*db*L` bytes of the just-written
  KV row region. The saved blob therefore held the ring bytes at the front and the row bytes
  shifted out of alignment behind them; the restore wrote that scrambled layout back into the
  pages as rows. The drafter's ring round-tripped correctly (both sides read it from the same
  wrong place), which is why the drafter kept accepting (draft=19632/14225) while the
  generation was garbled. Every symptom falls out of this: all rows' hashes differ (each row's
  hash spans all layers, the early layers' K bytes are inside the clobbered prefix), the first
  divergent rec line is layer 03 (the first full-attention layer — layers 0-2 are linear and
  KV-free), the restored rows match nothing (ring bytes + shifted rows), and the conv/rec
  state (a separate part) survives. The bug only fires when a drafter is loaded (`db > 0`);
  no-drafter runs park cleanly, which is why it stayed hidden. The production configuration
  always runs the DFlash drafter, so every park round trip scrambled the first
  full-attention layers' rows — the tool-call argument corruption. Fix: use the returned
  pointer in both `kept_blob_at` and `restore_kept` (two lines). Verify with the same
  park-arm run: both T2s must pass, and the save line must show `rows == dev_rows`.
- **2026-11-30 — fix verified, hunt closed (main defect).**
  The park arm's `--side 1 --runs 5` — the original 5/5-failing repro — now passes
  5/5 (every T2 re-emits the 4 KiB canary byte-for-byte). Every round trip in the
  `TQLLM_PARK_HASH` log shows the fixed signature: at save `rows == dev_rows` (the
  capture is faithful — before the fix, run 1's blob hashed `b6b494be…` against the
  device's `d7b39855…`; after the fix the blob's rows hash *is* `d7b39855c1f91dbe`,
  the device's true content, on the same deterministic workload), `save part ==
  take part`, `restored rows == save rows`, `tbl=1`. The side conversation's rows
  hash is identical across all runs (`cd66a846457e7708`, the deterministic
  "say ok"), as expected. Remaining open item: the `pc_seq` extension skip at
  tool-call finishes (the "+56" telemetry artifact, answered above) — a separate
  bookkeeping defect, to chase when this is released.
- **2026-11-30 — the `pc_seq` extension skip: root cause and fix (bookkeeping defect).**
  The extension at finish (`dflash_finish`) runs only while
  `pc_seq.size() == P && gen.pos >= P && gen.pos - P <= gen.out.size()`, and it
  is what makes the reply's end a resumable point: it appends
  `out[0, pos - P)` to `pc_seq` and sets `pc_live`, so the next turn's prefill
  resumes at the live end instead of the last prefill boundary (the prompt
  end). The invariant it relies on is `out.size() == pos - P + 1` with
  `out.back()` the pending token at `pos` (not committed, no cached row of its
  own): then `pos - P <= out.size()` always holds and the extension appends
  everything but the trailing pending token. The invariant breaks exactly when
  the turn's final verify step accepts an EOS *before the end of the accepted
  path* (overshoot): `out` stops at the EOS, but the old code committed the
  whole path (`commit(j + 1)`, `pos += j + 1`), so `pos - P` outgrew
  `out.size()` by the number of tokens accepted past the EOS, the gate failed,
  `pc_live` stayed false, and the next turn resumed at the prompt boundary —
  re-prefilling the whole assistant reply. Tool-call turns always end with an
  EOS and the DFlash tree routinely accepts drafts past it, so the extension
  was skipped on most finishes; the "+56" client value (6017 vs the true 5961
  live end) is the telemetry fingerprint of the skipped extension (the client
  then sees T2's own prefill instead of the resumed live end).
  Fix: when the EOS is accepted before the path's end, stop the state *before*
  the EOS — commit only the prefix, so the live end is the reply's end and the
  finish-time extension runs unchanged. In every decode path the accepted
  count becomes `a = eos_at + 1` on chain paths (the pending token sits at
  `pos`, `draft[eos_at]` the EOS at `pos + 1 + eos_at`) and `a = eos_at` on
  tree paths (the root sits at `pos`, so `path[eos_at]` *is* the EOS at
  `pos + eos_at`); `commit(a)` / `set_pending(a)`, the drafter-ring inject
  takes the first `a` rows, `pending` becomes the EOS token, `pos += a`.
  Sites: `dflash_advance` linear and tree (defer / fused-graph / plain
  sub-branches — the graph key picks up `a`, so each count gets its own
  capture), the batched path in `dflash_step`, `mtp_advance` (not active in
  the hunt config, fixed for completeness), and `tree_step_batch` in the
  engine header. The overshoot rows past the live end (KV rows, drafter ring,
  stash columns) are harmless: nothing reads them before the next request's
  prefill overwrites every position from the live end on (the next prompt is
  strictly longer: reply + EOS + new content), and the park blob stores rows
  `[0, pos)` only. Expected telemetry after the fix: every T2 resumes at the
  live end (client verdict `live-end`, `t2_reused ≈ pt1 + ct1`, where the
  live arm previously showed `prompt-end` ≈ the prompt boundary) and the
  +56-style values are gone; the park-arm run stays 5/5 clean.

- **2026-11-30 — pc extension fix verified; both defects closed.**
  Both arms, 5 runs each (tags `base-pcfix` / `base-pcfix-live`, 3090 host,
  cc 8.6, defer off): 5/5 pass on the park arm (every T2 re-emits the 4 KiB
  canary byte-for-byte — no regression on the main defect) and every run's
  verdict flipped to `live-end`, `t2_reused` within the 4-token slack of
  pt1 + ct1 (run 1 on both arms: pt=3180 ct=2781 reused=5960, stored
  conversation 5961), where before the fix the live arm resumed at
  `prompt-end` ≈ 3175 with the +56-style values. No +56 remains in either
  arm. The deferred-commit branch (cc >= 10, the production GB10) is the
  same change and gets its check on the next production rebuild. The fork
  (zxbc/tqllm-kvunified) stays separate from upstream (now 1.9.0) until the
  user's own testing of the build is done; porting the fix set (park fix
  d9e7820 + this 0d83982 + this doc) to upstream is the standing open item.
