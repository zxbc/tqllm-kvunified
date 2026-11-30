# Bug hunt: tool-call arguments corrupted after a prefix-cache resume

Status: in progress (as of `750cba4`). The prefix-cache machinery was traced end to end and most of
it verified internally consistent (see "Ruled out"). What remains are narrow leads that need
host-side experiments; the A/B plan is at the end. Treat this hunt as the same family as
`docs/dev/bug-hunt-repeat-output.md` (repeat/stop after a park restore) until proven otherwise:
both are fluent-wrong output that only appears once a conversation has been resumed.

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

## What remains, ranked

1. **Restored-state numerical fidelity (the prime suspect, shared with the repeat bug).** The
   park copy is byte-exact for KV rows, but the recurrent state at the boundary is only as good
   as its capture plus the in-place update paths (`gdn_whole` vs stash-replay, deferred replay).
   `bug-hunt-repeat-output.md` already established that the *target* must predict the wrong
   continuation after a park restore — a state defect, not a draft defect. Garbled tool
   arguments are the same defect at a different severity (the repeat bug saw the old refusal in
   the same loop). First experiment: prove or kill this.
2. **Graph-replay staleness on the decode verify.** Decode runs on captured graphs keyed by
   `(n, cur, sp, bucket, kv_gen, active, tree_step, ...)` (`qwen35_engine.hpp:1110-1114`);
   `kv_gen` was the P1 fix (`9fe88d8`). Every *content* the graph reads — stash buffers,
   pending path, state buffers — is addressed by keyed identity, which holds today, but this is
   the one class of bug a code read cannot close. The `--graph-cache 0` arm tests it directly.
3. **The accept/first-token handoff under a resume.** A resume changes the first verify's shape
   (P0 > 0; the prefill's final-chunk `final_top16` logic, `qwen35_spec.cpp:323-326`). Lower
   confidence: the target must agree with every accepted token, so the state must also be wrong.
4. **Chunk-grid drift as an amplifier, not a cause.** A resume at a live end (off the cold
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

## A/B plan (host-side; note the host — 3090 cc 8.6 defer off vs GB10 cc >= 10 defer on)

Base: the jellyfish-style tool-call conversation, or a synthetic two-turn tool-call prompt that
reproduces the garbling (turn 1 establishes a file/JSON context, turn 2 edits it). Change one
thing at a time from the production config:

1. `--prompt-cache off` — control; the garbling must vanish.
2. No side request between turns (the control arm of `repro6.py`) — does the garbling appear
   with a pure live-end resume, or only with the park round trip?
3. A side request between turns (`repro5.py` style) — does the garbling track the park?
4. `--exact on` — boundary-only resumes, no live end; isolates the live-end save/restore.
5. No drafter (drop `DRAFT_MODEL_FILE`) or `--draft-max 1` — separates target state from the
   draft/verify path.
6. `--graph-cache 0` — eager only; tests the graph-replay-staleness lead.
7. `TQLLM_DEBUG=pcimg,steps,draft` on every arm: logs each request's resume boundary and the
   accept decisions.
8. `TQLLM_KV_DUMP=FILE` (after every prefill, `qwen35_spec.cpp:393`): byte-diff the prefix
   pages [0, P0) between park arm and control. Identical bytes exonerate the rows and point at
   the recurrent state.
9. `TQLLM_DEBUG=tf_dump:FILE`: teacher-forced argmax per prompt position in both arms; the
   first divergence localizes the damage (prefix, first positions after P0, or later).

Correlate every garbled run with: the resume boundary (`pcimg`), whether a park put happened
(monitor stats), the host's cc (`defer`), and the arm.

## Open questions

- Does the garbling need the park round trip, or does it hit the pure live-end resume too?
- Do the park arm and the control agree on `tf_dump` at the first position after the resume?
- Is the repeat bug (`bug-hunt-repeat-output.md`) the same defect at another severity?
- Does the production park ever hit the 16 GiB budget (monitor `refused` / `no_room`)?
