# KV-unified port — progress (Phase 0 refcounted pages + `fork_from`; Phase 1 paged KV in the qwen35 attention; Phase 2 engine fork; Phase 3 scheduler fork; Phase 4 flag, validation and sizing)

Work log for the branch-sharing KV cache port: Phase 0 (refcounted pool pages + `fork_from` in
`src/kv`) and Phase 1 (paged KV reads in the qwen35 attention).
Companion to the design doc in `archive/` (do not reference its file name from build/source files;
`test_archive_not_referenced` fails on such references).

Status: 2026-11-28 — **Phases 0-4 COMPLETE, all host-verified** (paged KV for all nine KV
formats; engine `fork_state`; the scheduler fork with the park fallback; the `TQLLM_KV_SHARE`
flag with load-time validation, the `--prompt-park-mb` park byte budget, and the fit pool
headroom line). See the Phase 4 section at the end of this file.

## The 27B decode-path run (done 2026-11-28, host-verified)

Goal: exercise the paged decode path `attn_split_k` on a big model, and measure the paged-vs-flat
decode cost. The 0.8B test model cannot do it: `step()` (qwen35_forward.cpp:46-56) routes weights
other than TQ3_4S / BF16 through `verify(1) + commit(1)` — "the same per-column arithmetic as
verify(n)" — and the comment names TQ4 explicitly as a weight the single-token path cannot read.
The spec path (what serving and `qwen35_paged` use) verifies and never reaches `step()`, so
`attn_split_k` is compile-checked only until this run.

**Model finding (the "27B-TQ on the host" assumption was wrong twice):** the host's production
27B is the local llama.cpp-style UD quant of the fork's weights
(`Qwen3.8-27B-UD-IQ4_XS.gguf`), and the `YTan2000/Qwen3.8-27B-TQ` files are TQ3 / TQ4 — tqLLM-only GGUF types 301 / 300
("TQ3 (3.125 bpw) and TQ4 (4.125)", per the repo README), *not* TQ3_4S (type 46). Neither reaches
`attn_split_k`. The right file is `Qwen3.8-27B-TQ3_4S-v2.gguf` from
`YTan2000/Qwen3.8-27B-TQ3_4S` (14,495,191,008 B, sha256 `52ef4a8b947aeb9b4df1d0478b03999380e963aa1151f4bd079973f2fdb64074`;
v2 = fixed chat template, same weights): TQ3_4S with the "out6k" recipe (output layers + token
embeddings Q6_K — `step()` reads both natively). Architecture: qwen35, 64 layers = 48 Gated
DeltaNet + 16 Gated Attention (gated attention = head_dim 256, the dim the paged kernels have
branches for), trained MTP heads (inert without `--mtp`). The TQ repo's `Qwen3.8-27B-TQ_L.gguf`
(14,721,469,184 B, sha256 `0ab0f05816b595e34bcafd25bbbe0c3d247cab056a7aab99ccab7e5454e6e4b2`) is
already on the host and is used for the rest of the run (below).

**The test: `tests/qwen35_paged_decode.cpp`** (ctest `qwen35_paged_decode`, registered beside
`qwen35_paged`, `SKIP_RETURN_CODE 77`). Drives the public `Model::forward` single-token API (the
same path `tqbench` uses), flat then paged engine, sequentially in one process (each engine is
destroyed before the next loads, so the 14.5 GB model fits the 24 GB card):

- probe guard first: opens the GGUF (`gguf_open`, header only) and checks layer 0's FFN probe the
  way `step()` does — `w_gu` (gate + up) if both parts exist and agree, else `w_down` — and
  refuses to run unless it is TQ3_4S / BF16. Without the guard, a wrong model would pass
  trivially on the verify path (tokens still agree there) and the test would have measured
  nothing.
- prompt: the 60-note pattern of `qwen35_paged` (`TQLLM_PAGED_NOTES`, default 60 → ~900 tokens,
  spanning pages); context grows to the next power of two above prompt + count.
- prefill is the single-token loop itself (no prefill GEMM, so **no wedge**: no
  `calibrate_prefill`, no ubatch — both runs take identical arithmetic and must be
  bit-identical without the pins `qwen35_paged` needs).
- `TQLLM_PAGED_TOKENS` decode tokens (default 48; the host run uses 384); reports prefill and
  decode tok/s per engine and the paged/flat ratio, and asserts token identity.

**The host script: `kv-unified-27b-decode.sh`** (staged beside the build-test script, same
conventions: incremental build in `~/kvunify/build`, the CUDA devel image, `:z` SELinux mounts).
Refuses to run on an occupied GPU (> 2 GB in use — stop the production server on :8086 first).
Order: no-model ctest set (incl. `kv_store_share`, `layering`) → `qwen35_paged` with **TQ_L**
(spec-path paged-vs-flat identity at 27B scale, bf16 KV) → `qwen35_paged_decode` with
**TQ3_4S-v2** (the direct decode path; `DECODE_TOK` default 384) → `tqserve --kv-store paged`
with TQ_L at `--context 32768` (fit line, port readiness, one completion through the serve path;
the image has no curl, so the request goes over bash `/dev/tcp`). Knobs: `TQ_FILE`,
`TQ34S_FILE` (both in one directory — one mount; TQ3_4S-v2 downloads from HF if absent,
sha256-checked), `DECODE_TOK`, `TARBALL`.

Read the numbers with two caveats: the in-test decode tok/s is the `attn_split_k` path
(`Model::forward`, as `tqbench` measures), while tqserve serves through the verify path
(`attn_mq_k` et al.) — the serve-smoke completion carries the serve-path number; and the
production box runs the UD-IQ4_XS file on the local fork, a third weight set (its tok/s,
user-reported, is the third reference point).

**Results (closeout run 2026-11-28, `kv-unified-27b-closeout.sh`):**

- no-model ctest 12/12 (regression after the state-path change).
- Direct decode path (TQ3_4S-v2, `attn_split_k`, 904-token prompt): prefill 51.8 (flat) /
  52.8 (paged) tok/s; decode 128 tokens: **47.5843 flat / 47.606 paged tok/s — paged
  1.00046x flat**, tokens identical. The paged decode overhead on the direct path is zero.
- Serve A/B, the production pairing (TQ_L + DFlash2 drafter + draft vocab, 32k context,
  29-token prompt, 207 output, 134/511 draft accepted in both arms): **paged 120.06, flat
  125.05 tok/s** (paged 96.0% of flat). Both arms sit at the top of the user's production
  reference (120+ short context). The paged arm is the one that IMA'ed in the tree commit
  before the `gather_path` fix — it now serves clean.

## Tree verify on paged (boundary resolved 2026-11-28, host-verified)

The serve A/B with the production pairing (DFlash2 drafter, tree verify) hit the Phase-1
flat-only guard (`qwen35_load.cpp`: `tree verify (drafter trees) is flat-only so far`). The
guard was a conservative boundary, not a kernel gap: the whole tree-verify chain is already
paged-ready —

- the two-part verify attention: `attn_mq_k`'s cache part (per-position page addressing, the
  tree `blk` limit included) and `attn_blk_k`'s ancestor part (per-slot page base), both with
  paged branches since increment B; `mq_launch` passes the page tables down the `par` (tree /
  chain) path;
- the writers: `cache_write_multi` with the page table;
- the commit: `commit_body` replays the accepted tokens into the per-slot GDN conv / recurrent
  buffers only — it never touches the pool;
- the drafter reads its own ring caches, never the pool.

The paged branch had simply never been *run* in tree mode: the Phase-1 test model has no
drafter, and the guard kept any drafter off the paged store. Resolution: the guard is removed
(the KV-row-multiple-of-16 check stays); `tests/qwen35_paged.cpp` takes an optional drafter
(`TQLLM_TEST_DRAFTER` + `TQLLM_TEST_DRAFT_VOCAB`, the `copy_first` convention) so the host run
verifies paged tree verify against flat at 27B with the real DFlash2 drafter before the serve
A/B (both stores, tree mode) runs. Outstanding after the host run: the GB10 deferred-commit
path (`defer`, cc >= 10) with paged tree verify stays unverified (the host is a 3090,
`defer` = false), and QSA stays flat-only.

### The paged tree-commit IMA (found 2026-11-28, fixed in `gather_path`)

The paged serve arm (TQ_L + DFlash2, 32k context, draft block 7) died with an illegal memory
access while the flat arm ran at 115.5 tok/s. The `qwen35_paged` test at 1024 context / draft 3
passed, but 32768 / draft 7 reproduced the crash in the test harness too. compute-sanitizer
memcheck located it:

```
Invalid __global__ read of size 16 bytes
    at tqllm_cuda::<unnamed>::gather_path_k(const PathGather *, const int *, int, int)+0x370
    Access to 0x14200 is out of bounds
    Host Frame: tqllm::qwen35_detail::Qwen35Engine::dflash_advance() in tqserve
```

Root cause: when the accepted tree path is **non-contiguous** (a verify column skipped over),
the commit gathers the accepted rows of every KV buffer with `gather_path`, whose descriptors
were built from the *flat* per-layer bases (`KvRef.p` in `tree_step_batch`, and the
single-slot path in `qwen35_spec.cpp`). In a paged store `KvRef.p` is **null** (the rows live
in the pool pages, `KvRef.pages` holds the per-logical-page pointer table), so the kernel
computed `0 + (pos + c) * row_bytes` — a ~80 KB address at position 80 — and faulted. The
gather only runs for non-contiguous accepts, which is why 1024 / draft 3 (a 48-token run with
contiguous accepts) passed while 32768 / draft 7 and the serve run hit it.

Fix: `PathGather` gains `pages` (the same per-logical-page device pointer table the paged
attention branches already use) + `page_rows` (the pool page size,
`kv_pool->geometry().page`); `gather_path_k` resolves row `pos + c(d)` through logical page
`(pos + c) / page_rows` when `pages != null`, and both call sites fill the paged descriptors
from `KvRef.pages`. Flat descriptors are byte-for-byte the old behaviour.

Host-verified (2026-11-28, run after the fix): canary 1024 / 7 and the full matrix
(2048 / 7, 4096 / 7, 8192 / 7, 32768 / 3, 32768 / 7) all PASS — paged == flat tokens,
KV dumps 0 bytes differ — and 32768 / 7, the cell that reproduced the crash, is green.
The serve arm (TQ_L + DFlash2, paged, 32k) answers the request under compute-sanitizer
memcheck with no fault line in the report. The paged tree-verify path is done; the only
unverified tree-verify corner left is GB10 deferred-commit (`defer`, cc >= 10).

## State export/import on the paged store (fixed 2026-11-28, host-verified)

The conversation-state path (`Engine::export_state` / `import_state`, the prompt-cache park,
`share_kept`) was silently broken on the paged store: `kept_blob` / `restore_kept` copied the
kept KV rows only from the flat per-layer bases (`KvRef.p`), null in a paged store — every
export carried **zero** KV rows and every import restored none — and `kept_kv_bytes` /
`state_layout` counted own layers by `k.p`, so the blob sized to drafter-only bytes and the
import's size checks would have refused any valid blob.

Fix (`c0adb02`): the page table's host copy is kept per slot (`kv_table_h`, swapped with the
slot in `swap_seq`, filled by the same loop that fills the device table in
`alloc_seq_state`); a new `kv_kept_rows` copies rows `0 .. snap-1` of every own
(layer, K / V) — all K pages then all V pages, the blob's exact layout — through the page
table, in both directions; `kept_kv_bytes` / `state_layout` count a layer when `k.p ||
k.pages` (a paged export now imports on a flat store of the same model and vice versa).
Flat copies are byte-for-byte the old ones. Helper verified in the sandbox against a fake
paged pool (byte-exact export/restore across page boundaries, non-own layers skipped);
`state_roundtrip` takes `TQLLM_TEST_KV_STORE` so the host can run it on the paged store.

Host-verified (closeout run): `state_roundtrip` on TQ_L 27B, flat and paged — both: kept
state 906 positions / 203.438 MB (identical blob size across stores: the layout is
store-agnostic), slot 1 reused 906 of 979 prompt tokens, turn 2 **identical** to slot 0's.
Paged conversation state now round-trips end to end.

## Phase 2 — fork at the kept-turn boundary (complete 2026-11-28, host-verified)

`Engine::fork_state(parent_slot, branch_slot, pos)` — fork a conversation from the parent slot into an
idle branch slot at a kept-turn boundary: the branch shares the parent's KV pages (Phase 0 `fork_from`)
and takes the parent's recurrent state at the kept position, so the branch's request resumes there and
prefills only its own suffix. New virtual on the engine interface with a default "not supported" throw
(`engine.hpp`), forwarded by the public `Model::fork_state` (`model.hpp` / `model.cpp`), implemented in
qwen35 on top of the existing prompt-cache park machinery (`pc_copy` / the `pc_*` kept states).

### The fork procedure (`qwen35_forward.cpp`)

All checks that can fail run before anything is mutated; a failed fork unprotects the parent and leaves
both slots as found (the branch's fresh store is the one thing replaced either way, it was idle):

1. Slot ranges, parent != branch, `pos > 0` — with `pc_snap == 0` the `pc_host` buffer is stale, so the
   kept-position check must not read it; a zero fork is refused outright.
2. Parent: paged store (`kv_seq->page() >= context_` throws), and `pos` must be exactly one of the
   parent's kept positions (`pc_snap` / `pc_sys` / `pc_anchor`) — the only positions whose recurrent
   state has a host copy. The throw names the kept positions.
3. Branch: `gen.done` (no running request).
4. `kv_seq.reset()` on the branch — its fresh store's pages go back to the pool. The pool is sized
   exactly `nslots x npl` pages, all taken at load, so the fork must reuse the idle slot's pages;
   without this a fork could never allocate.
5. `parent.protect(true)` (Phase 0: shared pages are eviction-/offload-immune), then `fork_from` +
   `reserve` on a new store of the same pool; each failure: `protect(false)` + throw.
6. `kv_seq = std::move(forked)`, then `fill_kv_pages()` (the page-table fill extracted from
   `alloc_seq_state` — single source of truth, called at load and after the fork) so the kernels read
   the branch's pages through its own table (aliased ids, not the parent's layout).
7. `pc_copy_dir(*src, false)` — `pc_copy` refactored into a direction-generic layer loop plus a thin
   `pc_copy`; this call takes the parent's recurrent host buffer (conv/SSM state at `pos`) H2D into the
   branch slot's buffers.
8. Branch bookkeeping: `pc_live = false`, exactly one of `pc_snap` / `pc_sys` / `pc_anchor` set to `pos`
   (whichever buffer held it), `pc_seq = seq` (the parent's sequence, captured before the slot swap —
   the `KvStore &` parent reference survives it: `select_slot` swaps the unique_ptr, the object lives on
   in the park), and `pc_conv = ++conv_clock` — **not 0**: `kept_blob` (the park path) returns nullptr
   without a non-zero conv id, so a forked branch with `pc_conv == 0` could never park its state.
   Finally `pc_copy(true, which)` gives the branch its own host copy of the recurrent state.

The parent is untouched: its pages only gain a refcount (a ref > 1 page is immutable — the branch's
prefill writes start at `pos`, on the branch's private partial page and beyond), its recurrent buffers
are read (H2D), and its `pc_*` is unchanged.

### The test: `tests/qwen35_fork.cpp` (ctest `qwen35_fork`)

Registered beside `qwen35_paged` (`SKIP_RETURN_CODE 77`, no model = skip). 3 slots, context 2048,
bf16 KV, paged store, `ubatch = 384` (pins the prefill chunk: `NPF = max(NVER, ubatch)`),
`TQLLM_DEBUG=prefill_path:old` (the standing free-memory-wedge pin), `fit_min_ctx = ctx` (the
default 4096 makes the slot fitter shrink 3 × 2048 slots to one: `by_ctx = ctx * np / 4096`),
40-note prompt (~600 tokens, `TQLLM_FORK_NOTES`), `snap = (P - 64) / 384 * 384` (mirrors
`kept_state_at`, asserted `snap >= 384` and `P - snap >= 128`).

1. **Parent run 1** (slot 0, prompt A) — no dump: its decode writes `[P, P+count)` *after* its
   prefill, so a dump during this prefill would catch that region unwritten while dumpQ already
   carries a decode there.
2. **Parent rerun** (slot 0, prompt A, the dumpP run): `TQLLM_KV_DUMP=dumpP` set **around this run
   only** — the hook is read on every prefill, so the dump catches the parent's cache with no branch
   activity yet, `[P, P+count)` already holding run 1's decode rows. Its output must equal run 1's
   (parent determinism — the precondition for the dump comparison).
3. Fork refused at a non-kept position (`snap + 7` throws `invalid_argument`, branch untouched).
4. `fork_state(0, 1, snap)`.
5. **Branch run** (slot 1, prompt A): resumes at `snap`, prefills only `[snap, P)`, output must equal
   run 1's (the recurrent state at the fork equals the linear run's state there; the shared KV rows
   read back identical).
6. **Branch run** (slot 1, `A2` = shared prefix through `snap` + a different question): must equal a
   **cold** prefill of `A2` in the untouched slot 2 — the branch is healthy and correct on its own tokens.
7. **Parent run** (slot 0, prompt A, the dumpQ run): resumes at `snap` and rewrites `[snap, P)` with
   the same 384-grid chunks, same tokens, pinned prefill path; `[P, P+count)` still holds the rerun's
   decode, identical to run 1's. `TQLLM_KV_DUMP=dumpQ` set around this run only.
8. **Parent run** (slot 0, prompt A, again): the parent is still healthy.

Asserts: parent runs 1 = 2 = 7 = 8 token-wise; the dumps are **byte-identical** — the direct
corruption check: any branch write into the shared `[0, snap)` pages would show up here. The regions
line up between the two dumps: `[0, snap)` never rewritten (shared, read-only), `[snap, P)` rewritten
identically in runs 2 and 7, `[P, P+count)` the identical greedy decode of the same prompt in both,
`[P+count, ctx)` never written. (A design where both dumps postdate the fork could not detect branch
corruption of `[0, snap)`, since branch and parent rewrite that region identically.)

Host-verified (2026-11-28, `kv-unified-fork.sh`): no-model cset 12/12, `state_roundtrip` flat and
paged (the `pc_copy_dir` regression), `qwen35_paged` bf16, and `test-qwen35-fork` — 606-token
prompt, fork at 384: the branch's continuation of the parent's prompt is identical to the parent's
output, the branch's own tail equals a cold prefill in a fresh slot, a fork at `snap + 7` is refused
("kept: snap 384"), the parent's output is unchanged after the fork and the branch's runs, and the
parent's K/V cache is byte-identical before and after. **Phase 2 complete** — the engine half of
the branch-sharing win is in; the scheduler side (fork instead of copy on admission, Phase 3 of
the design doc) builds on it.

Host-run notes (three test fixes found by the round-trips, all in the test, none in the engine):
the sandbox's `TQLLM_CUDA=OFF` build never compiles `test-qwen35-fork` (it links `CUDA::cudart`),
so the first host build caught two type errors in it (a shadowed loop bound, a `vector + vector`);
the first host run caught the `fit_min_ctx` default (4096) shrinking 3 × 2048 slots to one; and
the dumpP timing (a prefill dump misses the run's own decode of `[P, P+count)` — taken on a
dedicated second parent run instead). The test is now checked in the sandbox with a syntax-only
`g++ -fsyntax-only` pass over the same include set the CUDA build uses (the public headers are
backend-neutral and branch on nothing CUDA); the fit interaction is host-verified only.

## Phase 3 — scheduler fork instead of copy (complete 2026-11-28, host-verified)

Admission stops copying: when the request's natural slot holds an **idle** conversation whose kept position
covers most of the prompt, the request is **forked** into another free slot (Phase 2 `fork_state`) instead of
overwriting the parent's state — the parent's pages stay in the pool, so its next turn resumes without
re-prefilling, and the branch re-prefills only its own suffix. The park/`share_kept` path remains the fallback.

### Admission (tools/serve/scheduler.hpp)

- After the usual best-slot scan (free slots only), a fork fires when **two or more** slots are free, the request
  has no images, and `model_.fork_pos(best, prompt) >= kShareGain` (4096, admission.hpp). The branch is the least
  recently used of the *other* free slots; `best` is reassigned to it and `reused = fork_at`.
- `fork_pos` (qwen35) returns the longest kept position that is a prefix of the prompt, and **0 when the prompt is
  the stored conversation itself** — a prefix of it (a rerun of an earlier prompt) or an extension of it (the next
  turn past the stored reply; `pc_seq` = prompt + response, appended in `dflash_finish`) — which resumes the slot
  in place via the normal `pc_match`; only a prompt that **diverges** from the stored conversation forks. (The
  first draft checked only the extension case, so a same-prompt rerun — prompt a strict prefix of `pc_seq` — forked
  too, spreading one conversation across slots and clobbering a branch during the host run; the check is now
  "matches up to the shorter of the two".) Also 0 while the parent's conversation is running (its pages are still
  written) and for flat stores.
- **Mid-turn deferral**: if a queued request's prompt has an *active* job's prompt as a prefix (a side request for
  the same conversation sent before the reply finished), admission defers it (`wait_until_ = finished_ + 1`) —
  when the turn finishes it resumes in the slot the running one leaves instead of re-prefilling elsewhere.
- Stale-fork guard: `queue_.front()->fork_from = -1` at the start of each admission pass — an OOM-requeued job
  must not carry a fork decision past a re-admission (its parent slot may hold a different conversation by then).
- The fork itself runs in the dispatch loop under `on_engine`: `model_.fork_state(fork_from, s, fork_at)`; on
  failure the job's `fork_from` resets to -1 (the engine left the slot's store healthy) and the prefill runs from
  scratch — with the usual `share_kept`/park fallback still attempted (`share_source` is skipped only when a fork
  was recorded and succeeded).
- `finish_slot` copies the admission value into `job->result.reused` (new `DecodeResult.reused`, session.hpp), so
  clients/tests see the fork or prefix resume.

### Engine (qwen35)

- **`fork_pos(slot, prompt)` / `prefill_reused(slot)` / `evict_slot(slot)`** — new virtuals on `Engine`
  (`engine.hpp`, defaults: 0 / 0 / throw), forwarded by the public `Model` (`model.hpp` / `model.cpp`).
  `prefill_reused` reads a **persistent per-slot `last_reused`** (live member + `SeqState` member + `swap_seq`
  swap): the old `Gen.reused` was wiped by the `gen = Gen{}` reset in `dflash_finish`, before the scheduler could
  read it. `dflash_begin` sets `last_reused = P0`.
- **`evict_slot(s)` / `evict_active_slot()`**: the idle slot's conversation leaves the pool — kept state to the
  park (`park_out`), store reset (pages back to the pool), a **fresh empty store** created, and
  `kv_pages` / `kv_table_h` / `key_cache[].pages` cleared (they point into the freed `kv_pages` buffer). A
  protected store (a fork parent) is never evicted. `dflash_begin` re-takes an evicted slot's pages lazily
  (`pages() == 0` → `reserve(context_)` + `fill_kv_pages`).
- **The detach hook** (`dflash_begin`, before `park_swap`): if the request's write start `write0`
  (= `own`, or 0 when a park restore rewrites from 0) falls below `shared_upto()`, `detach_shared(write0)` makes
  the touched shared pages private **before any write** (below `write0` the pages stay the parent's; the page
  holding `write0` keeps its first rows; above it the pages are fresh). `write0 <= P0` in every pc_match /
  pc_shared case, so the detach never under-covers. The pool is exactly the slots' pages and the fork gave the
  branch none of its own, so a page is always free; if it is not, an idle non-protected slot's conversation is
  evicted to the park (victim loop) and still failing throws the OOM that the existing requeue handles. After a
  successful detach: `fill_kv_pages()` (the pages changed ids) and `protect(false)` once `shared_upto()` reaches 0
  (an in-place-overwritten parent slot is evictable again).

### KV store (src/kv/kv_store.{hpp,cpp})

- **`shared_upto()` / `note_shared(upto)` / `detach_shared(keep)`**: the bound of the positions this store shares
  with fork owners (grows only via `note_shared` on the parent, set once per fork; clamped in `truncate`).
  `detach_shared(keep)` replaces the shared pages at and above `keep / page` with private copies (the page holding
  `keep` keeps its first `keep % page` rows), taking every replacement page **first** so a pool that runs out
  leaves the store exactly as it was.
- **`fork_from` host-page guard** (replaces the Phase 0 host-aliasing contract): a fork whose whole pages include
  a host-tier page is refused (store left empty). Rationale: attention reads device pages and the paged engine's
  pool has **zero** host pages (`KvPool(..., nslots * npl, 0)`; `fill_kv_pages` throws on a non-device page), so a
  host page could never enter a forked store's page table anyway — the guard makes the store's contract match what
  the engine can consume and fails the fork cleanly before `fork_state` mutates anything. The **partial** page
  may still come from host memory (`move_part` / `KvMemory::copy` are direction-agnostic) — the only reachable case
  is a fork point inside the first (oldest, offloaded) page, where no whole page is shared. `tests/kv_store_share`
  `test_fork_host_pages` was rewritten to this contract (the old host-aliasing expectations, plus a latent
  `tier(0)`-on-empty-store crash, are gone); `test_detach` covers the detach matrix (fresh conversation, mid-page
  keep, write above the region, pool-full refusal, two independent branches).

### The test: `tests/serve_kv_share.cpp` (ctest `serve_kv_share`)

Registered beside `qwen35_fork` (CUDA block, `SKIP_RETURN_CODE 77`). 3 slots, context 8192, paged/bf16,
`ubatch = 384`, `kTail 64`, page 256, `fit_min_ctx = ctx`, `TQLLM_DEBUG=prefill_path:old,park` (the pins from
the Phase 1 wedge section). Notes prompts sized so prompt A stays inside the 8192 context with room for the follow-up turn A2 and the
kept positions clear the 4096 fork gain and each other (`TQLLM_SERVE_NOTES=420` → snap_A ≈ 6.1-7.3 k,
`TQLLM_SERVE_NOTES_C=300` → snap_C ≈ 4.6-5.8 k; measured on the host tokenizer, ~15.7 tokens per note line —
the test fails with knob hints if a kept position violates that).

1. **A** (420+ notes, new question) → slot 0, cold (`reused == 0`); **A rerun** → the conversation's own next
   request: `reused == snap_A` (its `pc_match`), and a `TQLLM_KV_DUMP` run captures the parent's cache **before**
   any branch (dumpP); the rerun's text must equal the first run's (parent determinism).
2. **B** (same notes, different question) → admission forks it: the stderr fork line is parsed
   (`slot 1 forks slot 0's conversation at snap_A`), `reused == snap_A`, and `m.prefill_reused(1) == snap_A`
   (the engine's per-slot counter). Zero shared positions re-prefilled.
3. **A again** (dumpQ) → text equals run 1; dumpQ vs dumpP: the first `ceil(snap_A / 256)` pages of each of the
   `2 × attn_layers` blocks are **byte-identical** (any branch write into the shared region shows up here). The
   comparison holds whether the A-reruns landed in place or forked — a forked store's first pages are
   aliased/copied identically and `[snap_A, P)` is rewritten with the same tokens on the same 384-grid.
4. **A2** (A + the reply + a follow-up) → the main chat's next turn: prompt extends the stored conversation, so
   it takes slot 0 in place and `reused >= snap_A` (the shared prefix is re-prefilled nowhere).
5. **C** (distinct records header, new conversation) → an idle slot, cold; then `evict_slot(c_slot)` via
   `sched.on_engine` (the pool-pressure path, kept state to the park).
6. **C2** (C + reply + follow-up) → `reused == snap_C` and exactly **one** slot's `prefill_reused` becomes
   `snap_C` — the resume came from the park (tier 2), not the pool.

Status: CPU cset green in the sandbox (the sandbox never compiles the CUDA targets — `scheduler.hpp`, the qwen35
engine and `test-serve-kv-share` compile only in the host build; the test is syntax-checked against the same
include set the CUDA build uses). Host runs of `kv-unified-serve-share.sh` (the Phase 2 script plus
`serve_admission` in the no-model cset, `test-qwen35-fork` as regression, and `test-serve-kv-share` run directly):
run 1 (notes 600/400) failed only because 600 notes tokenize to 9455 tokens > the 8192 context — the knobs are
now 420/300, which fit with room for the follow-up turn. Run 2 (420/300) proved the whole fork path on the GPU:
the no-model set, `state_roundtrip` (flat+paged), `qwen35_paged`, `test-qwen35-fork`, and the C → evict → park →
C2 resume all passed, and B forked into slot 1 at exactly A's kept position (zero re-prefilled shared
positions). It surfaced one engine bug (the `fork_pos` rerun-fork above, fixed) and two test-harness bugs
(fixed): the dumpP run captured stderr into `errA` but the summary check read `errB`, and the summary read
wrapped the file in a fresh `ErrCapture`, whose constructor truncates it first — now a plain `ifstream` read.
Re-run of run 2 pending on those fixes — see below.

Run 3 confirmed the `fork_pos` fix: parent outputs are deterministic across the branch's runs, B forked into
slot 1 at exactly snap_A (zero re-prefilled shared positions), and the park-resume path holds. Its remaining
failures were a third harness bug (fixed): `dump_layout`'s backwards scan for the summary's `(` stopped one
character short (at the space after it), so `sscanf` never matched and the page comparison ran on garbage (and
"passed" vacuously) — now an `rfind("(")`. Run 3 also showed the admission doing exactly what its max-reuse
rule says, which the test's story did not anticipate: after B exists, A's rerun scores B's kept position (6528,
one chunk above A's 6144 — B's prompt is two tokens longer) above A's own, so it **forks B** into a free slot
(identical text; the shared notes pages carry identical K/V); A2 then forks B again, and C takes slot 1 —
**overwriting B's fork-parent store**. That is safe by construction: the prefill's detach hook makes the
touched shared pages private before any write (slot 0's A-conversation pages stay intact), and `park_swap`
parks B's kept state before the overwrite (B stays resumable from tier 2). The test's assertions hold under all
of this; its comments now say so, and it gained a `reused >= snap_A` check on the post-branch rerun.

**Run 4: green (2026-11-28).** All of it: the 13-test no-model set, `state_roundtrip` (flat + paged),
`qwen35_paged`, `test-qwen35-fork` (Phase 2 regression), and `test-serve-kv-share` — `OK`, with the dump
comparison now executing for real (24 pages of each of 12 blocks, row 1024 bytes, byte-identical). Phase 3
host-verified.

## Scope (design doc, Phase 1)

- Lift the flat-only throw in `qwen35_load.cpp` for `--kv-store paged` / `tiered`.
- Paged addressing in the attention kernels: `attention.cu` (decode `attn_split_k`, verify `attn_mq_k`),
  `attention_fab.inc` (`attn_bf16_prefill_k`, `attn_blk_k`), `attention_qsa.inc` (QSA stays flat-only in Phase 1),
  plus the cache writers (`cache_write`, `cache_write_multi*`) in `qwen35.cu` / `qwen35_forward.cpp`.
- Flat `base()` path byte-for-byte unchanged (zero regression). Paged is selected by the store policy.
- Gated by the `qwen35_paged` token-identity test (paged vs flat, same prompt).

## Approach

### Page table (Option A, per the design doc)

Explicit device page-pointer table per (slot, layer, side). Rejected: deriving a per-slot base from the first
page id (works only because the pool hands a slot contiguous page ids at load; breaks when `fork_from`
aliases parent pages and takes scattered private pages in Phase 2).

Per slot, one device buffer `SeqState.kv_pages` (a `Buf`), laid out
`[own_attn_layer a][side K|V][logical page lpage] -> int64 device pointer`:

```
table[a * 2 * npl + side * npl + lpage] = (int64_t) kv_pool->page_ptr(KvTier::device, a, side,
                                                                    slot.device_table()[lpage])
```

- `npl = ceil(context / page)`, `page = kv_seq->page()` (256 for paged/tiered; the pool geometry's `page`).
- `KvRef.pages` (new, `qwen35_types.hpp`) points a layer's (K, V) slices into it; null = flat.
- Built once at load, right after `kv_seq->reserve(context_)`. The qwen35 engine never calls
  `truncate` / `offload` / `restore` (only `reserve`), and with `--kv-host 0` nothing leaves the device,
  so the table is valid for the engine's life. Graph capture is unaffected: every pointer in it is fixed.
- The table moves with the slot through `swap_seq` (it is a `SeqState` member).

### Kernel addressing

Position `p` -> logical page `p / page`, row within page `p % page`; the in-page row stride equals the flat
stride (the pool arena allocates `page * row` contiguous per layer+side). Helper (device):

```
krow(base, pages, p, page, row) = pages ? pages[p / page] + (p % page) * row : base + p * row
```

Per kernel:

| kernel | file | tile | addressing |
|---|---|---|---|
| `attn_split_k` (decode) | attention.cu | <=128 keys (64 for DIM 256) | spans <=2 pages: page of `k0` and page of `k0+tile-1`, one branch at the seam |
| `attn_mq_k` (verify, BF16 stage) | attention.cu | MQ_TILE keys/iter | per-iteration base from the iteration's first key |
| `attn_bf16_prefill_k` | attention_fab.inc | 32-key tiles | per-tile base (one extra load per tile per stage row-group) |
| `attn_blk_k` | attention_fab.inc | dense suffix, per-row start | per-row base (row starts are already per-row) |
| `cache_write` / `cache_write_multi*` (writers) | qwen35.cu, qwen35_forward.cpp | one position/token | `pages[pos / page] + (pos % page) * rowstride` per token |

QSA (`attention_qsa.inc`, `KvSelected`): arbitrary selected positions per row -> would need a per-key page
lookup in the sparse path. Stays flat-only in Phase 1 (existing forced-off-with-warning pattern).
The drafter kernels read the DFlash drafter's own ring caches, not the pool: no changes.

### Row layout per format

- Self-contained records (t4k / t4kv / tq3 / tq2: each record carries its own scale/norm): the paged in-page
  layout is the flat layout itself; only the base pointer becomes per-page.
- `q8k-turbo3v`: the flat layout is one data block `[context][kvh][hd]` then a separate scale block
  (`ks = k8 + context*kvh*hd`). Paged it must interleave data+scales per position row, so the writer and the
  reader change together (increment D).

## Plumbing (increment A)

- `KvRef.pages` (`qwen35_types.hpp`) — null = flat.
- `KvStep.kc_pages / vc_pages / kv_page` (`kv_format.hpp`) — appended after the defaulted fields, so the
  positional aggregate init in `attn_core` is untouched.
- `SeqState.kv_pages` (`qwen35_engine.hpp`) + `swap_seq` — the table swaps with the slot.
- `attn_core` / `attn_mixer` gain trailing `kc_pages / vc_pages` parameters (default null); call sites:
  `qwen35_spec.cpp` (pool refs pass their `.pages`; the MTP buffers pass nothing).
- `alloc_seq_state` (`qwen35_load.cpp`): `attn_layers` hoisted; paged sizing
  `KvPool(*kv_mem, g, nslots * npl, 0)` (flat: npl = 1, unchanged); the page table built per slot in the
  `key_cache` loop, into a host staging vector uploaded with one `cudaMemcpyAsync` (the `Buf` is
  `cudaMalloc`'d — the first round-trip's segfault was host stores straight into it); paged still throws at
  the top (until the kernels land), and will then require `opt.kv_host == 0` and force `kv_cmp` off.
- Compressed formats route through the multi-token verify path; the single-token `step()` reads uncompressed
  BF16 via `attention_decode` + `cache_write` and gets paged addressing too (increment B).

## Kernels, writers and guards (increment B)

All changed signatures take trailing `kc_pages / vc_pages / kv_page` (default null / 0), so every existing flat
call site is untouched. The paged branch is always `pages ? per-position page base : the old flat arithmetic`
(a wrong paged path cannot change flat output). The in-page row stride equals the flat row stride, and
`kv_page = kv_pool->geometry().page` (256 paged).

- `qwen2.cu` / `qwen2_kernels.cuh` — `cache_k` + `cache_write` (the single-token writer shared with qwen2;
  `attention_decode` and friends are declared here, defined in the qwen35 attention).
- `attention.cu` — `attn_split_k` (decode: V-staging + K loop, a tile of 64/128 keys spans <= 2 pages),
  `attn_mq_k` (verify, BF16 stage: per-key row base after the SEL remap; the Q8 / turbo3v branches are
  increments C/D), and the `attention_decode` / `attention_decode_multi*` wrappers (page-size check).
- `attention_fab.inc` — `attn_bf16_prefill_k` (per-key row base in the 32-key tile stage), `attn_blk_k`
  (per-slot row base for the K score read and the V value-sum read), `mq_launch` (forwards to both
  `attn_mq_k` call sites and `attn_blk_k`), and the `attention_mq256` / `attention_mq256_prefill` wrappers.
  `attention_mq256_prefill_bidir` stays flat-only (embedders only).
- `qwen35.cu` / `qwen35_kernels.cuh` — `cache_write_multi_k` + wrapper (per-token page base; rejects a ring
  with pages; the flat path is byte-identical).
- `kv_dense.cpp` (`KvFormat::write_and_attend`, the BF16 reference format) — passes the `KvStep` page fields
  to the writer and to all three attention call shapes (tree/chain `par`, prefill chunk, the off-8 loop).
- `qwen35_forward.cpp` (`step()`) — the single-token decode passes `key_cache[attn_i].pages` /
  `value_cache[attn_i].pages` / the pool page size to `cache_write` and `attention_decode`; a defensive
  throw in the ungated dim-128 branch (which stays flat-only).
- `qwen35_load.cpp` (`alloc_seq_state` + `qsa_setup`) — the paged throw becomes the guard block:
  - `--kv-host > 0` with paged -> throw (host pages are not wired to the kernels yet).
  - paged + a compressed KV format -> throw "paged attention reads BF16 KV only so far" (lifted increment
    by increment: self-contained formats in C, `q8k-turbo3v` in D).
  - paged + head_dim != 256 -> throw (only the 256-dim kernels got paged branches).
  - `--kv-compact` is forced off with a warning (TqCache compaction is flat-only).
  - QSA is forced off through the existing `why` chain ("a paged KV store (flat KV only so far)").
  - Tree verify (drafter trees) -> throw if the store is not flat.
  MTP chains are unaffected: the MTP layer KV is flat buffers (pages null), and the target's chain verify
  uses the two-part `attn_mq_k` (blk = 1) + `attn_blk_k`, both paged.

## Compressed formats (increment C)

Every `KvSplit` codec and the turbo formats whose records are self-contained: the paged in-page layout is
the flat layout itself, only the base pointer becomes per-page. Same trailing-page-params pattern as
increment B; every flat call site (QSA branches, host wrappers, tests) untouched.

- `kv_tq3.cu` — `attn_tq3kv_k` (the shared codec kernel: per-key page base after the SEL remap; the VQ fast
  branch `attn_vq_k` / `attn_v48_k` stays flat-only and is bypassed under paged by a `!kpg` condition —
  the generic path does the same arithmetic), `attn_blk_codec_k` (per-slot page base; the chain2
  merge kernel), `blk_merge`, `tq3_launch`, `tq3_prefill` (PF_KEYS prefill shape), and
  `attention_kv_split` / `attention_kc_vc` (defensive throw for paged + QSA rows or a stand-in segment —
  both flat-only; the live paged paths are the plain and the chain2-`par` paths). Writers:
  `cache_write_multi_tq3_k`, `cache_write_multi_tq2v_v`, `cache_write_multi_qn` (q8/q4), `cache_write_tcq`
  (tcq2/tcq3) and the `cache_write_kv_side` / `cache_write_multi_tq3kv` / `cache_write_multi_tq3k_tq2v`
  host wrappers — all per-token `pages[pos / page] + (pos % page) * rowstride` stores.
- `attention_ctv.inc` — `attn_ctv_k`: the Turbo4-K `stage_k` branch and `stage_v` get the per-key page
  base (T3V and T4V records alike); the Q8-K staging branch (with its separate scale array) stays
  flat-only — it belongs to `q8k-turbo3v` (increment D).
- `attention_fap.inc` — `attn_t4kv_prefill_k` (the FA-style prefill kernel): the tile loader takes the
  page of each key.
- `attention_fab.inc` — `ctv_launch` (page-size guard, pages to the kernel), and the
  `attention_mq256_t4k_turbo3v` / `attention_mq256_t4kv` / `attention_mq256_t4kv_prefill` wrappers.
  `attention_mq256_q8_turbo3v` stays flat-only (D).
- `qwen35.cu` — `cache_write_multi_turbo4_k_k` (the templated Turbo4 writer; one store line serves K and V)
  and `cache_write_multi_turbo3_v_k`, plus the `cache_write_multi_t4k_turbo3v` / `cache_write_multi_t4kv`
  host wrappers.
- `qwen35_kernels.cuh` — the nine public declarations extended with defaulted page params.
- Format structs (`kv_split.cpp`, `kv_turbo.cpp`, `kv_tq3k_tq2v.cpp`, `kv_tq3.cpp`) — pass the `KvStep`
  page fields to their writers and attention (K side `a.kc_pages`, V side `a.vc_pages`, both from the
  `KvRef.pages` plumbing of increment A, which fills the same `KvStep` that drives `write_and_attend`).
- `qwen35_load.cpp` — the paged guard now throws only for `q8k-turbo3v` (the one registered format whose
  flat layout is not self-contained: a separate scale block); the QSA `why` message updated.

## q8k-turbo3v (increment D)

The one format whose flat K layout is not self-contained: one int8 data block `[context][kvh][256]` plus a
separate scale block `[context][kvh][8 fp16]` (per-32 absmax, plain — not the rotated KvSplit q8 codec, which
is why `cache_write_multi_qn` was not reusable). Paged, the K side becomes one self-contained record per
(position, KV head): `[256 int8 | 8 fp16 scales]` = 272 B — the same total bytes per position as the flat
`key_bytes`, so the pool geometry is unchanged. Same quantization as the flat writer, same V side
(`cache_write_multi_turbo3_v_k`, already paged from increment C).

- `qwen35.cu` — new `cache_write_multi_q8_paged_k` (per-32 absmax via the warp shuffle, scales into the record);
  `cache_write_multi_q8_turbo3v` gains trailing page params and branches paged/flat.
- `attention_ctv.inc` — `attn_ctv_k` Q8-K `stage_k` branch: the paged record is loaded with the same
  `kpg[pos / kv_page] + (pos % kv_page) * kvheads * 272` arithmetic as the Turbo4-K branch; the scales come
  from `record + 256` instead of the flat scale block.
- `attention_fab.inc` — `attention_mq256_q8_turbo3v` forwards the pages to `ctv_launch<false>`.
- `kv_turbo.cpp` — `KvQ8Turbo3V::write_and_attend` paged-aware (`ks = nullptr` when paged: the scales are in
  the records); defensive throw for paged + QSA rows (the QSA reader is flat-only, as under the engine `why`
  chain that forces QSA off with a paged store).
- `qwen35_load.cpp` — the paged guard no longer throws for `q8k-turbo3v`; `kv_dump` gains `kv_dump_q8k` so a
  flat dump's q8k K page (the whole context's `[data block | scale block]`) is relaid into the canonical
  record order the paged store dumps verbatim — both engines then emit one byte stream.
- `qwen35_kernels.cuh` — the two declarations gain the defaulted page params (defaults in the `.cuh` only).

| # | content | verified |
|---|---|---|
| A | plumbing above; flat untouched | host: build + flat ctest (round-trip 3: ctest 11/11, `state_roundtrip` PASS). The first `qwen35_paged` run segfaulted in the page-table fill (host stores into device memory) — fixed in `ccb9f7e` |
| B | the kernels, writers and guards above; `qwen35_paged` test | host (round-trip 4): build PASS, ctest 11/11, `state_roundtrip` PASS, `qwen35_paged` PASS (paged == flat tokens, 3.29 s), paged tqserve starts |
| C | self-contained compressed formats (t4k / t4kv / tq3 / tq2 / q8 / q4 / tcq2 / tcq3): reader + writer paged addressing (detail below) | VERIFIED (round-trip 9): `qwen35_paged` PASS for all eight formats (bf16, tq3, t4kv, tq3/tq2s, tq3k-tq2v, t4k-turbo3v, q8/tcq2, tcq3/tcq2) once the free-memory wedge was pinned (below) |
| D | `q8k-turbo3v`: self-contained paged K record (data + scales interleaved), writer and reader together, canonical dump order | VERIFIED (round-trip 10): `qwen35_paged` PASS with `TQLLM_KV=q8k-turbo3v` (3.08 s) — the ninth and last format; **Phase 1 complete** |

Out of Phase 1 scope, deliberately: QSA / TqCache-compact / staged (flat-only with the existing warnings),
state export/import on paged (skips layers with null `p` — document or fix later), `tiered` offload
(device pool always holds everything when `kv_host == 0`, so offload is a no-op that fails safely).

## Test plan

`tests/qwen35_paged.cpp` (written; registered in `CMakeLists.txt` beside the qwen35 tests, `SKIP_RETURN_CODE
77`, no existing ctest name touched): model-level test like `state_roundtrip` (`TQLLM_TEST_MODEL`, skip with
exit 77 without the model). Two engines over the same > 256-token prompt (60-note pattern):
`opt.kv_store = "flat"` vs `"paged"`, `opt.kv` = the shared KV format (paged reads every format in
Phase 1; the comparison must share it), `opt.kv_host = 0`, context 1024 (= 4 pages of 256), 48 greedy tokens
via `select_slot(0)` + the `spec_begin` / `spec_advance` / `spec_finish` loop. The token lists must be
identical. The KV format is `TQLLM_KV` (default bf16); the two engines share it. Determinism pins (round 8,
after the free-memory wedge was found): `TQLLM_DEBUG=prefill_path:old` (set by the test unless the user
already set it) so the prefill GEMM path comes from the deterministic rule instead of the live-timed
`calibrate_prefill`, and `ubatch = 1024` so the prefill chunk does not depend on free memory. The host
script runs it
for each format (bf16, tq3, t4kv, tq3/tq2s, tq3k-tq2v, t4k-turbo3v, q8/tcq2, tcq3/tcq2, q8k-turbo3v —
t4kv before the asymmetric formats as the discriminator, the loop collects every failure instead of
stopping).

The test also dumps both engines' KV caches (`TQLLM_KV_DUMP`, see "KV byte dump" below) and byte-diffs
them: dump bytes identical → a remaining token difference is in the reader; a mismatch inside a written
position (< 904) → the writer, or the page addressing, of that (layer, side).

Coverage note: the 0.8B Q8_0 test model's weights are not TQ3_4S / BF16, so `step()` routes to
`verify(1) + commit(1)` — the test exercises the fab prefill, `attn_mq_k` (blk = 1, chain2 two-part) +
`attn_blk_k` and the paged `cache_write_multi`, not the direct-decode `attn_split_k`. The paged decode path
is compile-checked in Phase 1; exercising it needs a TQ3_4S / BF16-weights model (e.g. the 27B-TQ on the
host), a follow-up.

The 0.8B model is gated, head_dim 256: decode uses `attention_decode` / `attn_split_k` (not the ungated
dim-128 `attention_gen128`), so `attention_gen128` stays flat-only in Phase 1.

## The free-memory wedge (found round 8, pinned round 9)

Symptom: `qwen35_paged` failed for tq3/tq2s only (token 25), while every other format — including
tq3k-tq2v, the identical 112 B K / 80 B V row split — passed. The KV byte dump (round 8) showed the
differing bytes start at offset 0: the K record of position 0 of the first full-attention layer, written
before any attention has read the cache, differing by 2/65535 in one fp16 scale (~0.1 %). A misplaced
record would have shown large, structured differences; this was a small input perturbation.

Root cause: the two engines do not start from bit-identical hidden states, for two independent
free-memory reasons:

1. `calibrate_prefill()` (qwen35_forward.cpp) live-times the prefill GEMM options and picks a per-format
   crossover ("I8H: … -> native up to N columns"). The paged pool (one arena per layer × side × page)
   holds ~20 MB more than the flat pool (one arena per layer × side), so `cudaMemGetInfo` differs and the
   crossover lands on different sides: flat "native up to 1496 columns" (the whole 904-column prefill goes
   through the native I8H path) vs paged "714" (the prefill goes through dequant + FP16 GEMM). Those paths
   round differently at bf16 level, so every MoE/MLP output — hence every later K/V record — differs
   slightly from the first MoE block on. (The first *attention* layer is not global layer 0; the leading
   Gated DeltaNet layers already carry MoE blocks, which is why even the K of position 0 differs.)
2. `NPF` / `NBUF` (the prefill chunk) are also sized from free memory, so even the chunking can differ.

Fix (in the test, not the engine): `TQLLM_DEBUG=prefill_path:old` selects the deterministic, untimed
prefill-path rule (an existing escape hatch), and `ubatch = 1024` pins the chunk; both runs then take
identical GEMM paths on identical shapes and start bit-identical. Round 9: all eight formats pass with the
pins.

Standing lesson: any bit-exact A/B between two engines in this codebase (not just paged vs flat) must pin
`prefill_path` and the prefill chunk, or the comparison measures the calibration lottery. The pins live in
`qwen35_paged` today; if a future test needs engine-vs-engine equality, take them from there.

## KV byte dump (debug tool, kept in tree)

`TQLLM_KV_DUMP=FILE` makes the engine dump its whole K/V cache after every prefill — `kv_dump()` in
qwen35_load.cpp walks [attention layer][side K/V][logical page] and copies each page's rows via
`KvStore::row`, in position order, so flat and paged dumps of the same model are directly byte-comparable
(the stderr line prints the geometry: attention layers, pages of N, for decoding offsets). The canonical
order is the paged record order `[position][KV head record]`; every format but `q8k-turbo3v` is
self-contained and dumps verbatim, and a flat q8k K page is relaid out into it (`kv_dump_q8k`, see
increment D). `qwen35_paged` uses the dumps around both engines and reports the first differing offsets;
the hook in `dflash_begin` is inert without the env var. Positions past the last written token are
unwritten on both sides and may differ harmlessly (the test compares 48 generated tokens as the
assertion, the bytes as diagnosis).

## Phase 0 — refcounted pages + `fork_from` (done 2026-11-27, verified in the sandbox)

The model-agnostic pool work of the design doc — fully CPU-testable, so no host round-trip was needed.

- `KvPool` (per tier arena): a `count` vector parallel to the free list (0 = free). `take` asserts the page
  is unowned and marks it held once; `give` decrements and returns the page to the pool only at 0;
  `ref` / `alias` expose the count (aliasing a free page, or giving an unowned one, throws).
  `move` / `move_part` copy a whole page or its first `rows` positions across tiers and refuse a shared
  destination (count > 1 is immutable; a shared source is fine — reads are safe). Bookkeeping only: no
  kernel or layout change, the flat path untouched.
- `KvStore::fork_from(parent, pos)` on a fresh store of the same pool: logical pages `[0, pos / page)` are
  the parent's pool pages (aliased, counts up, `tier_` / `id_` / `dev_table_` copied), the partial page
  holding `pos` is a fresh private device page with `move_part` of its first `pos % page` rows (works from
  a host-tier parent page), `mark_ = pos`, `pinned_pages_` inherited clamped. Throws on a non-fresh store,
  a cross-pool parent, a flat store (`page() >= context_`), or a position past the parent's data; returns
  false (store untouched) when the partial page would need a device page and none is free.
- `mark_` / `reserved()`: `reserved()` is the last valid position — for a forked store that is the fork
  point until `reserve` advances it (`reserve` loops on the pages-backed range, not `reserved()`, then
  raises the mark; `truncate` clamps it). Nothing outside `src/kv` reads `reserved()`, so the semantics
  change is contained.
- Eviction around sharing: `evict_candidate` skips pages with `ref > 1`; `offload` refuses shared pages and
  a protected store (new `protect(bool)` / `is_protected()`, for Phase 3's active-conversation rule). A
  branch restoring a shared host page copies it and unrefs — the parent keeps its own reference.
- `tests/kv_store_share.cpp` (ctest `kv_store_share`, beside `kv_store`, CPU, byte-budget `FakeMemory`):
  pool refcount accounting (alias / give / free, refused writes into a shared page); fork page identity
  (a shared row is the same device address; a partial-page row is a copy at its own address); the parent
  byte-identical after a fork; branch writes staying out of the parent's pages; boundary / zero /
  pool-full forks; mark / reserve / truncate semantics; forks through offloaded host pages (a shared host
  page restored independently by branch and parent); destructor order both ways; rollback unref; eviction
  skipping shared pages; protected offload refusal; the throw guards.
- Also fixed here: `TQLLM_KV_DUMP` (the Phase 1 debug dump) was read in the qwen35 engine but never
  registered in `config/flags.yaml` — the full CPU ctest's `flags_registry` caught it; the flag is now
  registered (kind debug) and `flags_gen.hpp` / `docs/FLAGS.md` regenerated.
- Sandbox toolchain note: the sandbox has no system glibc headers — build with the bundled toolchain
  (`/home/openchamber/toolchain`, gcc-14 in `usr/bin`) via
  `-DCMAKE_C_COMPILER=.../usr/bin/gcc-14 -DCMAKE_CXX_COMPILER=.../usr/bin/g++-14` plus
  `-DCMAKE_C_FLAGS/-CXX_FLAGS "-idirafter <toolchain>/usr/include -idirafter <toolchain>/usr/include/x86_64-linux-gnu"`
  and `-DCMAKE_EXE_LINKER_FLAGS "-L<toolchain>/usr/lib/x86_64-linux-gnu -Wl,-rpath-link,..."` (`-isystem`
  does not work: `#include_next` in the C++ headers skips directories before the C++ stdlib ones).

## Host loop

The sandbox has no `nvcc` / GPU: the qwen35 engine and all kernels compile only with `TQLLM_CUDA=ON`, so every
increment is verified on the GPU host.

- The sandbox stages two things in the openchamber bind mount (a host directory synced with the sandbox):
  `kvunify-src.tar.gz` (the whole tree, no `.git` / `build`) and `kv-unified-build-test.sh`. The user runs the
  script on the host: `bash kv-unified-build-test.sh` (it defaults `DOCKER=podman`).
- The script unpacks the tarball to `~/kvunify/src`, builds with the repo's own base image
  (`nvidia/cuda:13.0.1-devel-ubuntu24.04`, tests enabled, host GPU's compute cap), then runs the qwen35 + kv +
  layering ctest targets, and with the split Qwen3.5-0.8B model: `state_roundtrip` (flat regression) and
  `qwen35_paged` once per KV format (TQLLM_KV loop: bf16, tq3, t4kv, tq3/tq2s, tq3k-tq2v, t4k-turbo3v,
  q8/tcq2, tcq3/tcq2, q8k-turbo3v — increments B + C + D; the loop keeps going past a failure and reports
  all failures at the end, so one run yields every data point). Last it starts
  `tqserve --kv-store paged --kv bf16` and
  waits for the port: tqserve binds its listener only after the model loaded (bind at tqserve.cpp:725, after the
  load at :477), so a TCP connect — polled with bash `/dev/tcp`, the image has no curl/python3 — means the paged
  engine came up; on failure the script dumps the server log. The build dir persists at `~/kvunify/build`, so the
  next round-trip is an incremental rebuild.
- The model pipeline mirrors `kv-unified-host-check.sh`: download (sha256) + `gguf_split_gdn.py`, cached in
  `~/models-qwen08b`. SELinux: all host mounts use `:z`.
- The repo `Dockerfile` builds `-DBUILD_TESTING=OFF` and only `tqserve tqtokenize tqfn-pack` — irrelevant here;
  the build script drives cmake directly.
- Baseline (verified on the host, engine 1.8.4): fit "1 slot x 32768, KV cache q4/tcq2 (asked bf16), prefill
  -ub 512, FP16 weight blocks", ~606 tok/s prefill, ~437 tok/s decode, `--embed-host on --head-host on`.
  Any regression in the flat path shows up there first.

## Risks / notes

- Kernels are written blind in the sandbox; the host build is the only compile check. Keep each kernel change
  minimal and flat-gated (`pages ? ... : base + p * row`) so a wrong paged path cannot touch flat output.
- `device_table()` is the host-side `dev_table_` vector (-1 off device) — safe to read at load.
- Pool sizing paged: `nslots * npl` device pages, 0 host pages. `tiered` degenerates to paged (offload has no
  host page and fails) — safe, since the device pool holds the whole context.
- `test_archive_not_referenced`: no archive file name may appear in `.txt/.cmake/.cpp/.cu/.cuh/.hpp/.h/.inc/.py/.sh/.yml/.yaml`
  files or the Dockerfile.

## Phase 4 — configuration, sizing, rollout (complete 2026-11-28, host-verified)

Design doc §5: make the fork opt-in, validate the load, and make the pool's room visible. No
behaviour change for any existing user: everything is default-off.

- **`TQLLM_KV_SHARE`** (env, `config/flags.yaml`: default off, owner qwen35, no expiry — rule 9;
  `gen_flags.py --check` passes). Parsed in the qwen35 engine constructor (only `on` / `off`
  accepted, anything else throws). It gates the two entry points, nothing else:
  - `fork_pos` returns 0 when off — the scheduler's admission then simply never forks (it needs
    `fork_pos >= kShareGain`), and the park / `share_kept` path takes the request as before. No
    scheduler change.
  - `fork_state` throws when off — a test or tool that calls it directly gets an error instead of
    a silent no-op gate.
  - When on, the load prints `tqllm: KV share: on (<store> KV, <n> slots): …`.
- **Load-time validation** (`alloc_seq_state`, first-slot pool branch — the one place where the
  staged mode is known): a flat store is refused ("a flat store is one page the whole
  conversation rewrites"); a staged `--kv-host` tail is refused inside the same error ("the staged
  --kv-host tail rewrites old KV rows in place, a shared page must never change" — checked first,
  since staged implies flat a separate staged check would be unreachable); `--kv-compact` is
  refused ("TqCache compaction rewrites old KV rows in place"). The pool headroom print below
  makes the fixed tier-2 budget visible; the budget itself is the documented follow-up.
- **`--prompt-park-mb M`** → `EngineOptions::prompt_park_mb` → `StateStoreOptions::byte_budget` in
  `park_init`: the park's tier-2 byte budget (MiB), capping total parked bytes across all spaces
  (over budget the park's own order applies: dead states first, then live). The park line gains
  ", capped at M MiB in total" when set. Not added to the CLI usage text (like `--prompt-park`).
- **Fit pool headroom**: new `KvPoolInfo {pages, free_pages, pages_per_context}` on `Engine`
  (default `pages = -1` = no paged pool; the qwen35 override reads the pool, LockstepEngine
  forwards it) printed by `load_fitted` after a load with a paged pool:
  `tqllm: fit: KV pool: P device pages (Q per context), F free - F/Q more full-context resident
  conversation(s) beyond the N slots (a fork adds none: it aliases the parent's pages)`. Honest
  note: the pool is sized exactly `nslots × npl` pages at load, so F = 0 and the line prints
  "0 more" until pool oversizing lands (documented follow-up; option shape open).
- **Tests**: `tests/qwen35_fork.cpp` and `tests/serve_kv_share.cpp` now `setenv("TQLLM_KV_SHARE",
  "on")` — they exercise the fork path, which is opt-in now. `tests/engine_options.cpp` covers
  `--prompt-park-mb` parsing. No existing ctest name touched (rule 10).

Sandbox: build + ctest 99/104 (the 5 failures are the known numpy-dependent Python converter
tests, baseline and unrelated); `flags_registry`, `layering`, `engine_options`, `kv_store_share`,
`serve_admission`, `conversation_state`, `public_tree` all pass. The qwen35 engine files,
`load_fitted.cpp` and the two fork tests compile only in the host build — the host run is the
compile check for them.

**Host verification: `kv-unified-phase4.sh`** (staged beside the Phase 3 script; same container /
build / model / splitter pattern, `~/kvunify/build`, GPU must be free — stop the production server
on :8086 first). Order: no-model cset (+ `flags_registry`, `engine_options`) → `state_roundtrip`
flat + paged → `qwen35_paged` bf16 → `test-qwen35-fork` → `test-serve-kv-share` (420/300 notes) →
live `tqserve` checks on 3 slots × 8192: (a) flag **off**, flat — loads and serves both requests,
no "KV share: on", no "fit: KV pool:" line, no fork line (the park path takes the branch);
(b) flag **on**, `--kv-store paged --kv bf16 --prompt-park 8 --prompt-park-mb 64` — the "KV share:
on" line, the "fit: KV pool:" line, the "capped at 64 MiB in total" park line, and a real fork
over the chat template (below); (c) the three refusals: flat + flag, staged (`--kv-host 8192
--kv tq3 --kv-stage on`) + flag, paged + `--kv-compact 4` + flag — each must fail the load
naming the conflict.

**The fork shape over the chat template** (host run 2: the first live scenario — a single-turn
request A, then a divergent single-turn B — did not fork, and the engine was right): with a
chat template, the kept state sits at the **last message start** (the generation opening,
`kept_state_msg`), i.e. *after* the request's own question, so a divergent single-turn request
has no kept position that is a prefix of it (`fork_pos`'s `fits` fails). The forkable shape is
a conversation whose divergence comes at or after the kept position: the script drives a
two-turn conversation (notes + turn 2, so the stored state is `[u1, a1, u2, a2-open]` with the
kept state at the generation opening) and then re-sends the same history with a **different
final assistant echo** — it shares the stored sequence up to exactly the kept position and
diverges in the reply region, so it forks into a free slot at the generation opening instead of
overwriting. The script also asserts the boundary in the negative: a single-turn divergent
request must NOT fork. (The in-process `serve_kv_share` test uses raw `chat = false` prompts
with no message starts, so its kept state falls back to the chunk grid inside the notes —
before the question — and forks there; both shapes are the same `fits` rule.)

**Host run (2026-11-28, `kv-unified-phase4.sh`): PASSED.** No-model cset 15/15 (incl.
`flags_registry`, `engine_options`), `state_roundtrip` flat + paged, `qwen35_paged` bf16,
`test-qwen35-fork`, `test-serve-kv-share` (byte-identical shared pages, park resume at 4608);
flag-off flat: no share / pool / fork lines, both requests served; flag-on paged: all three
load lines present ("KV share: on (paged KV, 3 slots)", the "fit: KV pool: 96 device pages
(32 per context), 0 free" line, the park line with "capped at 64 MiB in total"), the
divergent second turn forked, and the single-turn divergent request stayed cold; the three
load refusals each named their conflict.

One detail worth keeping: the branch forked **slot 1**, not slot 0 —
`slot 2 forks slot 1's conversation at 6647`. Turn 2's echoed reply re-tokenizes slightly off
the stored generated tokens (detokenize → template re-render → tokenize is not bit-exact), so
turn 2's prompt diverged from the stored conversation *inside* the echoed reply, before its
own question: turn 2 itself forked (slot 0 → slot 1 at the generation opening) instead of
resuming in place, and the test's branch then forked the turn-2 conversation (slot 1 → slot 2
at 6647, past the whole shared history). Both forks are the same rule doing its job — a
divergent request branches, the parent's state stays intact in its slot; the check is
parent-agnostic on purpose. If the echo round-trip *were* bit-exact, turn 2 would resume in
place and the branch would fork slot 0 directly.

## Post-port: fork curation + 27B agentic validation (2026-11-28)

- Fork curated and pushed as the new private repo `zxbc/tqllm-kvunified` (README gains a
  "Branching conversations: KV sharing" section; the upstream remote is kept as `upstream`).
  The design doc stays out of the repo, as always.
- The documented follow-ups (pool oversizing, resident-parked stores, per-page token-hash
  metadata) are parked as an **optional** todo — the port is complete without them. Suggested
  order: oversizing, then resident-parked + hashes together.
- `kv-share-agentic-27b.sh` staged for the host: the production UD-IQ4_XS 27B on the 3090,
  paged + flag on, 3 slots x 13312 per slot, the DFlash2 drafter on (the production pairing;
  `DRAFTER=0` disables), against the design's agentic shapes — subagent fan-out on a shared
  long system prompt (the `pc_sys` boundary), a branch with a divergent final echo, the
  parent's continuation after the branch (shared pages stay intact), a mid-turn side request
  (decision 1's defer/fork boundary), pool coexistence, and a flag-off A/B arm for the TTFT
  delta. Run pending.

### Host runs 1-2 of the agentic validation (2026-11-28): two test-harness fixes, one fork gap

- **Run 1 failed on a model counting error, not a KV bug.** S1 (the cold first request — no
  sharing involved yet) answered "42" for "how many notes mention depot 3" (true: 43). The
  model miscounted 300 lines; a 27B IQ4 does not count lists reliably. Every content check is
  now a single-fact lookup with a precomputed exact answer — Note 100 -> 100*37%101 = 64,
  Note 200 -> 27, Note 150 -> 96, Note 45 -> 49, Note 10 depot -> 10%7 = 3, and the four
  pressure conversations' Note 100 -> 62 / 19 / 69 / 17 (all distinct: the pool test also
  catches cross-conversation bleed). Same property under test (the branch must have read the
  notes through the aliased pages), no model flakiness.
- **Run 2: the OFF arm passed** (S1 TTFT 6.21 s, S3 0.18 s — flat slot reuse re-prefills only
  the diverged tail, S2 3.16 s; all answers exact, no fork lines). **The ON arm died at
  start-up**: `tqserve: --kv-store paged: --kv-host is flat-only so far`. Chain: at 3 x 13312
  the first fit load (weights 14.5 GB + drafter + ~2.6 GB bf16 KV + both engines' buffers)
  leaves 0.41 GB free, under the 1.21 GB margin (base + 3 x 128 MiB drafter slot reserve);
  the fit's step-0 answer is a measuring load with ALL KV in host memory, and
  `alloc_seq_state` refuses any host KV under paged (Phase 1: device-resident). The flat arm
  absorbs the same shortfall silently (host placement is its whole point), so only the ON arm
  crashed.
- **Run-side fix (in the script, no rebuild):** pin `--embed-host on --head-host on` on BOTH
  arms — the exact placement (same answers, ~2 GB less VRAM, decode cost ~0.3 % per the
  options doc), which meets the margin at the first load so the KV never moves. This is the
  documented recipe for a tight 3090 (progress doc, the 16 GB entries) and keeps the A/B
  fair.
- **Latent fork gap (parked, own todo):** the fit loop has no paged special case — under
  `--kv-store paged`, ANY first-load margin shortfall crashes with the confusing flat-only
  message instead of either skipping the host-KV steps (embeds / head steps still apply) or
  refusing with an actionable error (smaller `--np` / `--context`, `--embed-host on
  --head-host on`, or `--kv-store flat`). Fix belongs in `load_fitted.cpp` + the paged
  guard in `qwen35_load.cpp`.

### Host runs 3-4 of the agentic validation (2026-11-28): ON arm passes end to end; S6's overlap still untested

- **Run 3: the ON arm hung at S6.** S6 is the only scenario that puts two slots in
  generation at once — the first execution of the batched two-slot decode step
  (`dflash_step` -> `tree_step_batch`, paged + tree + drafter; every scenario before it,
  and the whole closeout A/B at np=1, ran one slot at a time). GPU ~0 %, VRAM loaded,
  no progress for 5+ minutes; the user killed it. Unreproduced since — and not yet
  cleanly reproduced by design (below). Watchdog added (180 s: nvidia-smi + gdb thread
  stacks + log tail), `TQLLM_DEBUG=park,steps` on both arms.
- **Run 4: the ON arm passed everything.** S1 6.48 s (A1=64); S2 in place 0.20 s;
  S3 forked — `slot 1 forks slot 0's conversation at 5610` = the a1 turn anchor
  (S3's shape echoes a1alt, a divergent reply: fork at the start of the divergent
  message, exactly the designed "guaranteed fork"), TTFT 3.43 s (suffix prefill);
  S4 in place 0.19 s with the right answer (the parent's pages survived the fork);
  SA forked slot 1 at 4096 (the system boundary, the pc_sys path), 3.27 s; S6 main
  in place 0.19 s / 3.16 s at ~200 tok/s; P1-P4 3.76/3.65/3.18/3.18 s with 62/19/69/17
  (all four distinct — no cross-conversation bleed); VRAM flat at 22396-22406 MB across
  the whole run; pool line "156 device pages (52 per context), 0 free". Every content
  check exact on both arms.
- **Run 4's S6 did not test the scenario.** Main finished in 3.16 s; the side request
  landed at t=5 s (the script's sleep) — no overlap, so the batched two-slot step never
  ran and run 3's hang remains unexplained. The side request's fork was refused and it
  fell back to a scratch prefill (TTFT 4.02 s).
- **The S6 side fork refusal: the park byte budget.** A fork into a slot that already
  holds a conversation must first park that conversation's kept state
  (`fork_state`, qwen35_forward.cpp:2166-2176), and a conversation's kept blob is ~1 GB
  (KV rows up to the snap + the drafter ring + the recurrent state) — over the 512 MiB
  `--prompt-park-mb` budget, so the park refuses (`Put::NoRoom`/`Refused`) and the fork
  dies with "no room in the park for the branch's kept state". Refusals recover with a
  scratch prefill, but they defeat the test. Run 5 raises it to 4096 (host RAM; up to
  three conversations park at once, ~1 GB each).
- **Run 5 changes:** `--prompt-park-mb 4096` (and the park-line assertion no longer
  hard-codes the budget); S6 `sleep 5` -> `sleep 1.5` so the side request lands
  mid-generation (main: TTFT 0.19 s + ~3 s of 600 tokens — the side now lands ~400
  tokens from the end, which is the scenario: the concurrent batched step, the path that
  hung in run 3); the watchdog fires on either S6 request, not just the main; a new
  assertion greps on.log for `bstep segs 2` (the batched step actually happened); a fork
  refusal now prints its reason line before the die.
- **Open question (the admit lines will settle it):** the OFF arm's S2 TTFT is a full
  prefill (3.16/3.18 s in runs 2 and 4) while its S3 (same shape, same stored
  conversation shape) resumes in ~0.18 s. `admit key ... reuse X of Y` lines from
  `~/kvunify/agentic-logs/{on,off}.log` show each admission's computed reuse; if the
  reuse is 4096 but the TTFT is still a full prefill, the flat path is ignoring the
  admitted reuse (an admission/engine mismatch worth a bug).

### Host runs 5-6 and the P1 wrong answer (2026-11-29): a stale captured graph

- **Runs 5 and 6: every fork/park/pool mechanic is sound.** Run 5's mass fork refusals
  were the test's own stale `--prompt-park-mb 512`, below one 833 MB kept blob; with
  4096 the same sequence forks everywhere it should. Run 6: S3, SA, S6-side, P0 and P1
  all forked at `pc_sys` 5610, each parking the branch slot's state first (3 parked =
  2.63 of 4 GiB, zero refusals), S6's mid-turn overlap and the batched two-slot step ran
  clean (run 3's hang did not reproduce), S4's parent stayed intact, VRAM 22338 MB. Every
  fork lands at 5610 because that is the only kept position that carries a host state
  copy (the snap/anchor copies are absent) — expected, not a bug.
- **P1 answered 34 instead of 19 — only on the ON arm, only with the drafter.** Not a
  model limitation (an earlier note here said so; that was wrong). A lookup probe on the
  OFF arm (`kv-probe-lookups.sh`) answered all 15 precomputed lookups exactly, P1's
  included. The ON arm reproduces 34 deterministically with the same geometry
  (`kv-probe-onarm.sh`: ON 34, OFF 19, every other request identical on both arms).
- **Ablation (`kv-probe-ablate.sh`), same build, ON arm:** without the drafter 19,
  without the S6 concurrent pair 19, with slot 2 empty at P1's fork 19, base 34. So the
  bug needs the drafter *and* the concurrent pair — but neither can be the cause:
  `accept()` only commits tokens the target itself verified, so a wrong draft can never
  reach the output, and the answer therefore comes from the target's own verify forward
  reading different KV.
- **The cause: the verify graphs' keys named the step, not the slot's page table.**
  `fill_kv_pages()` allocates a *fresh* `kv_pages` buffer whenever a slot's store is
  rebuilt, and `fork_state` rebuilds the branch slot's store. A captured graph bakes in
  the table's device address (`attn_mixer` / `attn_core` take `kc_of(slot)[li].pages`),
  while the keys carried only `(n, slot, cur, sp, bucket, ...)`. With `NSLOT = 2` the
  `(cur, sp)` pairs cycle through all four combinations inside any two-step request, so
  P1's first decode step after the fork matched a graph captured while slot 2 held the
  previous conversation and walked the old page mapping into pool-reused pages — which is
  why the answer (34 = Note 91 in the *main* note set, outside P1's 0-22 value range)
  belonged to another conversation. P0 survived by pool ordering: its freed pages came
  straight back to it. The OFF arm is immune: a flat store's base pointer never moves.
  The drafter and the concurrent pair only decide which keys were captured and which key
  the first step lands on — both dodge the stale entry.
- **Confirmed with `--graph-cache 0`** (new: the option now accepts 0 and runs every
  step, the drafter block included, eagerly with no capture at all; the callers still
  launch a no-op exec). Base sequence, no graphs: P1 = 19, every lookup exact.
- **Fix (`9fe88d8`):** a per-slot `kv_gen` is bumped in `fill_kv_pages` and on eviction,
  carried in `SeqState` and swapped with the slot, and folded into all three verify-graph
  keys (`verify_async`, `dflash_step`, `tree_step_batch`). Verified on the host: the base
  sequence with graphs on answers 19 again. The temporary debug commit (`71b6369`) is
  reverted.
- **Testing note:** the probe/replay scripts now run the server in a detached container
  (`--host 0.0.0.0`, log under `~/kvunify/logs`) and drive it from a plain-python client,
  so a sandbox can run the sequence over the published port; `kv-build-only.sh` rebuilds
  incrementally without ctest or the 0.8B model.

### Host run 7 (2026-11-29): the full agentic script passes on the fixed build

- Final binary (v1.8.4 + `kv_gen` keys): 7 forks, every answer exact (P1 = 19), no fork
  refusals, no CUDA errors, VRAM 21618-22143 MB. A/B on the ON arm: S1 5.39/5.65 s (cold
  prefill), S3 2.73/2.97 s (a branch resuming at the kept boundary).

### One slot (`--np 1`): the park was unreachable, and it kept too little (2026-11-29)

- **The production geometry is one slot.** `--np 1` with the whole 242144-token context in
  one slot is what the launcher runs, and it is also the shape where the feature matters
  most: one slot cannot fork (`free_slots >= 2` gates the fork in `scheduler.hpp`), so a
  side request — a subagent with its own system prompt — has nowhere to go, and the only
  thing that can preserve the main chat is the park.
- **Measured baseline** (`kv-probe-ablate.sh sub`: np=1, ctx 13312, park 8 x 8192 MiB,
  `--prompt-cache on`, drafter on; S1 then S2 = main's own next turn, then SUB = a
  subagent with a different system prompt, then S3 = main continuing): S1 5.67 s, S2
  0.16 s, SUB 2.57 s, **S3 5.97 s** — S3 is a full re-prefill of main's 10.4k tokens.
  The log showed one `prompt cache:` line (S2's `10301 of 10342`) and no `admit key`
  lines at all.
- **Cause 1 — two gates excluded one slot.** `park_init` returned early for `slots < 2`,
  so at np=1 `park_` was null and both `park_swap` and `park_out` returned immediately:
  nothing was ever stored or restored. And `pc_on` defaults to `slots > 1 || kv_cmp`, so
  at one slot the prompt cache itself was off unless `--prompt-cache on` was passed.
- **Cause 2 — the park only ever stored a boundary.** `kept_blob` keeps `pc_snap` (the
  start of the last message) or `pc_sys` (the end of the system message). A subagent with
  its own system prompt covers 0 tokens of the slot's state, so main was parked at a
  boundary and its last turn was lost even when the park did work.
- **Fix (`f758616`):** `park_init` accepts one slot; `kept_blob` became
  `kept_blob_at(pos, state, move)` so a blob can be taken at any position with the
  recurrent state there; new `park_live()` copies rows `[0, pc_seq.size())` plus the
  recurrent state at the live end (via `pc_copy_dir`) into the park; `park_swap` calls it
  whenever the incoming prompt covers less than the live conversation
  (`pc_seq.size() > own`), protecting the state it is about to take first, and leaves a
  conversation that fits entirely in `own` alone (its rows stay valid in place). The load
  now warns when `TQLLM_KV_SHARE=on` runs with the prompt cache off.
- **Verified on the host** (same `sub` probe, rebuilt): S1 6.78 s, S2 0.63 s, SUB 3.57 s,
  **S3 0.33 s** and the right answer (96). The restore is a ~830 MB host->device copy plus
  the ~100-token prefill, so ~0.2-0.3 s is the floor at this size. SUB stays cold, as it
  must: it shares no system prompt, so it genuinely has nothing to reuse.
- **Sizing:** `--prompt-park-mb` must exceed one whole conversation (the park's spaces are
  sized for `context / 2` and allocated per use; at tq3 a conversation costs roughly
  20 KB/token, so 242k tokens is ~4.8 GB). The launcher uses 16384.
- **np = 3 regression on the same build** (`base` probe: 3 slots x 13312, park 4096,
  drafter on): S1 6.75 s (cold), S3 3.54 s (the divergent branch, resumed at `pc_sys`),
  S4 0.66 s (the parent's continuation, its pages intact), S6-side 0.27 s, P0 62,
  **P1 19** — the fork path still reads the right KV, so the wider `park_swap` did not
  disturb it. `/admin/slots` reporting `allocated 3, slots 3` is how to tell this server
  from the one-slot probe: `/health`'s `context` is per slot (39936 / 3 = 13312, the
  probe's total), which is easy to misread.
- **Open follow-up:** at np >= 2 `park_swap` still parks only boundary states for a
  divergent request that a fork does not take — the fork covers the common case, so it
  is a smaller win, not a bug.

### Shipping it: the launch scripts are in the repo (2026-11-29)

- The host-side one-offs (`kv-build-only.sh`, `tqllm-kvshare.sh`, both living under
  `$HOME` on the test box) are now `tools/launch/build-server.sh` and
  `tools/launch/run-server.sh`, so a plain clone is enough: build, then serve. Both derive
  the repo root from their own path, so the checkout can sit anywhere.
- The build mounts the checkout **read-only** at `/src` and only the binary directory
  writable at `/src/build` (a build cannot modify the sources), takes the CUDA arch from the
  GPU, installs only what the devel image lacks, and reconfigures instead of failing when
  the build dir was configured for another source path. `label=disable` keeps an SELinux
  host from relabelling the checkout.
- The run script mounts only the binary's directory and the model dir, and keeps the
  production line verbatim (model, drafter, template, sampling) with `--kv-store paged`,
  `TQLLM_KV_SHARE=on`, the park and `--prompt-cache on`; `NP=1` / 242144 tokens by default,
  which is the geometry the one-slot park fix exists for.

### The one-slot park saved a stale recurrent state (2026-11-29)

Bug hunt write-up: `docs/dev/bug-hunt-park-live-state.md`.

- **Reported:** a chat's second turn answers wrongly after a side request (title generation,
  subagent) has taken the one slot. Fluent but off-topic, not mojibake.
- **Repro (live server, np=1, paged, tq3, drafter):** turn 1 `reuse=0/1256 out=7`; a side
  request with its own system prompt displaces the slot; turn 2 `reuse=1263/1291 out=35`
  and *"I'm sorry, but I'm unable to provide a direct answer…"*. Control without the side
  request: `reuse=1263/1291 out=7`, `const b = 2;`. Same reuse, so the rows are right and
  only the saved state is wrong.
- **Cause:** `defer` (tree verify, cc >= 10) folds the commit replay into the *next*
  verify. At a request's end the conv / gated-delta state is therefore one verify step
  behind the KV rows; `dflash_finish` does not flush. `park_live` copied that state
  without flushing, so the parked blob had current rows next to a lagging recurrence. The
  lag is the last step's accepted path — the whole answer when the reply fits in one
  draft, which is why the 7-token reply collapsed and the 1200-token probes only differed.
  The non-park path is safe: the next request's first `verify_async` flushes before reading.
- **Fix:** `park_live` calls `flush_pending()` before `pc_copy_dir`. Surgical: the replay
  stays folded into the next verify except when a conversation is actually parked.
- **Not affected:** `park_out`, `share_kept`, `export_state` / `import_state` use the
  boundary states, which are saved during the prefill where every commit is whole.
- **Pending:** rebuild on the host and re-run `repro5` / `repro6`; expect turn 2 warm =
  `const b = 2;` at `reuse=1263/1291`.

### Post-fix measurement: the park resumes the right end (2026-11-29)

The rebuilt server answered the original repro correctly: turn 1 `reuse=0/1256 out=7`, a side request with its own
system prompt displaces the slot, turn 2 `reuse=1263/1291 out=7` = `const b = 2;`, and the control arm without the
side request gives the same. The pre-fix turn 2 was `out=35` with a refusal. The parked conversation now resumes at
its true end.

What still repeats: a 20-run loop of the same short prompt shows the park path at 14/20 correct vs the control's
20/20. The 6 failures are the fork's known repeat/stop bug, not the old refusal — the model says the answer and
then repeats it, and the monitor's request record shows the failing turns draft 21-141 tokens vs 7 for the clean
ones. The restored drafter state occasionally seeds that bug; it is a separate follow-up from the park-state fix.

Host note: the server's monitor reports an RTX 3090 (cc 8.6), so `defer` is off there and the `flush_pending()` line
is a no-op on that host; the pre-fix binary was simply older than the rebuild. The line is still the right fix for
the cc >= 10 host the deferred path belongs to.
