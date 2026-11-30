# KV-unified: branch-sharing KV cache for tqLLM

Status: investigation complete (2026-11-27; round 2 in §3.5). The implementation plan is §5. Sections marked
*open* remain open; everything else here is verified against the sources listed in §6.

## 1. The problem

A main chat and a subagent share a prompt prefix (the system prompt, history, task). Today tqLLM holds each
conversation's state in exactly one place — an active slot, a PromptPark host copy, or a peer box — and states
are **copied** between places. When the subagent's request takes the main chat's slot, the main chat's KV is
serialized to host memory (the park) and, when the chat comes back, re-imported (H2D copy) or fully
re-prefilled if the park evicted it. The prefix is computed again, in full, on the common path of the whole
feature: "subagent goes out, main chat comes back, no re-prefill".

What we want, matching llama.cpp's `--kv-unified` semantics:

- one KV buffer pool shared by all sequences (slots/conversations);
- a conversation that forks a branch **aliases** the pool pages it already computed instead of copying them;
- branches grow independently; a page frees only when **no conversation owns it any more**;
- eviction of one conversation must never destroy pages another conversation still references, so returning to
  the main chat reuses its prefix with zero re-prefill as long as the pool has room.

### 1.1 Decisions (agreed 2026-11-27)

1. **Branches fork only at finished turns.** A fork happens at a kept-turn boundary — a position where the
   engine already keeps the recurrent-state checkpoint (the same point the park flow saves). No in-turn
   snapshot mechanism in phase 1. A side request that arrives while a conversation is mid-turn forks from
   the last finished turn and re-prefills the in-progress suffix, or waits for the turn (§4.7). Checkpoints
   are exactly the kept-turn states the state store already holds.
2. **The cache RAM tier is a fixed, user-set budget.** No dynamic grabbing of free RAM: the tier-2 store gets
   an explicit byte budget (the state store's existing `byte_budget`), so memory use is predictable and does
   not compete with MoE models that need host RAM. Over budget → the park's existing rules (refuse, or evict
   in the order of decision 3).
3. **Eviction protects the active conversation.** Order when the pool needs room: retired/dead
   conversations first, then idle side conversations LRU, and an active conversation (in a slot, or with a
   queued request) is never evicted — its pages stay on the device, so returning to it never re-prefills.
   The shared-prefix refcount invariant already protects shared pages; this extends protection to the
   active conversation's private pages.
4. **Opt-in.** `KV_SHARE` flag, default off (§4.9); requires the paged/tiered policy.

## 2. What llama.cpp's `--kv-unified` actually is

### 2.1 It is a shared buffer pool, not a prefix tree

`--kv-unified` sets `cparams.kv_unified`, and the KV cache constructor does exactly one thing with it
(`src/llama-kv-cache.cpp:65-90`): `n_stream = unified ? 1 : n_seq_max`. The K/V tensors are
`[n_embd, kv_size, n_stream]`; without the flag each sequence gets its own stream (its own kv_size-sized
region), with the flag all sequences share one ring of cells. There is **no** global structure that knows which
prefixes exist or where they are. The branch-sharing semantics come entirely from the cell refcounting below.
A true global prefix tree is a separate layer people build on top (e.g. SGLang's RadixAttention is the
reference design for that; RadixForge ports it to llama.cpp's API). Upstream llama.cpp itself is prototyping
a paged KV cache (discussion #21961) with copy-on-write and prefix caching deferred to phase 2.

### 2.2 The cell model (`src/llama-kv-cells.h`)

The cache is a ring of cells, one per position slot. Each cell holds:

- its position (and 2D positions / token for M-RoPE / PLE);
- `std::bitset<LLAMA_MAX_SEQ> seq` — `LLAMA_MAX_SEQ = 256` (`src/llama-cparams.h:8`) — whose set bits are the
  sequences that own the cell. **The popcount of the bitset is the reference count.** A cell is free exactly
  when the bitset is empty.
- per-sequence position bookkeeping (`seq_pos_min/max`, `get_seq_cells` builds the attention cell list for a
  sequence).

Same position ⇒ same K/V for causal attention, so "sharing" means several sequences claim the same cell, not
that the data is copied.

### 2.3 The `seq_*` operations (`src/llama-kv-cache.cpp`)

- `seq_rm(seq, p0, p1)` (line 437): clears `seq`'s bit on the cells in `[p0, p1)`. A cell with one owner left
  is still occupied; it frees only when the last owner is removed. The stream's search `head` jumps to the
  first freed cell.
- `seq_cp(src, dst, p0, p1)` (line 494): **aliasing, not copying.** If both sequences are in the same stream
  (i.e. `--kv-unified`), it just sets `dst`'s bit on every cell of `src` in the range — metadata only, zero
  data movement. Cross-stream it has to copy whole buffer data (only supported for full buffers, done lazily
  in `update()` via `ggml_backend_tensor_copy`).
- `seq_keep(seq)` (line 586): for every cell `seq` owns, strip all other owners' bits (a branch is dropped,
  the shared prefix survives because the surviving sequence keeps its bit); cells not owned by `seq` are
  untouched.
- `seq_add` / `seq_div` (lines 613, 663): shift or scale positions of a sequence's own cells (K-shift chunk
  reuse in the server uses `seq_add`).
- `clear(data)` (line 424): resets every stream's cells; optional zero of the data.

### 2.4 Allocation and eviction invariants (`find_slot`, `apply_ubatch`)

- `find_slot` (line 935) places a ubatch's tokens only into cells that are **empty** (for full attention; the
  causal-overwrite path is disabled, SWA can overwrite masked single-owner cells).
- `apply_ubatch` (line 1134) `assert(cells.seq_count(idx) == 1)` before overwriting an occupied cell, and
  after overwriting purges that sequence's positions below the overwritten max to keep the invariant "all
  positions in `[pos_min, pos_max]` are present" (line 1197-1215, ref PR #13746 comment).
- Consequence: **a cell owned by more than one sequence can never be overwritten or evicted by any single
  sequence's allocation.** Eviction of a shared prefix happens only when every owner has dropped it
  (`seq_rm`) — e.g. the server's `try_clear_idle_slots` purging idle slots one by one under pressure
  (`tools/server/server-context.cpp:1886`), or `seq_keep` when a slot is reassigned. This is exactly the
  property "grows independently until a request sharing an older branch evicts it".
- `prepare` (line 785) does a dry-run of the whole batch with per-ubatch cell snapshots and rollback, so a
  multi-sequence batch is all-or-nothing.

### 2.5 How the server wires it (`tools/server/server-context.cpp` — note: the server moved from
`examples/server` to `tools/server` in current master)

- Slot ↔ sequence id 1:1 (`slot.id`). Slot re-admission on the same slot: `n_past = prompt.get_common_prefix(
  new_tokens)` (line ~4085), then `mem.seq_rm(slot.id, p0, -1)` drops only the tail beyond the shared prefix
  (line 4316) — the prefix cells stay, untouched, still owned by the slot's sequence.
- Parent/child shared prefix (`n_tokens_shared`): the parent slot processes the shared prefix, then for each
  child `copy_prompt_to(child)` (line 864) = `seq_rm(child.id, -1, -1); seq_cp(parent.id, child.id, -1, -1)` —
  the child's sequence **aliases** every cell of the parent's and continues from there with its own suffix.
  `copy_state_to` (line 871) does the same plus prompt/sampler state; used when a child continues a finished
  parent.
- `--cache-idle-slots` + `--cache-ram` (`cache_idle_slots`, line 1828): idle slots' state is serialized to a
  RAM prompt cache (`prompt_save`, line 351: `llama_state_seq_get_data_ext` over the slot's sequence — KV
  cells **and** recurrent state), and with `--kv-unified` the slot's cells are then freed
  (`prompt_clear` → `seq_rm(id, -1, -1)`, line 393). Without unified KV, freeing a slot's stream frees
  nothing reusable, so the RAM copy is published but the KV stays in VRAM (line 1689-1695).
- On task start `update_prompt_cache` (line 1851): save the slot's current prompt, then try `prompt_load`
  (line 384 → `server_prompt_cache::load`, `tools/server/server-slot-sched.cpp`): `find_better` matches the
  new tokens against the cached prompts' token lists (LRU), and the winner is restored with
  `llama_state_seq_set_data_ext` — a **data copy** of the serialized state into the slot's cells (the RAM
  entry is consumed, not aliased). Documented failure mode in code: "the restore can fail because idle slots
  still hold the cells it needs" — clear idle slots, retry once (line 1863-1873).
- `try_clear_idle_slots` (line 1886): pool pressure → purge one idle slot's cells; cells shared with active
  slots survive because of the refcount.
- `kv_unified` is force-enabled for classifier-free-guidance models (`common/common.cpp:1320`: doubles
  `n_seq_max`).

So llama.cpp runs a **two-tier** system: tier 1 = the shared device pool with metadata aliasing (cheap, as
long as the pool has room); tier 2 = a RAM prompt cache keyed by prompt tokens with serialized state (a data
copy on restore). The tiers interact only through the refcount: a page in tier 1 that every owner has dropped
becomes evictable; the RAM cache is the fallback after eviction.

### 2.6 Hybrid / recurrent models (Mamba, DeltaNet) — `src/llama-memory-recurrent.cpp`

`llama_memory_hybrid` splits memory into an attention part (the cell cache above) and a recurrent part
(`seq_cp` in `llama-memory-hybrid.cpp:155` calls both). The recurrent part keeps **one "tail" cell per
sequence holding the whole recurrent state**:

- `seq_cp` (line 305): the destination sequence's tail pointer is set to the **same cell** as the source's
  (`cell_src.seq_id.insert(seq_id_dst); tail_dst.tail = tail_src.tail`) — a fork of a hybrid model aliases
  the state cell too, metadata only.
- `seq_rm` (line 202): the state can't be partially erased; a partial rollback uses **bounded per-ubatch
  state snapshots** (`rs_idx`/`rs_max`, the snapshots of the last ubatch) and — key rule — a cell shared by
  more than one sequence **refuses** to roll back for only one of them (line 236-239, returns false; the
  caller must fork first). When a branch advances past the shared tail, its cell "moved out" gets its final
  state copied (copy-on-write, line ~694).
- `seq_keep` (line 342): clears every other sequence's tail; the shared state cell survives with the
  surviving sequence's bit.

The pattern for a hybrid fork is therefore: **alias the KV cells and the recurrent state cell at the fork
position; divergence is copy-on-write.** A full-state checkpoint at arbitrary fork positions is what the
state-serialize/restore path (`state_write`/`state_read`, line 846/927) provides.

### 2.7 Related work

- SGLang RadixAttention: global LRU prefix tree over paged blocks, the reference for tree-based reuse.
- llama.cpp paged KV prototype (discussion #21961): phase 1 paged layout, phase 2 CoW + prefix caching.
- RadixForge: radix tree on top of llama.cpp's seq_* API.

## 3. tqLLM today

### 3.1 `KvPool` / `KvStore` (`src/kv/kv_store.hpp`)

- `KvPool` owns device and host page arenas, one per tier, page id p starts at row `p * page`; `take(tier)` /
  `give(tier, page)` / `move(from, f, to, t)`. **Pages have no owner or refcount** — they are free or taken.
  A staged mode maps a device window onto shared staging granules ("one page (one slot) per pool").
- `KvStore` = one sequence: logical page i = positions `[i*page, (i+1)*page)` mapped to `tier_[i]` + pool
  page id `id_[i]`. Policies (`--kv-store`): `flat` (one page = the whole context — the layout the attention
  kernels read today), `paged` (fixed-size pages on demand), `tiered` (paged + oldest unpinned page offloads
  to host; `evict_candidate(keep)` picks the store's **own** oldest page — eviction is per-store, no
  cross-store visibility). `pin(positions)` keeps `[0, positions)` on the device.
- Two stores **never** point at the same pool page. That is the single missing primitive.

### 3.2 Conversation state outside slots (`src/kv/prompt_park.hpp`, `src/kv/conversation_state.hpp`)

- `PromptPark`: `spaces` host-memory slots, one per conversation, LRU with protect/retire; "a slot handed to
  another conversation parks its kept state (KV rows up to the kept position + the recurrent state at it)".
- `ConversationStateStore` (backend "local" = the park's rules; "peer" planned): `put`/`take`/`protect`/
  `release`/`retire`, byte budget, `for_each` gives "metadata of the states kept here, newest first (**the
  engine picks the best prefix match**)". `StateDirectory` records which box holds each conversation; the
  router prices fetch vs re-prefill.
- `StateBlob` (`src/core/state_blob.hpp`): opaque per-engine bytes = KV rows up to the kept position + the
  recurrent state at that position, serializable to file/socket.

### 3.3 Engine and scheduler

- `Engine` interface (`src/engine/engine.hpp`): `prefix_reuse(slot, tokens)` = longest prefix of the slot's
  **own previous** prompt; `share_kept(prompt)` parks the slot's kept state; `export_state(slot)` /
  `import_state(slot, blob)` / `export_state_for` / `adopt_state` move states between slots and the park;
  `kv_idle_step()` does TqCache compaction when idle.
- `Scheduler` (`tools/serve/scheduler.hpp`): admission picks the free slot with the longest `prefix_reuse`;
  the reassigned slot's state is parked (host copy) before the new conversation is admitted; `parked_text_`
  capped at 4× the slots. One conversation ↔ one state ↔ one home, at all times.

### 3.4 Why nothing is shared today

Sharing is impossible in the current shape, not just unimplemented: a `KvStore`'s pages are private, eviction
is per-store, and there is no operation that says "this branch's logical page i is the same physical page as
the parent's". The state model on top (park, directory) assumes a state has exactly one home, so the scheduler
must move (copy) it whenever the slot changes.

### 3.5 qwen35 in detail (round 2)

**One pool, one store per slot, flat only.**

- The engine creates a single `KvPool` for every slot (`qwen35_load.cpp:427-440`, `alloc_seq_state`):
  `KvPool(*kv_mem, g, nslots, 0)` — `nslots` device pages, **zero host-arena pages**. `--kv-host N` is not a
  host tier but a *split page*: `device_rows = context − N`, the page's tail physically in host memory through
  one reserved address range (`KvGeometry.device_rows`, `kv_store.hpp:45-59`).
- Each slot gets its own `KvStore` (`kv_seq = kvs->make(*kv_pool, context_)`, qwen35_load.cpp:506) and
  per-attention-layer `KvRef` views `key_cache`/`value_cache` (`qwen35_types.hpp:39` — "the store owns the
  memory") built from `kv_seq->base(layer, side)` — **contiguous base pointers** (qwen35_load.cpp:508-515).
- Non-flat policies are rejected at load: `--kv-store paged|tiered` throws "the attention kernels read flat KV
  only so far" (qwen35_load.cpp:431-432). Flash-Next keeps its own K/V buffers (rule-4 exception), and
  GLM-5.3-Flash hardcodes `kv_store_policy("flat")` for its latent cache (glm5next.cpp:680-681). **No
  production engine reads a paged `KvStore` today**: the paged/tiered policies exist with tests, unwired.
- Multi-slot state: the active slot's sequence state lives in the engine's members; the others are parked in
  `parked[s]` (`SeqState` with its own `kv_seq`, `key_cache`/`value_cache`, `conv_state`/`rec_state`, drafter
  caches, `pc_*`) and swapped in by `select_slot`/`swap_seq` (qwen35_engine.hpp:670-698). So per-slot stores on
  one pool already exist — the missing primitive is aliasing, not the pool.
- Recurrent state per slot: `nl × (conv_bytes() + rec_bytes())` — per linear layer `NSLOT` device buffers
  `((cfg.conv_k−1)·(2·lk+lv)·2` bytes each) plus one `rec_state` buffer (qwen35_load.cpp:508-515). Small next
  to the KV.

**The kept-state machinery (the fork boundary already exists).**

- Per slot: `pc_seq` (its prompt) and three kept positions, each with a host copy of the recurrent state at
  that position (`pc_host`, `pc_sys_host`, `pc_anchor_host`): `pc_snap` = the last message's start
  (`kept_state_msg`, prefill_chunk.hpp:45), `pc_sys` = the system message's end when it is ≥ `kSysKeep` = 4096
  (`kept_state_sys`:54), `pc_anchor` = the turn anchor — the start of the first message after the prompt's
  last user message, for chat templates that re-render from there on a new user turn (issue 82;
  `kept_state_turn`:65). `kTail` = 64: the snap stays at least 64 tokens before the prompt end
  (qwen35_engine.hpp:326-342). `kept_resume` (prefill_chunk.hpp:78) picks the longest-shared kept position at
  resume time; `kept_anchor_next` (87) maintains the anchor across turns. `pc_on` defaults on for multi-slot
  serving (engine.hpp:154).
- `pc_copy` (qwen35_forward.cpp:224) moves the current slot's recurrent state ↔ its host buffer, per linear
  layer (`conv_bytes() + rec_bytes()`). `pc_match` (238) picks the resume position for a new prompt and
  restores host→device.
- A kept state's `StateBlob` has **exactly two host parts** (import_state enforces the shape, :2073-2075):
  part 0 `KvRows` = D2H of the snap rows, concatenated per attention layer (key row block + value row block
  each); part 1 `Recurrent` = the conv + rec bytes of all linear layers at the snap position (pc_copy's
  layout). `state_layout` (:1904) — model file size, TP rank, layer range, KV geometry, drafter, recurrent
  sizes, LoRA scales — is the compatibility key checked on import.
- The operations (qwen35_forward.cpp): `kept_blob` :1925 (D2H of the KV part + a host copy of the state part,
  or a move), `restore_kept` :1967 (H2D of the KV + drafter rows; the state part lands in `pc_host` — the
  slot's device buffers are then filled by the next `pc_copy(false)`), `park_out` :1994, `park_swap` :2011
  (slot reassignment: the slot keeps its own state if it shares more of the new prompt, else parks its own
  and restores the better parked one), `share_kept` :2038 (lending: a **copy** of the kept state under a fresh
  conv id, retired = first to be dropped; tracked in `shared_convs_`), `export_state`/`import_state`
  :2059/:2065, `export_state_for` :2086 (cross-box).
- Park construction (:1878-1885): `make_state_store("local", StateStoreOptions{n})` — **spaces only;
  `byte_budget` stays 0** (the field exists, conversation_state.hpp:75-80, unwired). `--prompt-park N`
  (options.cpp:138): 0 off, N spaces, < 0 auto = min(host RAM/4, 16 GB) per a per-conversation estimate,
  capped at 4× the slots.
- TqCache compaction: `--kv-compact R` (qwen35_engine.hpp:315-319; kRing = 256, kCmpBlock = 8192,
  kCmpWindow = 16384), **single-slot only** (qwen35_load.cpp:458, needs tq3 or tcq3/tcq2 KV), and it
  **rewrites old KV rows in place** with stand-in rows → violates "a shared page is immutable". Phase 1
  decision: the two options are mutually exclusive (load-time error naming both); skipping shared pages is the
  later optimization.

**Sizing and scheduling.**

- Fit (`src/backends/cuda/load_fitted.cpp`): a multi-pass load loop that trades context, KV host tail,
  embeddings and LM head placement against the memory margin. `kv_token_bytes()` = nslots × attn_layers ×
  (key row + value row) (engine.hpp:196) drives `fit_place` / `fit_host_return` / the give-back steps
  (load_fitted.cpp:165, :187, :267). It sizes for **exactly nslots** of resident KV; under sharing the pool
  holds more conversations than slots (resident-parked conversations keep their pages), so fit must grow with
  that (§4.11, plan Phase 4).
- Scheduler (`tools/serve/scheduler.hpp`): admission (:283-305) — first come, first served; a request takes
  the free slot with the longest `prefix_reuse`, else the least recently used; the old slot's text goes to
  `parked_text_` (capped at 4× the slots); :297 "its K/V is about to be overwritten". Lending:
  `share_source`/`share_kept` at :321-326, gated on `kShareGain` = 4096 tokens of prefix gain
  (admission.hpp:20). OOM → requeue at the front (:346-353).
- Flags (`config/flags.yaml`): entries are `name` / `kind` (user | debug | retired) / `default` / `doc`,
  generated into `docs/FLAGS.md` and `src/core/flags_gen.hpp` by `tools/gen_flags.py`; ctest `flags_registry`
  checks both. **The file has no owner/expiry fields** — AGENTS.md rule 9 mentions them, a discrepancy to flag
  to the maintainers; the plan follows the file's actual format.
- Tests/CMake registration points (rule 10): `test-kv-store` (CMakeLists.txt:1056), `test-prompt-park` (:108),
  `test-conversation-state` (:111), `test-state-roundtrip` (:384, `SKIP_RETURN_CODE 77`).
- The paged page size is a compile-time constant `kPage` = 256 (kv_store.cpp:383; flat = the whole context,
  :379). Benchmarking page sizes for sharing requires making it configurable first.

## 4. Port design

### 4.1 The shape

Keep the pool, add refcounting and one structural operation:

- **Sharing granularity = page** (the policy's fixed position block). With the paged/tiered policy, logical
  page i *is* the position range `[i*page, (i+1)*page)` in every store, so "same position ⇒ same data" holds
  structurally: aliasing a branch's logical page i onto the parent's pool page needs **no per-position
  bitset** (llama.cpp needs its `bitset<256>` because cell indices are storage addresses decoupled from
  positions; here position and page index are the same identity).
- **The flat policy cannot share** (one page spans the whole context; a branch diverges inside it). Forking
  under `flat` keeps today's copy semantics. Sharing therefore requires `--kv-store paged|tiered`. Reality
  check (§3.5): qwen35 *throws* on non-flat policies today — its attention kernels read the flat `base()`
  pointer only — and no production engine reads a paged `KvStore` yet, so on qwen35 sharing additionally
  requires the paged-read kernel work (plan Phase 1).
- The attention layout is unchanged: a branch reads the shared pages through the same `device_table`/`row`
  path; nothing in the kernels changes. The tree of "who references which page" is bookkeeping for
  reuse/eviction only — the same split llama.cpp makes between the cell bitset (refcount) and any prefix
  index (out of scope for `--kv-unified`).

### 4.2 Refcounted pages in `KvPool`

Add to `KvPool` (per tier arena):

- `int32_t alias(int32_t page)` → increments the owner count; `int32_t ref(int32_t page) const`;
- `give(tier, page)` becomes a no-op-assert unless the count drops to 0 (the last `give`/`unref` frees);
- invariant: **a page with count > 1 is immutable** — no one writes it. Append-only KV means writers only
  touch pages beyond their own reserved tail, which are always private (count 1). The invariant is thus
  maintained by construction in the normal path; the exceptions are handled by CoW (§4.4).

`KvStore` gains:

- `void fork_from(KvStore & parent, int64_t pos)`: alias logical pages `[0, pos/page)` onto the parent's
  pool page ids (incrementing their counts), then copy the partial page holding `pos` into a private page so
  the branch can continue at `pos` with its own tail (one page-sized copy per fork), and reserve from there.
  Positions beyond `pos` in the shared pages are the parent's; the branch's store marks its reserved end at
  `pos` so attention never reads them.
- `void drop_shared()` / normal destruction: `unref` every aliased page, `give` the private ones.

### 4.3 What a fork costs and returns

Fork at position `pos` of conversation A → branch B:

- device pages `[0, pos/page)`: **zero bytes copied**, counts go 1 → 2;
- one partial page copied (≤ `page` positions);
- the recurrent state at `pos`: see §4.6;
- B's attention over `[0, pos)` is bit-identical to A's (same rows), so greedy outputs agree on any shared
  continuation — this is the testable property.

### 4.4 Rewriting shared pages (CoW)

The only paths that could write a page with count > 1:

1. **Prefix divergence of a branch** (the conversation edits history, re-prefills from a shorter point): the
   branch drops ownership of pages from the new divergence point on (`truncate`-style `unref`) and re-prefills
   into private pages — the parent's copies stay valid for the parent. No CoW needed if the divergence point
   is the shared prefix itself; when the new prompt reuses only part of the shared range, the branch's
   re-prefill lands in fresh private pages, again no overwriting shared pages.
2. **Tiered offload of a shared page** — skipped while count > 1 (§4.5).
3. **Speculative rollback** (`truncate`): only pages that start at or past the rollback point, which are
   private to the store.

So the design rule (mirroring llama.cpp's `assert(seq_count == 1)` before overwrite): **a page is writable
iff count == 1; a writer that finds count > 1 clones the page first.** In practice the clone path should
never fire in phase 1; if it does, that is a bug to surface, and cloning is the defined recovery.

### 4.5 Eviction

- `KvStore::evict_candidate(keep)` (tiered) skips pages with count > 1 and, for a protected (active) store,
  skips offload entirely (decision 3, §1.1). Shared pages are therefore device-resident while shared —
  acceptable in phase 1: shared prefixes are by definition the hottest data, and the pool is sized by the
  existing memory fit (the server already fits KV to free memory and prints what it chose). Copy-on-evict
  (clone for the evicting store) is a documented follow-up optimization.
- Whole-conversation pressure: when the pool cannot take a new branch's private pages, the scheduler drops a
  victim conversation — retired first, then idle LRU, never an active conversation (decision 3, §1.1; the
  PromptPark's existing `victim(keep)` + `protect(conv)` rule, applied to the pool tier too), preferring
  victims whose pages are all private. Dropping unrefs the store's pages; pages still shared with survivors
  keep living with count 1. This is llama.cpp's `try_clear_idle_slots` with the refcount making it safe.
- `pin(positions)` semantics unchanged; pinning applies per-store to the positions it covers.

### 4.6 Recurrent state at the fork (Qwen3.8-27B is Gated DeltaNet + gated attention)

The attention KV shares per §4.2; the DeltaNet recurrent state per sequence lives in the engine, not the
pool. Forking needs the state **at the fork position**, and tqLLM already has the primitive: the same
`StateBlob` the park uses is exactly "KV rows up to the kept position + the recurrent state at it", exposed
via `Engine::export_state`/`share_kept`. The port:

- `Engine::fork_state(parent_slot, branch_slot, pos)` (default: "not supported"): **no blob, no KV copy at
  all** (confirmed against the qwen35 machinery, §3.5). The state buffers are per-slot (each slot's
  `conv_state`/`rec_state` are its own device buffers), and the recurrent state at every kept position
  already exists as a host buffer (`pc_host` / `pc_sys_host` / `pc_anchor_host`), so the fork is:
  1. the branch store `fork_from`'s the parent's store at `pos` — KV aliased, one partial page copied (§4.2);
  2. the parent's recurrent host buffer at `pos` (whichever kept buffer holds it) is copied host→device into
     the branch slot's `conv_state`/`rec_state` — the mirror of `pc_copy(false)` (qwen35_forward.cpp:224),
     re-aimed at the branch slot;
  3. the branch's `pc_seq`/`pc_snap` are set from the parent's so its next turn parks correctly, and the
     branch takes a copy of the recurrent state for its own park (`pc_copy(true)`).
  Cost: one partial page (≤ `kPage` = 256 positions) + a few MB of recurrent H2D + metadata. The park's
  `kept_blob` D2H of the KV part is deliberately *not* used (it exists for the copy-to-host flow).
- Fork positions are the kept-turn boundaries (decision 1, §1.1) — exactly the positions with host state
  copies; in-turn fork points are deferred with a bounded-snapshot mechanism (llama.cpp's recurrent-cache
  pattern, §2.6). `pos` is one of `pc_snap` / `pc_anchor` / `pc_sys`; `fork_state` validates and names the
  mismatch.
- Memory: each branch doubles the recurrent state buffers (small vs KV). Concurrency is capped by slot count
  as today; the pool can hold more conversations' KV than slots (parked/sharing conversations need no slot
  while their KV is pool-resident).

### 4.7 Scheduler and admission

- `prefix_reuse` today matches against the slot's own previous prompt. With sharing, the reuse candidate for
  a conversation is the longest prefix present **anywhere in the pool** — i.e. among all conversations that
  still own pages, plus the state-store metadata (`ConversationStateStore::for_each`, "the engine picks the
  best prefix match"). The scheduler already has the conversation id in the request; admission compares
  against the pool-resident conversations' prefix metadata (token hashes per page, recorded at write time —
  a `std::vector` of per-page hashes per conversation, O(pages) memory).
- Slot reassignment no longer parks the old conversation as a prerequisite: the parent keeps its pool pages
  in place; the park copy is taken only if the pages will actually be evicted (pressure) or the conversation
  leaves this box. This inverts the current flow (park-on-reassign) and is the core of the win.
- A conversation with pool-resident KV and no slot is "resident-parked" — cheaper than a PromptPark host
  copy (no H2D on return, no host bytes while resident). PromptPark spaces are then only needed when KV
  cannot stay in the pool.
- A side request that arrives while its conversation is mid-turn (decision 1, §1.1) forks from the last
  kept-turn boundary and re-prefills the in-progress suffix, or defers until the turn finishes — the cheaper
  of the two, a trivial scheduler measurement.

### 4.8 Tiering: pool = tier 1, park = tier 2

Directly mirrors llama.cpp's two tiers (§2.5):

1. **Tier 1 (device pool, refcounted pages, structural aliasing)** — reuse is free.
2. **Tier 2 (host: PromptPark / ConversationStateStore)** — entered only on eviction or departure; restore
   is a data copy (the existing `import_state`), consuming or sharing the host copy as the backend decides.
   With sharing, a host copy may outlive the pool pages and vice versa; the directory's owner rules already
   handle "which box" — sharing is box-local (the device pool is not shared across boxes in phase 1).

### 4.9 Configuration and flags (rule 9: every flag in `config/flags.yaml`)

- `TQLLM_KV_SHARE` (`on|off`, default `off` in phase 1): enables refcounted aliasing. Registered in
  `config/flags.yaml` in the file's actual format (`name` / `kind: user` / `default` / `doc` — the file has
  no owner/expiry fields although AGENTS.md rule 9 mentions them; follow the file, flag the discrepancy to
  the maintainers). Load-time validation: requires `--kv-store paged|tiered` (error on `flat`, as sharing is
  a no-op there) and rejects `--kv-compact` (naming both options in the error, §4.11).
- Page size for sharing follows the existing policy sizing (the paged policy's fixed `kPage` = 256,
  kv_store.cpp:383 — a compile-time constant, so it must first become configurable); a fork copies at most
  one page, so smaller pages fork cheaper but share coarser — *open*: benchmark 16/64/256 positions for the
  27B model.
- Cache RAM budget: a server option fixing the tier-2 byte budget — the field
  (`StateStoreOptions::byte_budget`, conversation_state.hpp:78) exists but is **unwired** (qwen35 builds the
  park with spaces only, qwen35_forward.cpp:1878; `--prompt-park N`, options.cpp:138, sets the space count,
  < 0 auto). The option wires `byte_budget` (decision 2, §1.1: user-set, no dynamic sizing); the park's
  existing over-budget rules then apply (refuse, or evict in the order of decision 3).

### 4.10 Tests (rule 10: ctest names don't change; new tests next to the closest existing one)

- `tests/kv_pool.cpp` (new, next to the existing `src/kv` tests): alias/unref invariants — a shared page
  cannot be given while count > 0, `fork_from` page-id equality, `evict_candidate` skips shared pages,
  fork-then-diverge leaves the parent's pages untouched.
- Model test (qwen35): fork a branch at a kept position; parent and branch greedy outputs identical on the
  shared prefix and correct on their own tails (CPU reference vs CUDA, per the architecture checklist);
  recurrent state at the fork equals the linear-run state at that position.
- Serve smoke (the feature test): main chat in slot 0, branch admitted in slot 1 forking from it; main chat
  returns to slot 0 — assert zero re-prefilled positions for the shared prefix (a counter on
  `prefix_reuse`-via-pool) and the branch's KV page counts unchanged by the main chat's admission.
- Layering: everything above `src/kv` / engine interface; nothing new in `tools/` beyond admission wiring;
  `tests/test_layering.py` stays green.

### 4.11 Risks and open questions

- **Staged mode** (`KvGeometry::staged`): "one page (one slot) per pool" with per-slot staging windows —
  staged is already single-slot only (`nslots == 1`, qwen35_load.cpp:458), so it cannot meet sharing's two
  stores at once: excluded by construction, no extra check needed.
- **TqCache compaction** (`--kv-compact`): rewrites old KV rows in place with stand-in rows (engine.hpp:
  315-319) — a shared page must never be rewritten. Phase 1: the options are mutually exclusive (load-time
  error naming both, §4.9); skipping shared pages in the compactor is the later optimization.
- **Fork position** (decided, §1.1; confirmed, §4.6): kept-turn boundaries in phase 1 — exactly the
  positions with recurrent-state host copies — so the fork reuses the park's machinery at a fraction of its
  cost (no KV D2H); in-turn forks deferred with the bounded-snapshot mechanism.
- **Pool sizing under sharing**: resident-parked conversations hold pages without a slot, so the fit code
  (context/KV auto-fit in the serve path) must size for N conversations, not N slots. The server prints what
  it chose — extend that output with the sharing headroom.
- **Flat default**: until `paged|tiered` is the default serving config, the feature is opt-in; switching the
  default is a separate step after the paged-read kernels land (plan Phase 1) and their decode cost vs flat
  is measured. (The only in-repo paged-KV reader today is Flash-Next, which keeps its own K/V buffers and is
  a rule-4 exception — a reference pattern, not a drop-in.)
- **GLM-5.3-Flash / MiniMax-M3.1** (MLA latent, `value_row = 0`; experts in RAM): the pool is per
  attention-KV; sharing applies to the K/V pages only, expert caches are untouched — expected to work
  unchanged, but the MLA latent page identity (one row per position) needs the same page-level check.
- **DFlash drafter caches** are not stored in the pool (kv_store.hpp header comment) — no interaction.
- **Cross-box**: out of scope; the directory's fetch-vs-reprefill pricing already handles the peer case.

## 5. Implementation plan

Prerequisite chain: **paged qwen35 attention (Phase 1) is the critical path**. The pool work (Phase 0) is
model-agnostic and fully testable without a GPU; Phases 2–3 can proceed in parallel once 1 lands; Phase 4
ships with 3. Every phase keeps the server working (feature off) — nothing here changes flat-path behaviour.

### Phase 0 — refcounted pages and `fork_from` in `src/kv` (model-agnostic)

Files: `src/kv/kv_store.hpp`, `src/kv/kv_store.cpp`; new test next to `tests/kv_store.cpp`, registered in
`CMakeLists.txt` beside `test-kv-store` (:1056). No layering change (stays in `src/kv`).

- `KvPool`, per arena: an owner count per page id (a `uint16_t` vector parallel to the free list):
  `int32_t ref(int32_t page) const` (0: free), `void alias(int32_t page)`, `void unref(int32_t page)` (frees
  only at 0; `give` becomes `unref`). `take` asserts the page is unowned. Bookkeeping only — no kernel or
  layout change, so the flat path is untouched.
- `KvStore`: `void fork_from(KvStore & parent, int64_t pos)` — for logical pages of `[0, pos)`: adopt the
  parent's `tier_[i]`/`id_[i]` and `alias()` the pool page; for the partial page holding `pos`: take a fresh
  private page and copy positions `[page_start, pos)` (all layers and sides, via `KvPool::move`-style copies)
  so the branch can continue at `pos`. The store remembers which pages are aliased so its destructor
  `unref`s exactly those and `give`s only its private ones. `fork_from` on a flat store throws (one page
  spans the context — sharing requires paged/tiered, already a config requirement).
- Eviction: `evict_candidate(keep)` skips pages the pool reports shared (`ref > 1`); add a `protected` flag
  to the store — a protected store offloads nothing (decision 3, §1.1; the engine sets it while the
  conversation is in a slot or queued).
- Tests (CPU, byte-budget `KvMemory`): alias/unref accounting incl. destructor order; fork page identity
  (`row(layer, side, pos)` equal in parent and branch for shared positions); the partial-page copy leaves the
  parent's pages byte-identical; `evict_candidate` skips shared pages; a protected store offloads nothing;
  fork on flat throws.

### Phase 1 — paged KV reads in qwen35 attention (the enabler; largest chunk)

Files: `src/models/qwen/qwen35/qwen35_load.cpp` (lift the flat-only throw for paged/tiered), the attention
includes (`attention_fab.inc` BF16 prefill, `attention_fap.inc` compressed prefill, `attention_ctv.inc`
verify, `attention_qsa.inc`), `qwen35_engine.hpp` (`KvRef` gains a store pointer or the per-layer page
pointer table for paged stores).

- The kernels today read one contiguous `base()` pointer per layer (qwen35_load.cpp:508-515). Paged stores
  need per-layer, per-page device addresses: build a device table (page → device pointer, per layer and side)
  on the device and have the query tiles walk the store's `tier_`/`dev_table_`; pages off the device go
  through the tiered restore path (`KvStore::restore` already exists). Flash-Next's `device_table`/tier read
  path (qwen4exp) is the in-repo reference implementation of this pattern.
- Keep the flat `base()` path unchanged (zero regression); the paged path is selected by the store's policy.
- Correctness gates: the architecture checklist's CUDA-greedy-identical-to-CPU-reference, **plus a
  paged-vs-flat identity test** (same prompt, both policies, identical tokens) — registered next to the
  existing qwen35 tests in `CMakeLists.txt`.
- Until this lands, KV share cannot be enabled on qwen35 (the Phase-0 pool is ready and unit-tested either
  way).

### Phase 2 — fork at the kept-turn boundary (engine)

Files: `src/engine/engine.hpp` (new virtual `fork_state(int parent_slot, int branch_slot, uint32_t pos)`
with a default "not supported"), `src/engine/model.cpp` (forward), `src/models/qwen/qwen35/qwen35_forward.cpp`
(the implementation, reusing the `pc_copy` machinery).

- qwen35 implementation (§4.6, confirmed): validate `pos` against the parent's kept positions
  (`pc_snap`/`pc_anchor`/`pc_sys`) and that the matching host buffer exists; `fork_from` the stores; copy the
  parent's recurrent host buffer at `pos` host→device into the branch slot's `conv_state`/`rec_state`
  (mirror of `pc_copy(false)`, qwen35_forward.cpp:224); set the branch's `pc_seq`/`pc_snap` and take the
  branch's own host copy (`pc_copy(true)`); protect the parent's store.
- The branch slot's prefill then resumes at `pos` through the existing `pc_match`/resume path and computes
  only its own suffix.
- Model test: fork at a kept position; parent and branch greedy outputs identical on the shared prefix and
  correct on their tails (CPU reference vs CUDA); the branch's recurrent state at `pos` equals the
  linear-run state at that position; the parent's pages are byte-identical and its pool footprint unchanged
  by the fork.

### Phase 3 — scheduler: fork instead of copy

Files: `tools/serve/scheduler.hpp` (admission, :283-305), `tools/serve/admission.hpp` (`share_source`,
`kShareGain` :20), conversation metadata in the serve layer (per-conversation per-page token hashes recorded
at write time, O(pages) memory).

- Admission for a conversation whose parent conversation is still pool-resident (its pages referenced):
  admit the branch into a free slot, `fork_state` from the parent's slot at the longest shared kept
  position, prefill only the suffix. The parent is never evicted (active or protected — decision 3).
- `share_kept`/`share_source` lending (the RAM-copy path) stays as the fallback: no free slot to fork into,
  or the parent's pages were already evicted. The tier-2 restore (data copy) is unchanged.
- Slot reassignment of a conversation whose KV is pool-resident: no park, no H2D — the core of the win
  (§4.7). The park copy is taken only on eviction or box departure.
- Mid-turn side requests (decision 1): defer until the turn finishes (the scheduler's existing requeue
  mechanism, scheduler.hpp:346-353) — implement first, measure the fork-from-last-kept-boundary-and-reprefill
  variant later.
- Eviction pressure in the pool: drop a victim conversation — retired first, then idle LRU, never protected
  (decision 3; the PromptPark's `victim(keep)`/`protect(conv)` rule applied to the pool tier).

### Phase 4 — configuration, sizing, rollout

- Flags (`config/flags.yaml`, file format, §4.9): `TQLLM_KV_SHARE` (kind `user`, default `off`); load-time
  validation requires `--kv-store paged|tiered`, rejects `--kv-compact` and staged (naming the options in
  the error). `docs/FLAGS.md` + `src/core/flags_gen.hpp` regenerate; ctest `flags_registry` passes.
- Server option wiring the tier-2 byte budget: `StateStoreOptions::byte_budget` (decision 2; the field
  exists, unwired — §4.9).
- Fit: extend `load_fitted.cpp`'s printed fit with the pool headroom (free device pages → how many
  additional resident conversations the pool holds beyond the slots). Sizing the pool for an expected
  resident count is a follow-up once the headroom numbers exist (*open*: option shape).
- Rollout: default off everywhere; enable on a test box with paged KV; the feature test is the serve smoke
  below; watch decode throughput on the paged path (Phase 1), fork latency, and pool fragmentation over
  long-running serving.

### Test plan (rule 10: no existing ctest names change; new names beside their kin)

| ctest (new) | Phase | What it proves |
|---|---|---|
| `kv_store_share` (CPU, next to `kv_store`) | 0 | alias/unref invariants, fork identity, eviction skips shared, protected store, flat throws |
| `qwen35_paged` | 1 | paged-vs-flat token identity + CPU reference |
| `qwen35_fork` | 2 | shared-prefix identity, parent untouched, recurrent state at the fork |
| `serve_kv_share` | 3 | main chat slot 0 + branch slot 1: main chat returns with zero re-prefilled shared positions (counter), branch pages unchanged; after pressure-evicting an idle conversation, restore comes from the park (tier 2) |

Layering: every change stays inside its existing layer (`src/kv`, engine interface, model, serve wiring);
`tests/test_layering.py` stays green with no allowlist additions.

### Order

1. Phase 0 (pool refcount + `fork_from` + tests) — self-contained, no GPU needed.
2. Phase 1 (paged qwen35 attention) — critical path, kernel work.
3. Phases 2 + 3 (engine fork + scheduler) — in parallel once 1 lands.
4. Phase 4 (flags, budget, fit, rollout) — ships with 3.

### Test environment verification (2026-11-27, sandbox)

The plan's serve smoke test runs on the host GPU, which the sandbox cannot reach. Everything that
does not need a GPU was verified here before any code change.

**Test model: `ggml-org/Qwen3.5-0.8B-GGUF` → `Qwen3.5-0.8B-Q8_0.gguf`** (833,590,240 bytes, sha256
`49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30`). Why this one:

- Dense 0.8B Q8_0: tensor payload 822.6 MB (140 F32 + 159 Q8_0 tensors; the file's remaining ~11 MB
  is header + tensor table). The splitter adds an `output.weight` copy of the tied embedding
  (+270 MB, see the tied-head fix below), so the loaded weights are ≈ 1.09 GB; with a 32k bf16 KV
  tail (≈ 384 MB: 6 full-attention layers of 2 KV heads × 256 dim,
  `full_attention_interval = 4` of 25 blocks) the ideal total is ≈ 1.5 GB + CUDA context — at the
  top of the host's ~1.5–1.8 GB spare budget even with `--embed-host on --head-host on`, so the fit
  may downgrade the KV format (the first run chose q4/tcq2) or push the KV tail to RAM.
- Hybrid GDN (`qwen35.attention.recurrent_layers`), the recurrent-state path the fork design must
  handle (§4.6) — a pure-attention model would not exercise it.
- `nextn_predict_layers = 1` (an MTP head) is present in the file but inert: the engine ignores it
  without `--mtp`, which is out of scope.
- `Ternary-Bonsai-2-4B` was considered first and rejected on tensor types: all three base variants
  use private types (`PQ2_0` = 201 tensors of type 142, `PTQ1_0` = 143, `Q2_0` = 42, plus 225 F32
  tensors each). tqllm's id-42 is the ISTA-DASLab GSQ-RCO dialect only (`GsqRco`), not the Bonsai
  codec — the file would not load.

**GGUF format finding (supersedes any "old vs new layout" worry).** Current upstream GGUF v3
(`ggml/include/gguf.h` on master) uses u64 length-prefixed strings without null terminators,
`u32 ndims` + `i64 dims` per tensor, and no `n_tensors/n_shards` pair after the KV block. tqllm's
reader (`gguf_open_shard` in `src/core/gguf.cpp`: `str()` reads a u64 length, `u32 ndims`, no shard
pair) and the Python tools (`gguf_truncate.py`, `gguf_add.py`) already implement exactly this
layout. Every Qwen3.5 GGUF probed on Hugging Face (~20 repos: ggml-org, unsloth, bartowski,
lmstudio-community, hand quants) is in this format, so no format work is needed for any of them;
Bonsai's blockage is the private tensor types alone.

**Baseline build (pre-change, unmodified repo, commit `98cb0e9`).** The sandbox has no root and no
GPU: a user-space toolchain (gcc/g++-14 14.2.0, binutils 2.44, libc6-dev, libc++, OpenMP, cmake
3.31.6, ninja 1.12.1 in `~/toolchain`; link note — the extracted `libc.so`/`libm.so` linker
scripts had to be re-pointed at the prefix) configures and builds with
`-DTQLLM_CUDA=OFF -DCMAKE_BUILD_TYPE=Release`. Result: all 390/390 targets, no warnings of
concern.

**Baseline CPU test suite: 102/103 pass.** The single failure, `public_tree`, is by design: it
flags untracked top-level entries and files over 5 MB, i.e. this very design doc plus the 794 MB
model file staged at the repo root for validation. It clears when those leave the tree. (Five
converter/quant tests need Python `numpy`, absent from the sandbox's Python 3.13; with numpy on
the path they pass. No test failure involves any code path this port touches.)

**Model validated against the real reader, twice:**

- `tqtokenize --tokenizer Qwen3.5-0.8B-Q8_0.gguf --text "Say hello."` → `44240 23066 13` (built
  tool; proves the GGUF tokenizer path on a real qwen35 file).
- A 25-line program linking `libtqllm.a` and calling `gguf_open()` (the same function the engine
  loader uses) opens the file: `arch=qwen35 tensors=299 kv=45`, types F32=140 + Q8_0=159 (no
  unsupported type), `token_embd.weight` ne `[1024, 248320]`, `block_count=25`,
  `head_count_kv=2` — identical to an independent Python parse of the current layout.

**Fused GDN tensors — the first host run failed on them, fixed by a splitter.** The engine's
loader (`qwen35_load.cpp`) reads `attn_qkv` / `attn_gate` / `ssm_beta` / `ssm_alpha` as separate
tensors and threw `missing GGUF tensor: blk.0.attn_qkv.weight`; this GGUF ships the fused
`blk.L.attn_qkv_gate.weight` `[H, 8192]` and `blk.L.ssm_beta_alpha.weight` `[H, 32]` on its 18 GDN
layers (the 7 full-attention layers use separate `attn_q/k/v`, which the loader already handles).
The fused names are standard llama.cpp tensor types (`LLM_TENSOR_ATTN_QKV_GATE`,
`LLM_TENSOR_SSM_BETA_ALPHA_CAT`); the authoritative column layout is llama.cpp's
`src/models/qwen35.cpp`: `attn_qkv_gate = [attn_qkv (2·key_dim + value_dim) | attn_gate
(value_dim)]`, `ssm_beta_alpha = [ssm_beta (n_v_heads) | ssm_alpha (n_v_heads)]`, with
`key_dim = ssm.group_count·ssm.state_size = 16·128 = 2048`, `value_dim = ssm.time_step_rank·
(ssm.inner_size/ssm.time_step_rank) = 16·128 = 2048`, `n_v_heads = ssm.time_step_rank = 16` — all
derived from the file's `qwen35.ssm.*` metadata, and matching the engine's `qkvd = 6144`,
`lv = 2048`, `vh = 16` and its `ssm_conv1d` shape `(4, 6144)`.

**Type numbering: tqllm uses its own sparse GGML enum, not upstream ggml's.** `src/core/gguf.hpp`
declares `GGML_Q8_0 = 8` (upstream ggml: 6) and `GGML_BF16 = 30`, and `gguf.cpp`'s block table
gives Q8_0 = **32 elements / 34 bytes** (an FP16 scale + 32 int8, decode `d·q` in `quant.cu:805`),
not upstream ggml's 33-byte block. The measured 1.0625 bytes/element (34/32) confirms the file is
in tqllm's numbering. Any tool that rewrites this file must use tqllm's ids and the 34-byte block.

**The fix is `tools/gguf_split_gdn.py` — a pure byte slice, no dequantisation.** The
contiguous GGUF dimension is `ne[0]`; a Q8_0 block spans 32 elements of `ne[0]`. The hidden size
`ne[0] = 1024` is a multiple of 32, so every `ne[1]` index owns whole blocks, and both splits cut
the *outer* `ne[1]` dimension — landing exactly on block-group boundaries:

- `attn_qkv_gate [1024, 8192]` → `attn_qkv [1024, 6144]` (6,684,672 B) + `attn_gate [1024, 2048]`
  (2,228,224 B), both kept **Q8_0** (type 8).
- `ssm_beta_alpha [1024, 32]` → `ssm_beta [1024, 16]` + `ssm_alpha [1024, 16]`, also kept Q8_0.

Keeping beta/alpha quantised (rather than dequantising to BF16) preserves the exact source
precision. The loader's `g_cat` byte-concats the four Q8_0 parts into one `w_mix`
(`weight_format(8)->load`), and the forward runs it as a single matvec (`mix_mm`, the
`!L.w_ba.p` path; the multi-token path needs `L.w_mix.p` set, which this satisfies). The script
derives the split widths from the file's ssm metadata (not hardcoded to 0.8B), asserts the source
dims/types, reuses `tools/gguf_truncate.py`'s GGUF v3 conventions (alignment, round-up offsets),
and rewrites the tensor table. Output of the GDN split alone: **335 tensors** (299 − 36 + 72),
+1 for the `output.weight` head copy = **336** in the file the engine loads.

Verified in the sandbox with a program linking `libtqllm.a` and reading both files through
`gguf_open()`: for all 18 GDN layers `attn_qkv ∥ attn_gate` is byte-identical to the source
`attn_qkv_gate`, `ssm_beta ∥ ssm_alpha` byte-identical to `ssm_beta_alpha`, and the non-split
tensors (`token_embd`, a full-attention `attn_q`, `output_norm`, `ssm_a`, …) match too. The reader
locates the data start as the aligned position after the tensor table (`gguf.cpp`: `data =
(tellg() + align−1)/align·align`, `general.alignment` default 32 — this file has no such key),
which the splitter's header padding matches, so the rewritten offsets resolve correctly.

**Tied-head fix (second blocker, found on the host).** The file has no `output.weight` — small
Qwen3.5 GGUFs are tied, and the engine decides by presence
(`qwen35_types.hpp`: `c.tied = !tensors.count("output.weight")`), so `lm_head = embed`: a raw
Q8_0 mat with no `fmt`. The multi-token (prefill) head, `head_argmax` (`qwen35_forward.cpp`),
only takes a registered weight format (`lm_head.fmt` → `head_mv`) or a Q6_K/Q5_K head
(`k_head()` → the int8 copy) — a tied Q8_0 head throws `multi-token path needs a Q6_K / Q5_K LM
head`. The production TQ models never hit this because their files carry a separate Q6_K
`output.weight`. The splitter therefore also appends `output.weight` as an **exact byte copy of
`token_embd.weight`** (Q8_0, +270 MB, file 336 tensors / 1.10 GB): with the tensor present the
loader repacks the head through `weight_format(8)` (Q8_0 → I8H) and the registered-format head
path runs on both decode and prefill. Verified byte-identical through `gguf_open()`.

**What cannot be verified from the sandbox.** There is no CPU inference engine for qwen35 (compute
is CUDA-only; the only CPU forward is the GLM-5.3-Flash reference, which does not fit in memory
here), so the "full CPU offload" last resort is unavailable for this model: the VRAM-budget check
must happen host-side. Also: live probing of the running server is expensive (a full re-prefill),
so it is deliberately avoided; the host run below uses its own port and its own image build.

**Host-side verification (the live server keeps 8086).** A ready-to-run script is staged on the
host (it downloads the model sha256-checked, runs the splitter, starts the container, waits for
`/health`, prints the startup log + health + one completion, then cleans up):

```bash
# on the host (the host's box). The script and splitter live in the OpenChamber bind-mount dir:
sh <openchamber bind mount>/kv-unified-host-check.sh
# knobs:  TQLLM_IMAGE=tqllm-baseline   (a locally built image; default ghcr.io/turbo-tan/tqllm:1.8.4,
#          engine diff vs HEAD is LoRA + heartbeats only)
#         FITT="-fitt 256"             (loosen the fit margin if the default 768 MiB is too conservative)
#         KVHOST=on                    (add --kv-host 32768: all KV in system RAM, the accepted perf hit)
```

The equivalent raw steps, for reference (run in a checkout of this repo):

```bash
mkdir -p models
curl -L -o models/Qwen3.5-0.8B-Q8_0.gguf \
  https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q8_0.gguf
echo "49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30  models/Qwen3.5-0.8B-Q8_0.gguf" | sha256sum -c -
python3 tools/gguf_split_gdn.py models/Qwen3.5-0.8B-Q8_0.gguf models/Qwen3.5-0.8B-Q8_0-tqllm.gguf
docker build -t tqllm-baseline .        # or reuse ghcr.io/turbo-tan/tqllm:1.8.4
docker run --rm --gpus all -p 127.0.0.1:8087:8086 -v "$PWD/models:/models:ro,z" \
  -e MODEL_FILE=/models/Qwen3.5-0.8B-Q8_0-tqllm.gguf -e CONTEXT=32768 \
  -e REASONING=off -e MAX_TOKENS=2048 \
  tqllm-baseline --embed-host on --head-host on
# in another shell:
curl -s http://127.0.0.1:8087/health
curl http://127.0.0.1:8087/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":64}'
```

SELinux note: the model lives under `$HOME` (label `user_home_t`); the container domain
(`container_t`) may not read it, so the mount carries `,z` to make the runtime relabel it. Without
that, the entrypoint dies on an AVC denial opening the model file before it gets to the loader.

Notes: `CONTEXT=32768` keeps the KV tail near the ~384 MB estimate; the fit prints what it chose
(embed/head to host → prefill buffers → KV format → weight blocks → KV tail to RAM → shorter
context), so the first line of the log is the budget answer. If the default fit margin (768 MiB,
`-fitt`) is too conservative for the spare budget, add `-fitt 256`; if it still does not fit, add
`--kv-host 32768` (all KV positions in system RAM — the accepted perf hit that still enables the
big-context tests). `docker/entrypoint.sh` forwards extra args to `tqserve`, so no compose change
is needed.

**Result (2026-11-27, host, engine `d258053` = 1.8.4): VERIFIED.** With the split file (336 tensors,
1.10 GB) and `--embed-host on --head-host on`, the fit chose:

```
to fit 1 slot(s) x 32768 in GPU memory: KV cache q4/tcq2 (asked bf16),
prefill buffers -ub 512, prefill FP16 weight blocks of 2048 rows
```

`/health` returned `context: 32768`, and a 64-token completion answered correctly (15 prompt tokens,
27 generated, `finish_reason: stop`, ~606 tok/s prefill, ~437 tok/s decode). Two levers were
consumed to reach the fit: the KV format fell from the asked bf16 to q4/tcq2, and the prefill buffers
/ weight blocks were switched to their compact forms. The separate Q8_0 head (the +270 MB tied-head
fix) did not move the fit line at all — it is byte-identical to the pre-head run, so the head cost
was absorbed within the same budget (embed/head to host). This is the pre-change baseline the port is
measured against: a full 32k context fits on the host's spare VRAM, with the KV in a 4-bit format.

## 6. Sources

llama.cpp (checkout `9fa7a33`, sparse: `src`, `common`, `tools/server`, `docs`):

- `src/llama-kv-cache.cpp` — ctor:65, `clear`:424, `seq_rm`:437, `seq_cp`:494, `seq_keep`:586,
  `seq_add`:613, `seq_div`:663, `init_batch`:738, `prepare`:785, `update`:851, `find_slot`:935,
  `apply_ubatch`:1134 (overwrite assert + purge:1197-1215)
- `src/llama-kv-cache.h`, `src/llama-kv-cells.h` (cell = position + `bitset<LLAMA_MAX_SEQ>`),
  `src/llama-memory.h`, `src/llama-cparams.h:8` (`LLAMA_MAX_SEQ 256`)
- `src/llama-memory-hybrid.cpp:155` (hybrid `seq_cp` = attn + recurrent), `src/llama-memory-recurrent.cpp`
  (`seq_rm`:202 snapshot rollback + shared-cell refusal:236, `seq_cp`:305 tail aliasing, `seq_keep`:342,
  `state_write`:846, `state_read`:927)
- `tools/server/server-context.cpp` — `prompt_save`:351, `prompt_load`:384, `prompt_clear`:393,
  `copy_prompt_to`:864, `copy_state_to`:871, `cache_idle_slots`:1828, `update_prompt_cache`:1851,
  `try_clear_idle_slots`:1886, cache_prompt/n_past:4085, tail `seq_rm`:4316, shared prefix → children:4318
- `tools/server/server-slot-sched.cpp` — `server_prompt_cache::load` (restore = `llama_state_seq_set_data_ext`
  data copy), `server-slot-sched.h:80` (LRU state list, token-matched `find_better`)
- `common/common.cpp:1320` (kv_unified forced for CFG), `common/fit.cpp:222` (n_streams = 1 when unified)
- Prior art: SGLang RadixAttention; llama.cpp discussion #21961 (paged KV prototype, CoW/prefix caching
  phase 2); PR #16736 (unified cache across slots); PR #13746 (the `[pos_min,pos_max]` invariant);
  discussion #21961 `seq_cp` aliasing as the server-only fork path.

tqLLM:

- `src/kv/kv_store.hpp` (KvPool arenas, KvStore mapping, policies, staged mode), `src/kv/prompt_park.hpp`,
  `src/kv/conversation_state.hpp` (StateBlob, stores, directory), `src/core/state_blob.hpp`
- `src/engine/engine.hpp` (`prefix_reuse`:108, `share_kept`:111, `export_state`:124, `import_state`:126,
  `export_state_for`:129, `adopt_state`:131, `kv_idle_step`:150)
- `tools/serve/scheduler.hpp` (admission :283-305, lending :321-326, OOM requeue :346-353),
  `tools/serve/admission.hpp` (`share_source`, `kShareGain` :20), `tools/serve/session.hpp`
- `src/models/qwen/qwen35/qwen35_load.cpp` — `alloc_seq_state`:427 (pool `KvPool(*kv_mem, g, nslots, 0)` :440,
  flat-only throw :431-432, staged/compaction single-slot :458, per-layer `KvRef` from `base()` :508-515)
- `src/models/qwen/qwen35/qwen35_forward.cpp` — `pc_copy`:224, `pc_match`:238, park construction :1878-1885,
  `state_layout`:1904, `kept_blob`:1925, `restore_kept`:1967, `park_out`:1994, `park_swap`:2011,
  `share_kept`:2038, `export_state`:2059, `import_state`:2065, `export_state_for`:2086
- `src/models/qwen/qwen35/qwen35_engine.hpp` — `pc_on` default :154, `kv_token_bytes`:196, kept-state fields
  and `kTail`/`kSysKeep` :326-342, TqCache compaction :315-319, `SeqState`/`parked` :670-698
- `src/models/qwen/qwen35/prefill_chunk.hpp` — `kept_state_msg`:45, `kept_state_sys`:54, `kept_state_turn`:65,
  `kept_resume`:78, `kept_anchor_next`:87
- `src/backends/cuda/load_fitted.cpp` (fit loop; `kv_token_bytes` consumers :165/:187/:267)
- `src/kv/kv_store.cpp` (pool arenas/take/give/move, `kPage` = 256 :383, flat page = context :379),
  `src/kv/prompt_park.hpp` (spaces, `victim(keep)`), `src/kv/conversation_state.hpp` (store API,
  `StateStoreOptions` :75-80), `src/core/state_blob.hpp` (StatePart kinds, meta)
- `src/core/options.cpp` (`--prompt-park` :138, `--prompt-cache` :136), `config/flags.yaml` + `docs/FLAGS.md`
  (flag format: name/kind/default/doc; generated; ctest `flags_registry`)
- `CMakeLists.txt` (test registration: :108, :111, :384, :1056), `tests/kv_store.cpp`, `tests/prompt_park.cpp`,
  `tests/conversation_state.cpp`, `tests/test_layering.py`, `tests/layering_allowlist.txt`
