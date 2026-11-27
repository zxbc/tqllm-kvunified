# KV-unified port — progress (Phase 1: paged KV in the qwen35 attention)

Work log for the branch-sharing KV cache port, Phase 1 (paged KV reads in the qwen35 attention).
Companion to the design doc in `archive/` (do not reference its file name from build/source files;
`test_archive_not_referenced` fails on such references).

Status: 2026-11-27 — increment A (plumbing) landed; increment B (BF16 paged kernels + test) in flight.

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
  `key_cache` loop; paged still throws at the top (until the kernels land), and will then require
  `opt.kv_host == 0` and force `kv_cmp` off.
- Compressed formats route through the multi-token verify path; the single-token `step()` reads uncompressed
  BF16 via `attention_decode` + `cache_write` and gets paged addressing too (increment B).

## Increments

| # | content | verified |
|---|---|---|
| A | plumbing above; flat untouched | host build + flat ctest; `--kv-store paged` fails with the "not wired yet" error, not a crash |
| B | BF16 paged kernels + writers; lift the throw (with `kv_host == 0` guard, `kv_cmp` forced off); `qwen35_paged` test | host: flat ctest (regression) + `qwen35_paged` (paged == flat tokens) |
| C | self-contained compressed formats (t4k / t4kv / tq3 / tq2): reader + writer paged addressing | host: `qwen35_paged` with `TQLLM_KV=tq3` (and friends) |
| D | `q8k-turbo3v`: interleaved paged row (data + scales), writer and reader together | host: `qwen35_paged` with `TQLLM_KV=q8k-turbo3v` |

Out of Phase 1 scope, deliberately: QSA / TqCache-compact / staged (flat-only with the existing warnings),
state export/import on paged (skips layers with null `p` — document or fix later), `tiered` offload
(device pool always holds everything when `kv_host == 0`, so offload is a no-op that fails safely).

## Test plan

`tests/qwen35_paged.cpp` (registered beside the other qwen35 tests; name must not collide with existing ctest
names): model-level test like `state_roundtrip` (`TQLLM_TEST_MODEL`, skip with exit 77 without the model).
One model, two engines over the same prompt: `opt.kv_store = "flat"` vs `"paged"`, `opt.kv = "bf16"`,
`opt.kv_host = 0`, small `context` (~1024 = 4 pages) with a prompt > 256 tokens so page boundaries are crossed.
Greedy decode both; the token lists must be identical. Variants for increments C/D select the KV format.

The 0.8B model is gated, head_dim 256: decode uses `attention_decode` / `attn_split_k` (not the ungated
dim-128 `attention_gen128`), so `attention_gen128` stays flat-only in Phase 1.

## Host loop

The sandbox has no `nvcc` / GPU: the qwen35 engine and all kernels compile only with `TQLLM_CUDA=ON`, so every
increment is verified on the GPU host.

- Repo checkout on the host: bind-mounted at `<openchamber bind mount>/` (container path
  `/home/openchamber/.config/openchamber/`); the host script `kv-unified-host-check.sh` lives there, and the
  `gguf_split_gdn.py` splitter must sit next to it. SELinux: mount `:z`.
- The repo `Dockerfile` builds `-DBUILD_TESTING=OFF` and only `tqserve tqtokenize tqfn-pack`; ctest needs a
  test-enabled build (separate build step / image in the container).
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
