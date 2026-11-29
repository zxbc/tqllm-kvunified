# Prompt cache with images

The prompt cache keys on token ids. An image contributes only `nx * ny` copies of the image-pad token, so two different
images of the same grid produce the same tokens. Until now the server sidestepped that by refusing reuse for any request
with an image (`scheduler.hpp` zeroed the reuse, `qwen35_spec.cpp` skipped `park_swap` / `pc_match`): a chat that had an
image anywhere in its history re-prefilled the whole prompt on every turn — 20K to 60K tokens, 25 to 44 s on a 27B at
~1.5K tok/s, while the text turns before it took 0.2 to 2 s.

The cache now also remembers *which* images a kept prefix was built from, and resumes only when the request's images are
the same ones.

## The key

`src/core/image_key.hpp`:

```cpp
struct ImageKey { uint32_t at; int32_t nx, ny; uint64_t hash; };
```

- `at` — the first prompt token of the image's placeholder run (the run is `nx * ny` tokens, so a key also covers it),
- `nx, ny` — the grid the vision encoder produced,
- `hash` — FNV-1a 64 over the decoded image file bytes and the decoded size; `0` means unknown and never matches.

`at` is where the image is *in the prompt*, not in the conversation, so a key is comparable only with keys of another
prompt at the same position. That is what a prefix comparison needs.

## The rule

`images_share(kept, now, n)` is true when the kept prefix `[0, n)` holds exactly the images the request has in `[0, n)`:
every kept image below `n` has a request image at the same `at` with the same grid and hash, and every request image
below `n` was in the kept prefix. Images at or past `n` belong to neither. A key of hash `0` never matches.

`Qwen35Engine::pc_best(...)` applies that rule to the four boundaries the cache keeps — the live end, the last-message
state, the turn anchor and the system-message end — and returns the longest one whose tokens *and* images match, with
the same tie-break as before (live, then last message, then anchor, then system). Only those boundaries are candidates:
the cache never clamps to an arbitrary image position, so a resumed prefill chunks exactly as a cold one does.

`dflash_begin` records the keys *after* the prefill (`pc_img = imgs`), not before it: a cold prefill's first chunk
starts at position 0, and `verify_async` drops the cache's bookkeeping there (`if (pos == 0) reset_state(), pc_drop();`,
a new sequence starts from zero). Recording them before the loop lost them on every cold prefill — the boundaries
survive only because `pc_snap` / `pc_sys` / `pc_anchor` are copied at their chunk boundary later in the loop, so the
symptom was a slot that knew its prompt length and images of nothing: `1 image(s) in the request, 0 kept`.

The same rule guards the other ways a state can serve a prompt:

| path | what changed |
|---|---|
| admission (`prefix_reuse`) | a slot's own boundary is dropped when its images differ; parked states are filtered by `park_best` |
| park (`park_best`, `park_swap`) | a parked state is a candidate only when `m.images` matches; `kept_blob_at` writes the images inside the kept prefix, `restore_kept` restores them |
| KV-share fork (`fork_pos`, `fork_state`) | a fork boundary must match; the branch inherits the parent's keys |
| lending a kept state (`share_kept`) | only a boundary whose images match is lent, and the park entry's key carries the images inside it |
| peer export (`export_state_for`) | conservative: the peer's request names no images, so a state whose prefix holds one is not exported (see Limitations) |
| session (`expand_images`) | the hash is computed once per image, right after the base64 decode, and rides on `PromptImage.hash` |

`StateMeta` (`src/core/state_blob.hpp`) gained `images`, so a state blob — parked, saved to a state directory, or sent
to a peer — names the images it holds. The blob format is version 2; a version 1 blob is refused with a clear message
and the next request simply prefills.

## Correctness

A resumed state is only ever one whose prefix holds the same images at the same positions, so the K/V rows the next
token attends to are the rows a cold prefill would have written. Replies are identical to a cold prefill, as with the
text-only cache. Two images that differ only in their bytes (a re-encode) are treated as different, which costs a
re-prefill and never a wrong answer; the same goes for any client that does not resend an image byte-identically.

## Observability

- `TQLLM_DEBUG=pcimg` — per request: how many images it carries, how many the kept prefix holds, the boundary it
  resumes at (and which one), and for every refused boundary the first image that differs
  (`last-message boundary 20117 refused: image at 31: kept 3f2a… 28x28, request 91c0… 28x28`).
- `timings.prompt_reused` in the chat / completion response: the prompt tokens the prefill resumed from a kept state
  (`timings.prompt_n` is the full prompt). It comes from the prefill's own resume position (`Model::prefill_reused`), so
  it is reported for `--np 1` as well as for the slot scheduler. The gap between the two prices a warm turn against a
  cold one without reading the server log.

## Tests

- `tests/image_key.cpp` (`ctest -R image-key`) — the fingerprint and the matching rule: same image, other image of the
  same grid, other position, image outside the boundary, an image added or dropped, a key of hash 0.
- `tests/conversation_state.cpp` (`ctest -R conversation-state`) — a state blob round-trips its image keys, as a file
  and as a stream.
- `tests/test_image_cache_live.py` — opt-in, against a running vision build:

  ```bash
  TQLLM_DEBUG=pcimg tqserve --model models/Qwen3.8-27B-TQ_L.gguf --mmproj models/mmproj.gguf \
    --prompt-cache on --np 1 --port 8086
  TQSERVE_TEST_URL=http://127.0.0.1:8086 python3 tests/test_image_cache_live.py
  ```

  It builds three PNGs (red left / blue right, its mirror, and the first re-encoded), then checks: a text follow-up
  reuses; an image turn re-sent in the history reuses (and is much faster than the cold turn); the same history with
  the mirrored image reuses nothing and answers from the new image; that image's own follow-up reuses; the re-encoded
  image re-prefills. `--np 1` matters: with several slots the follow-up may land in another slot.

## Limitations

- A re-encoded image (other bytes, same pixels) has another hash: a re-prefill, not a wrong answer.
- `export_state_for` does not export a state that holds an image: the peer's request carries no image keys, so the peer
  could not prove it is the same picture. A multi-box router therefore re-prefills an image conversation when it moves
  boxes instead of fetching the state. Lifting this needs the image keys on the state-fetch request.
- Flash-Next (`qwen4exp`) ignores the image argument: it has no vision path, and its cache keeps its own K/V (see
  `AGENTS.md`, known exceptions).
- The keys describe images only. Everything else about a kept prefix is still decided by the token comparison.
