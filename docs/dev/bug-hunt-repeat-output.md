# Bug hunt: the fork repeats its own answer

Status: open. The park-state fix (`docs/dev/bug-hunt-park-live-state.md`) made the parked conversation
resume at its true end, but the park path still produces repeated output in 6 of 20 runs. This document
collects what was observed while measuring that fix; it is a hand-off, not a diagnosis. The prime suspect
is the **target's state at the end of a restored conversation**, not the drafter: the verify only accepts
tokens the target's own argmax agrees with, so a repeated block cannot be accepted unless the target
predicts it.

## Symptom

The model gives the correct answer, then repeats it. The repeat unit is a phrase or block, not one token:

- `const b = 2;\nconst b = 2;`
- `const b = 2;\n\n\nconst b = 2;`
- `const b = 2;\n_\nconst b = 2;\n_\n...` (periodic, runs to `finish=length`)
- `const b = 2;\n</...` (junk after the correct answer)
- `const b = 2;` followed by `<function=computer_use>` / `[PROMPT_M...]`-style junk
- occasionally the old refusal (`I'm sorry, but I'm unable to provide...`) instead of a repeat

Greedy (`temperature: 0`), so this is not sampling noise. The first copy is always correct; the repeat
follows it. Some failures end at EOS (`finish=stop`), some loop to `max_tokens` (`finish=length`). The text
is fluent; there is no mojibake.

## Reproduction

Server: the live test container on port 8080, `--np 1`, paged KV, `tq3`, drafter, 242144 context. Scripts in
`/tmp/opencode`:

- `repro5.py`: turn 1 (`const a = 1;`), a side request that displaces the single slot, turn 2
  (`const b = 2;`). The park arm.
- `repro6.py`: the same turns without the side request. The control arm.
- A 20-run loop of the same short prompt, greedy, park vs control. Logs:
  `/tmp/opencode/park_short.log`, `/tmp/opencode/control_short.log`, `/tmp/opencode/park_monitor.log`,
  `/tmp/opencode/park_long.log`, `/tmp/opencode/park_side_len.log`.

Result of the 20-run loop:

| arm | correct | failure |
|---|---|---|
| park (side request between turns) | 14/20 | 6/20 |
| control (no side request) | 20/20 | 0/20 |

The control's reuse is the same (`1263/1291`), so the KV rows are the right ones in both arms. The only
difference is the save/restore round trip through the park.

The monitor's request record separates the arms too:

| turn | drafted | accepted | out | finish |
|---|---|---|---|---|
| clean (control or park) | 7 | 6 | 7 | stop |
| failing park turn | 14-141 | 14-60 | 14-52 | stop or length |

A clean turn drafts 7 tokens; a failing one drafts 14-141. The failing turns accept a large share of what
was drafted, so the target agrees with the repeated text. That is the key fact in this document.

## What the logs already show

- The first answer is correct in every repeat failure. The repeat starts after it.
- The repeat unit is a phrase/block. The server's degenerate-output guard only catches **one token repeated
  N times in a row** (`RepeatGuard`, `tools/serve/session.hpp:68`; default `--repeat-limit 256`,
  `session.hpp:37`). It cannot see `const b = 2;` repeated 20 times. A long repeat that hits `max_tokens`
  stays `finish=length`; a short one that ends without EOS is reported as `stop`
  (`stopped_without_eos`, `session.hpp:900`).
- The failing runs are greedy and deterministic in content, so the sampler, penalties and top-k/p are not
  the cause.
- The control arm never shows it in 20 runs. The park arm does. The difference is the save/restore.
- One `park_long` iteration produced the old refusal instead of a repeat. The repeat and the refusal may be
  the same state defect at different severities; do not assume the park state is now clean just because the
  original `repro5` refusal is gone.

## The host caveat (important)

The server's monitor reports an **RTX 3090 (cc 8.6)**, so `defer` is off there (`defer = major >= 10`,
`src/models/qwen/qwen35/qwen35_load.cpp:807`) and the `flush_pending()` added to `park_live` is a no-op on
this host. The pre-fix refusal on this host was therefore **not** the deferred commit; the note in the
park-state doc says the pre-fix binary was simply older than the rebuild. So:

- The park-state fix is correct for the cc >= 10 host it was written for, but it does not explain the
  original refusal on the 3090, and it does not explain the repeat.
- The repeat may be the same underlying state defect the 3090 had all along, exposed more often by the
  park round trip. Do not treat the park copy as proven correct on this host.

## Leads, in the order I would check them

1. **Prove the target's restored state equals the control's in-place state.** Dump the target's argmax (or
   logits) at the first position after the correct answer, park arm vs control arm. If they differ, the
   save/restore is lossy and the repeat is a state bug. If they agree, the repeat comes from the verify /
   accept path or the draft, and the park copy is not the cause. This one experiment splits the hunt in two.

2. **The conv ring index `cur`.** The recurrent state is a ring; `cur` is a host variable
   (`src/models/qwen/qwen35/qwen35_engine.hpp:636`, advanced at `qwen35_forward.cpp:1776`).
   `pc_copy_dir` (`qwen35_forward.cpp:228`) copies the device buffers at `conv_slot(l, cur)`, but the park
   blob's meta carries `conv`, `positions`, `tokens`, `images`, `layout` only — no `cur`. Between the park
   and the restore the side request runs on the same slot and advances `cur`. If the restore does not put
   `cur` back, the conv ring is read from the wrong position. Check whether `cur` is restored or derived
   from the restored position; this is the most concrete single suspect.

3. **The paged KV partial page.** `kv_kept_rows` copies rows `[0, snap)` from each touched page's device
   pointer; the partial page's rows past `snap` are not copied. On restore the same rows are written back.
   Check the partial page's row count, stride and whether the target reads the tail rows at the boundary.
   A one-row error here would show up exactly as "the answer is right, the next position is wrong".

4. **The restored drafter's ring.** The park saves the drafter's whole K/V ring (`kept_blob_at`,
   `qwen35_forward.cpp:2010-2013`: "the drafter's cache, so a resumed conversation drafts as before";
   `dfl_park_bytes`, `qwen35_engine.hpp:413`). The ring is indexed by absolute position modulo its size, and
   the last draft's tree columns wrote rows that were not all accepted. Check that the ring's valid extent
   and position counter are restored, and that the junk rows are overwritten before the next draft reads
   them. This is a candidate for "why the draft is long", not for "why the target accepts it".

5. **The verify's accept path with a repeated draft.** A repeated block is a legitimate draft: the copy
   draft (`src/spec/suffix_copy.cpp`) proposes "the tokens that followed the longest earlier repeat of the
   context suffix" and "a repeat that runs into the suffix continues with its own period" (line 58); the
   prompt-lookup draft (`qwen35_spec.cpp:618`) does the same over the whole prompt. The copy index includes
   the prompt (`gen.copy.append(prompt...)`, `qwen35_spec.cpp:430`), and the tree step uses the copy when
   `!opt.lookup` (`qwen35_spec.cpp:670`). So a long repeated draft is expected. Check that the accept path
   only takes tokens the target's argmax matches, including the tree walk's "deepest" rule and the copy
   chain's continuation. If a repeated block can be accepted past the target's argmax, that is the bug.

6. **The stop path.** After the first correct answer, does the target's argmax at the next position equal
   EOS? If yes, find why the engine still continues (`hit_eos`, `gen.pending == stop_`, `gen.done`,
   `dflash_advance`'s early return). If no, the target's state is wrong and lead 1/2/3 is the answer.

## A park-free reproduction to compare against

The same family was seen without the park: an image plus a 3-part structured question made the whole
answer repeat 6x before stopping, deterministic at `temperature 0` and `0.7`, and it persisted across KV
formats; 1-part and 2-part questions and free-form answers were clean. The image repro was
`/tmp/opencode/vtest.png` (+ `vtest.html`) in an earlier session; those files may need recreating. If the
repeat reproduces there, it is not park-specific and the drafting/verify/stop path is the place to look. If
it does not, the park round trip is the trigger and leads 1-4 are the place to look.

## Useful A/Bs

- `--no-tree` (chain drafts instead of the tree verify): if the repeat disappears, the tree verify / accept
  path is involved.
- `--lookup` vs the default copy draft: the two draft sources differ; a repeat that needs one of them
  points at that source.
- `--draft-max 1` (or the drafter off): if the repeat disappears, the draft is amplifying a target state
  that is already wrong; if it persists, the target alone is enough.
- `--repeat-limit 0`: confirms the server guard is not the thing cutting the reply (it is not; the default
  guard only sees single-token runs).
- `--exact`: resumes only at kept prefill boundaries, so it avoids the live-end park. A repeat that
  survives `--exact` is not the live-end park copy.

## Open questions

- Why does the target's argmax continue with the answer instead of EOS after a park/restore, while the
  in-place control stops?
- Is the restored conv ring's `cur` correct? The blob's meta does not carry it.
- Is the restored paged partial page's tail row correct?
- Does the repeat ever appear without the park (the image repro)? If yes, the park is an amplifier, not the
  cause.
- Does the refusal (`I'm sorry...`) in `park_long` share the repeat's cause? It appeared once in the same
  loop, so treat it as the same hunt until proven otherwise.
