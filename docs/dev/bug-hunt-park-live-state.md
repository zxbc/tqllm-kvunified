# Bug hunt: the one-slot park resumes a stale recurrent state

Status: fixed in `park_live` (`src/models/qwen/qwen35/qwen35_forward.cpp`); confirmed on the rebuilt server
(the original `repro5` / `repro6` pair now agrees). The separate repeat/stop bug the park path can still seed
is noted at the end.

## Symptom

A chat's second turn answers wrongly once a side request (a title generation, a subagent with its own system
prompt) has taken the single slot in between. The reply is not mojibake — it is fluent and off-topic, as if the
model had never seen the assistant's own previous answer. With `--np 1` and `TQLLM_KV_SHARE=on` this is the
production setup: the side request displaces the slot and the park is supposed to keep the chat whole.

## Reproduction

`/tmp/opencode/repro5.py` (key repro) and `/tmp/opencode/repro6.py` (control), against the live server
(the live test server on port 8080; np=1, paged KV, `tq3`, drafter, 242144 context):

| step | reuse | out | result |
|---|---|---|---|
| turn 1 | 0/1256 | 7 | `const a = 1;` |
| side request (own system prompt) | 0/41 | 7 | displaces the slot |
| turn 2 **after the side request** | 1263/1291 | 35 | *"I'm sorry, but I'm unable to provide a direct answer to your request…"* |
| turn 2, control without the side request | 1263/1291 | 7 | `const b = 2;` |

The reuse count is identical in both arms, so the KV rows are the right ones. Only the content is wrong. That
rules out the chat template, the tool schemas, the tokenisation and the boundary arithmetic — the difference is
purely "the slot's state was saved to the park and restored".

## Root cause

The tree verify on cc >= 10 **defers its commit** (`defer = major >= 10`, `qwen35_load.cpp`; the comment there
says the GB10 deferred path is unverified because the host was a 3090). A verify step writes the KV rows for the
accepted path, but the conv / gated-delta recurrent state is replayed by the *next* verify's kernels
(`set_pending`, `flush_pending`, `verify_async` → `flush_pending` at the top). `dflash_finish` only appends the
generated tokens to `pc_seq`; it does not flush.

So at the end of a request the device recurrence is one verify step behind the rows:

- `pc_seq.size()` = all fed tokens, and the KV rows are current;
- the conv/rec buffers still hold the state *before* the last verify step's replay;
- the lag is exactly the last step's accepted path — up to the whole answer when the reply fits in one draft.

The non-park path is safe because the next request's first `verify_async` flushes the pending replay before it
reads the state. `park_live` does not: it calls `pc_copy_dir(*state, true)` immediately, so the parked blob holds
the lagging recurrence next to current rows. On restore, `restore_kept` sets `pc_live = false` and the next turn
resumes from that blob; `verify_async` then finds nothing pending and prefills from the stale recurrence. The
attention sees the answer, the recurrence never did — hence the fluent but context-free reply.

This also explains the earlier long-answer probes: with a 1200-token reply the last verify step is a handful of
tokens, so the lag is small and the output only differs in length and sampling (`repro3b`), while a 7-token reply
loses its entire answer and collapses (`repro5`). And `repro4` — the last-message boundary, saved during the
prefill where every commit is whole — is correct.

## Fix

`Qwen35Engine::park_live` now calls `flush_pending()` before copying the state. That replays the last deferred
path into the device buffers exactly as the next request's first verify would, so the parked blob is the true end
of the conversation. One line; the replay is already the tested path for the prefill's first verify.

The alternative — flushing in `dflash_finish` — would make every request end committed, but it would also move
the replay off the overlap the deferred path exists for. The surgical fix keeps the optimisation and only pays
the replay when a conversation is actually parked.

## Not affected

- `park_out`, `share_kept`, `export_state` / `import_state` all use the **boundary** states (`pc_snap` /
  `pc_sys`), which are saved during the prefill, where every commit is whole. Only the live-end park reads the
  device recurrence at a request end.
- The KV rows themselves are current; the fix touches only the recurrent part.
- `defer` is off on cc < 10 (RTX 30/40), so a 3090 host commits inline and cannot show this; the cc>=10 host that
  produced the repro is the one to rebuild on.
- No ctest: the deferred path needs a cc>=10 GPU and the park needs a live server. The repro above is the check.

## Verify

Rebuild, restart, then:

```bash
python3 /tmp/opencode/repro5.py   # expect turn 2 = "const b = 2;" and reuse 1263/1291
python3 /tmp/opencode/repro6.py   # control, unchanged
```

A stronger check is the same pair with a long reply: the warm and cold turn 2 should agree up to sampling
(`repro3b`), not just be non-garbage.

## Post-fix measurement (rebuilt server, 2026-11-29)

The rebuilt server answered the original repro correctly:

| step | reuse | out | result |
|---|---|---|---|
| turn 1 | 0/1256 | 7 | `const a = 1;` |
| side request (own system prompt) | 0/41 | 7 | displaces the slot |
| turn 2 after the side request | 1263/1291 | 7 | `const b = 2;` |
| turn 2, control without the side request | 1263/1291 | 7 | `const b = 2;` |

The pre-fix turn 2 was `reuse=1263/1291 out=35` and a refusal. The warm and cold control arms both give
`const b = 2;`, so the parked conversation now resumes at its true end.

### What still repeats

A 20-run loop of the same short prompt (park vs control, greedy) shows the park path is not yet as clean as the
control: 14/20 correct vs 20/20. The 6 failures are not the old refusal — the model says the answer and then
repeats it (`const b = 2;\nconst b = 2;`, `const b = 2;\n\n\nconst b = 2;`, or a long loop that hits
`finish=length`). The monitor's request record shows the same signature as the fork's known repeat bug: the
failing turns have `drafted` 21-141 vs 7 for the clean ones, i.e. the drafter proposes a repeated block and the
verify accepts it. The control arm never shows it. So the park's restored state is now good enough to produce
the right answer, but the restored drafter state still occasionally seeds the fork's repeat/stop bug — a
separate follow-up from the park-state fix. Its own hand-off (symptom, evidence and leads) is in
`docs/dev/bug-hunt-repeat-output.md`.

### Note on the host

The server's monitor reports an RTX 3090 (cc 8.6), so `defer` is off there and the `flush_pending()` line is a
no-op on that host; the pre-fix binary was simply older than the rebuild. The line is still the right fix for
the cc >= 10 host the deferred path belongs to (GB10 / DGX Spark), and it costs nothing where `defer` is off.
