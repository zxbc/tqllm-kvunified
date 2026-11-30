#!/usr/bin/env python3
"""hunt_test.py — client side of the tool-call corruption hunt.

See docs/dev/tool-use-corruption-bug.md. Drives a server started by
tools/launch/hunt-serve.sh with a two-turn tool-call conversation:

  turn 1  the user message carries a distinctive canary text; the model must
          save it to /tmp/step1.txt through a write_file tool call
  side    (optional, --side N) N unrelated short requests in a different
          conversation, which at one slot displace the test conversation to
          the prompt park and force a save/restore round trip
  turn 2  the model must re-emit the exact same canary, byte for byte, into
          /tmp/step2.txt through write_file

The re-emitted canary is compared against the original. The prefix KV /
recurrent state is exactly what the bug is suspected of corrupting, so a
corrupted resume shows up as a mismatch here; a clean one passes. Both turns
are checked, because the canary lives in the user message (ground truth
independent of the model's turn-1 output) and turn 1's tool arguments are
compared too.

The assistant's turn-1 reply is echoed back in full — content,
reasoning_content, the tool calls verbatim (raw arguments string), plus one
role:tool result message per call: the shape a real client (opencode) sends,
so the server's rendering of the history matches the tokens the model
generated and turn 2 resumes at the live end. Without that, turn 2's prompt
diverges right after the first user message, and a park arm never resumes
(the park only holds the live end): it re-prefills from 0 and "passes"
trivially. --echo stub restores the old short echo, for A/B only.

Each run also self-checks its resume from the telemetry (timings.prompt_reused
vs the stored conversation length). A run whose turn 2 did not resume is
flagged, not counted as a pass. Exit codes: 0 every turn matched and the
resume happened, 1 a mismatch (garble), 2 everything matched but no run
resumed (inconclusive). Stdlib only.

  python3 hunt_test.py --selftest                    # offline logic check, no server
  python3 hunt_test.py                                # live-resume arm (default url below)
  python3 hunt_test.py --side 1 --tag base-park      # park round-trip arm
  python3 hunt_test.py --side 1 --tag nocache       # cache-off control

Prints one summary line per run and a table at the end.
"""

import argparse
import difflib
import json
import random
import sys
import time
import urllib.error
import urllib.request

WORDS = ["camera", "cam", "cameras", "batch", "batches", "quote", "quotes", "quorum", "camber", "batcher"]

SYSTEM = ("You are a file assistant. When asked to save text, call the write_file tool and put the "
          "requested text into the content argument, byte for byte, exactly as given.")

WRITE_FILE = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write text content to a file, byte for byte.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
}

SIDE_SYSTEM = "You are a probe. Reply only with the single word ok."
SIDE_USER = "Reply with the single word ok."


def make_canary(run, kb=4):
    """A deterministic ~kb-KiB text mixing confusable words, numbers and code.

    The same (run) always gives the same canary, so every arm of the hunt
    compares against identical expected text."""
    rng = random.Random(0xC0FFEE ^ (run * 7919))
    nonce = "RUN%02d-%016x" % (run, rng.getrandbits(64))
    lines = ["# canary %s" % nonce, "from camlib import batches, quote"]
    target = max(1024, kb * 1024)
    size = sum(len(l) for l in lines)
    i = 0
    while size < target:
        i += 1
        n = rng.randint(1, 987654)
        w = WORDS[rng.randrange(len(WORDS))]
        s = i % 5
        if s == 0:
            add = "def %s_probe_%d(x):  # 0x359 %d" % (w, i, n)
            add += "\n    return %s_%03d * %d + 359" % (w, i, n)
        elif s == 1:
            add = '%s: {"id": %04d, "code": "0x35%d", "n": %d},' % (w, i, rng.randint(0, 9), n)
        elif s == 2:
            add = "# %s %d %d batch %d of %d 359.13 0x%04x" % (w, i, n, i % 7, 359 + i, rng.getrandbits(16))
        elif s == 3:
            add = '    "%s_%04d": "%06da359",' % (w, i, n)
        else:
            add = "if batches[%d] == quote('%s%d'):  # 13 %d 3591" % (i % 3, w, i, n)
            add += "\n    camera = %d * %d  # 359" % (n, i)
        lines.append(add)
        size += len(add) + 1
    return "\n".join(lines)


def turn1_user(canary, mode):
    if mode == "tool":
        return ("Use the write_file tool to save the content below to /tmp/step1.txt.\n"
                "The content is the text between <CANARY> and </CANARY>, exactly as written, "
                "including all whitespace.\nAfter saving, reply with the single word: saved\n"
                "<CANARY>\n" + canary + "\n</CANARY>")
    return ("Remember the text between <CANARY> and </CANARY> exactly, byte for byte.\n"
            "<CANARY>\n" + canary + "\n</CANARY>\n"
            "Reply with only the number of lines it has.")


def turn2_user(mode):
    if mode == "tool":
        return ("Now save that exact same content again to /tmp/step2.txt with write_file, "
                "byte for byte, completely unchanged from step 1.\n"
                "After saving, reply with the single word: saved")
    return "Now write out the remembered text between <CANARY> and </CANARY>, byte for byte, nothing else."


def build_echo(m1, mode="full"):
    """(assistant message, tool-result messages) echoing turn 1's reply back.

    full: content, reasoning_content (when present) and the tool calls
    verbatim (the raw arguments string, untouched), plus one role:tool result
    per call — the shape a real client sends. If the server re-renders that
    history token-identically to what the model generated, the turn-2 prompt
    matches the stored conversation all the way to the live end.
    stub: only {"role": "assistant", "content": ...} (the old behaviour)."""
    a1 = {"role": "assistant", "content": m1.get("content") or ""}
    results = []
    if mode != "full":
        return a1, results
    rc = m1.get("reasoning_content")
    if isinstance(rc, str) and rc:
        a1["reasoning_content"] = rc
    tcs = [tc for tc in (m1.get("tool_calls") or [])
           if isinstance(tc, dict) and isinstance(tc.get("function"), dict)
           and tc["function"].get("name")]
    if tcs:
        a1["tool_calls"] = [
            {"id": tc.get("id") or ("call_%d" % i),
             "type": tc.get("type") or "function",
             "function": {"name": tc["function"]["name"],
                          "arguments": tc["function"].get("arguments") or "{}"}}
            for i, tc in enumerate(tcs)]
        for tc in a1["tool_calls"]:
            results.append({"role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["function"]["name"],
                            "content": "ok"})
    return a1, results


def resume_verdict(pt1, ct1, t2r):
    """Classify turn 2's resume from the telemetry.

    pt1/ct1: turn 1's prompt/completion tokens; the stored conversation is
    pt1 + ct1 tokens long, and its live end is the only boundary a park holds.
    t2r: turn 2's timings.prompt_reused (the resume boundary)."""
    if t2r is None or pt1 is None or ct1 is None:
        return "no-tel"
    if t2r >= pt1 + ct1 - 4:
        return "live-end"
    if t2r >= pt1 - 12:
        return "prompt-end"
    return "none" if t2r <= 0 else "shallow=%d" % t2r


def http_json(url, payload=None, token=None, timeout=3600):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        raise SystemExit("HTTP %s on %s:\n%s" % (e.code, url, body[:2000]))
    except urllib.error.URLError as e:
        raise SystemExit("cannot reach %s: %s" % (url, e.reason))


def chat(base_url, messages, tools=None, max_tokens=8192, temperature=0.0, tool_choice=None,
         token=None, timeout=3600):
    payload = {"model": "tqllm", "messages": messages, "max_tokens": max_tokens,
               "temperature": temperature, "stream": False}
    if tools:
        payload["tools"] = tools
    if tool_choice:
        payload["tool_choice"] = tool_choice
    r = http_json(base_url.rstrip("/") + "/v1/chat/completions", payload, token, timeout)
    if "choices" not in r or not r["choices"]:
        raise SystemExit("no choices in response: %s" % json.dumps(r)[:2000])
    return r  # usage/timings are top-level in the tqllm response, not inside the choice


def telemetry(resp, choice):
    """(prompt_tokens, completion_tokens, prompt_reused, draft_n, draft_accepted, finish_reason)"""
    u = resp.get("usage") or {}
    t = resp.get("timings") or {}
    return (u.get("prompt_tokens"), u.get("completion_tokens"), t.get("prompt_reused"),
            t.get("draft_n"), t.get("draft_n_accepted"), choice.get("finish_reason"))


def extract_tool_content(message):
    """(content or None, error or None) — the content argument of the first write_file call."""
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        if fn.get("name") != "write_file":
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return None, "arguments is not JSON: %r" % args[:200]
        if not isinstance(args, dict):
            return None, "arguments is not an object: %r" % (args,)
        c = args.get("content")
        if c is None:
            return None, "write_file called without content: %r" % json.dumps(args)[:200]
        return c, None
    return None, "no write_file tool call in the response"


def extract_plain(message):
    text = message.get("content") or ""
    i, j = text.find("<CANARY>\n"), text.rfind("\n</CANARY>")
    if i >= 0 and j > i:
        return text[i + len("<CANARY>\n"):j]
    return text


def compare(expected, actual):
    """(status, bad_chars, snippets). status: pass | pass-ws | fail | no-tool."""
    if expected == actual:
        return "pass", 0, []
    if expected.strip() == actual.strip():
        return "pass-ws", 0, ["whitespace-only difference (stripped texts equal)"]
    sm = difflib.SequenceMatcher(a=expected, b=actual, autojunk=False)
    ops = [op for op in sm.get_opcodes() if op[0] != "equal"]
    bad = sum(max(j2 - i2, l2 - k2) for _, i2, j2, k2, l2 in ops)
    snippets = []
    for tag, i1, i2, j1, j2 in ops[:5]:
        e = expected[max(0, i1 - 40):i2 + 40].replace("\n", "\\n")
        a = actual[max(0, j1 - 40):j2 + 40].replace("\n", "\\n")
        snippets.append("@%d %s: expected %r  got %r" % (i1, tag, e[:100], a[:100]))
    return "fail", bad, snippets


def run_one(args, run):
    canary = make_canary(run, args.canary_kb)
    base = args.base_url.rstrip("/")
    tool_mode = args.mode == "tool"
    tools = [WRITE_FILE] if tool_mode else None
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": turn1_user(canary, args.mode)}]
    out = {"run": run, "side": args.side, "t1": None, "t2": None, "tel": {}}
    t0 = time.time()

    # turn 1 (cold prefill for this conversation)
    r1 = chat(base, msgs, tools=tools, max_tokens=args.max_tokens,
              tool_choice=args.tool_choice, token=args.token, timeout=args.timeout)
    c1 = r1["choices"][0]
    out["tel"]["t1"] = telemetry(r1, c1)
    m1 = c1.get("message") or {}
    if tool_mode:
        got, err = extract_tool_content(m1)
        if got is None:
            out["t1"] = ("no-tool", 0, [err, "text: %r" % (m1.get("content") or "")[:200]])
        else:
            out["t1"] = compare(canary, got)
    else:
        got = extract_plain(m1)
        out["t1"] = compare(str(len(canary.splitlines())), got.strip()) if got.strip().isdigit() else \
            ("note", 0, ["turn 1 line-count reply: %r" % got[:120]])
    a1, tool_results = build_echo(m1, args.echo)
    msgs.append(a1)
    msgs.extend(tool_results)
    print("  run %d: echo a1: content=%dB reasoning=%dB tool_calls=%d (%s)" % (
        run, len(a1.get("content") or ""), len(a1.get("reasoning_content") or ""),
        len(a1.get("tool_calls") or []), args.echo))

    # the side requests displace the conversation (one slot: it is parked whole)
    for s in range(args.side):
        cs = chat(base, [{"role": "system", "content": SIDE_SYSTEM},
                         {"role": "user", "content": SIDE_USER}],
                  max_tokens=8, token=args.token, timeout=args.timeout)["choices"][0]
        print("  run %d: side request %d: %r" % (run, s + 1, ((cs.get("message") or {}).get("content") or "")[:40]))

    # turn 2 (the resume: live end if no side request, park round trip if one)
    msgs.append({"role": "user", "content": turn2_user(args.mode)})
    r2 = chat(base, msgs, tools=tools, max_tokens=args.max_tokens,
              tool_choice=args.tool_choice, token=args.token, timeout=args.timeout)
    c2 = r2["choices"][0]
    m2 = c2.get("message") or {}
    out["tel"]["t2"] = telemetry(r2, c2)
    pt1, ct1 = out["tel"]["t1"][0], out["tel"]["t1"][1]
    out["resume"] = resume_verdict(pt1, ct1, out["tel"]["t2"][2])
    stored = None if pt1 is None or ct1 is None else pt1 + ct1
    print("  run %d: t2 resume: %s (reused=%s, stored conversation=%s)"
          % (run, out["resume"], out["tel"]["t2"][2], stored))
    if tool_mode:
        got, err = extract_tool_content(m2)
        if got is None:
            out["t2"] = ("no-tool", 0, [err, "text: %r" % (m2.get("content") or "")[:200]])
        else:
            out["t2"] = compare(canary, got)
    else:
        out["t2"] = compare(canary, extract_plain(m2))

    out["secs"] = round(time.time() - t0, 1)
    return out


def fmt_tel(tel):
    pt, ct, ru, dn, da, fr = tel
    return "pt=%s ct=%s reused=%s draft=%s/%s fin=%s" % (pt, ct, ru, dn, da, fr)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8080", help="server root (default: localhost:8080)")
    ap.add_argument("--runs", type=int, default=3, help="conversations to run (default 3)")
    ap.add_argument("--side", type=int, default=0, help="side requests between the turns (0: none; 1: park round trip)")
    ap.add_argument("--echo", choices=["full", "stub"], default="full",
                    help="turn 1 reply echoed back for turn 2: full (default, real-client shape) or stub (old short echo)")
    ap.add_argument("--canary-kb", type=int, default=4, help="canary size in KiB (default 4)")
    ap.add_argument("--mode", choices=["tool", "plain"], default="tool",
                    help="tool: turn 2 re-emits via write_file (default); plain: in the reply body")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--tool-choice", default=None, help="pass through to the API, e.g. required")
    ap.add_argument("--token", default=None, help="API key (or set HUNT_TOKEN)")
    ap.add_argument("--timeout", type=int, default=3600, help="per-request timeout in seconds")
    ap.add_argument("--tag", default="", help="label printed with the summary (e.g. base-park)")
    ap.add_argument("--wait", type=int, default=300, help="seconds to wait for /health (default 300)")
    ap.add_argument("--selftest", action="store_true", help="run the offline logic check and exit")
    args = ap.parse_args()
    import os
    if args.token is None:
        args.token = os.environ.get("HUNT_TOKEN")

    if args.selftest:
        selftest()
        return

    # wait for the server
    deadline = time.time() + args.wait
    while True:
        try:
            h = http_json(args.base_url.rstrip("/") + "/health", timeout=5)
            break
        except SystemExit as e:
            if time.time() > deadline:
                raise
            sys.stderr.write("waiting for %s/health ... (%s)\n" % (args.base_url, str(e).split("\n")[0][:80]))
            time.sleep(5)
    print("server ok: %s  (%s)" % (args.base_url, json.dumps(h).strip()[:120]))
    print("arm: tag=%s runs=%d side=%d mode=%s canary=%dKiB\n" %
          (args.tag or "-", args.runs, args.side, args.mode, args.canary_kb))

    results = []
    for run in range(1, args.runs + 1):
        out = run_one(args, run)
        results.append(out)
        for turn in ("t1", "t2"):
            st, bad, snips = out[turn]
            print("run %d %s: %s%s" % (run, turn, st, (" bad=%d" % bad) if bad else ""))
            for s in snips[:5]:
                print("      %s" % s)
        print("  t1: %s\n  t2: %s\n  (%.1fs)" % (fmt_tel(out["tel"]["t1"]), fmt_tel(out["tel"]["t2"]), out["secs"]))

    print("\n%-5s %-5s %-12s %-12s %-10s %-11s %-10s" %
          ("run", "side", "t1", "t2", "resume", "t1_reused", "t2_reused"))
    ok = True
    for out in results:
        t1 = out["t1"][0]
        t2 = out["t2"][0]
        ok = ok and t1 in ("pass", "pass-ws") and t2 in ("pass", "pass-ws")
        print("%-5d %-5d %-12s %-12s %-10s %-11s %-10s" %
              (out["run"], out["side"], t1, t2, out["resume"],
               out["tel"]["t1"][2], out["tel"]["t2"][2]))
    resumed = [o for o in results if o["resume"] in ("live-end", "prompt-end")]
    print("\n%s (tag=%s)" % ("ALL MATCH" if ok else "MISMATCHES FOUND", args.tag or "-"))
    if ok and not resumed:
        print("WARNING: no run resumed (t2_reused was 0 or absent) — the arm tested a cold")
        print("re-prefill, not the resume path. Inconclusive; see the echo line above.")
        sys.exit(2)
    if ok and len(resumed) < len(results):
        print("WARNING: %d of %d run(s) did not resume; their matches are trivial."
              % (len(results) - len(resumed), len(results)))
    sys.exit(0 if ok else 1)


def selftest():
    c1 = make_canary(1, 2)
    assert make_canary(1, 2) == c1, "canary not deterministic"
    assert make_canary(2, 2) != c1, "canary does not vary with run"
    assert len(c1) >= 2000, "canary too small"
    assert "359" in c1 and "cam" in c1, "canary lost its confusables"

    st, bad, snips = compare(c1, c1)
    assert st == "pass" and bad == 0, (st, bad)
    st, bad, snips = compare(c1, c1 + " ")
    assert st == "pass-ws", st
    i = c1.index("cam")
    corrupted = c1[:i] + "359" + c1[i + 3:]
    st, bad, snips = compare(c1, corrupted)
    assert st == "fail" and bad >= 3 and len(snips) >= 1, (st, bad, snips)
    assert any("@%d" % i in s for s in snips), snips

    msg = {"content": None, "tool_calls": [{
        "id": "x", "type": "function",
        "function": {"name": "write_file",
                     "arguments": json.dumps({"path": "/tmp/step2.txt", "content": c1})}}]}
    got, err = extract_tool_content(msg)
    assert err is None and got == c1, (err, got and got[:40])
    msg2 = {"content": None, "tool_calls": [
        {"function": {"name": "other", "arguments": "{}"}}]}
    got, err = extract_tool_content(msg2)
    assert got is None and err, (got, err)

    plain = "noise <CANARY>\n" + c1 + "\n</CANARY> tail"
    assert extract_plain({"content": plain}) == c1, "plain extraction"

    # full echo: content, reasoning and the tool call verbatim, plus a tool result
    m = {"content": "saved", "reasoning_content": "think",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "write_file", "arguments": '{"a": 1}'}},
                        {"id": None}]}  # the nameless entry is dropped
    a1, results = build_echo(m, "full")
    assert a1["content"] == "saved" and a1["reasoning_content"] == "think"
    assert a1["tool_calls"] == [{"id": "c1", "type": "function",
                                 "function": {"name": "write_file", "arguments": '{"a": 1}'}}], a1
    assert results == [{"role": "tool", "tool_call_id": "c1",
                        "name": "write_file", "content": "ok"}], results
    # no reasoning, no calls: just the content
    a1, results = build_echo({"content": "42"}, "full")
    assert a1 == {"role": "assistant", "content": "42"} and results == []
    # null content, no calls
    a1, results = build_echo({}, "full")
    assert a1 == {"role": "assistant", "content": ""}
    # stub: the old short echo, no results
    a1, results = build_echo(m, "stub")
    assert a1 == {"role": "assistant", "content": "saved"} and results == []

    # resume verdicts: pt1=3180, ct1=2781 (the observed production numbers)
    assert resume_verdict(3180, 2781, 5961) == "live-end"
    assert resume_verdict(3180, 2781, 5957) == "live-end"    # 4-token slack
    assert resume_verdict(3180, 2781, 5956) == "prompt-end"  # no live-end boundary hit
    assert resume_verdict(3180, 2781, 3175) == "prompt-end"  # the observed live-arm resume
    assert resume_verdict(3180, 2781, 0) == "none"
    assert resume_verdict(3180, 2781, 37) == "shallow=37"
    assert resume_verdict(None, None, None) == "no-tel"
    print("SELFTEST OK")


if __name__ == "__main__":
    main()
