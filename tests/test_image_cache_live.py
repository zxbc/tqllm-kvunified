"""Opt-in real-server check of the prompt cache's image keys (a vision build: --mmproj FILE, --prompt-cache on, --np 1).

Why: an image is nx * ny copies of the image-pad token, so a cache keyed on token ids cannot tell two images of the
same grid apart. The cache now also keeps, per kept state, the images its prefix was built from (placeholder position,
grid, fingerprint of the encoded bytes) and resumes a turn only when the request's images match. This script measures
that on a running server:

  1. text turn 1                cold: nothing reused
  2. text turn 2 (follow-up)    warm: the prefix is reused
  3. image A turn 1             cold: nothing reused (the image answers which half is red)
  4. image A turn 2             warm: the prefix, the image included, is reused; much faster than 3
  5. image B, same grid         cold: nothing reused, and the answer follows B (not A)
  6. image B turn 2             warm: B's own state is reusable too
  7. image A re-encoded         cold: other bytes, same pixels, another fingerprint (documented cost, not a bug)

Start the server with the cache decision on stderr:

  TQLLM_DEBUG=pcimg tqserve --model FILE --mmproj FILE --prompt-cache on --np 1 --port 8086 ...
  TQLLM_DEBUG=pcimg python3 tools/launch/tqllm.py launch opencode     # or let the launcher pass the flag through

then

  TQSERVE_TEST_URL=http://127.0.0.1:8086 python3 tests/test_image_cache_live.py

Exit code: 0 every check passed, 1 a check failed, 2 the server cannot run the check (no vision build, no prompt
cache, or a build without timings.prompt_reused).
"""
import base64
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

URL = os.environ.get("TQSERVE_TEST_URL", "").rstrip("/")
MAX_TOKENS = 24


# ---- a PNG from raw RGB rows, stdlib only (the server takes data: URIs) -----------------------------------------
def _chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def png(w, h, left, right, level=6, text=None):
    """A w x h image: the left half `left`, the right half `right` (RGB tuples). `text`: an extra tEXt chunk, which
    changes the encoded bytes but not the pixels (the re-encoding case)."""
    row = b"\x00" + bytes(left) * (w // 2) + bytes(right) * (w - w // 2)
    out = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    if text:
        out += _chunk(b"tEXt", text)
    return out + _chunk(b"IDAT", zlib.compress(row * h, level)) + _chunk(b"IEND", b"")


def data_uri(image):
    return "data:image/png;base64," + base64.b64encode(image).decode()


RED, BLUE = (220, 20, 20), (20, 20, 220)
IMAGE_A = png(448, 448, RED, BLUE)                                  # red left, blue right
IMAGE_B = png(448, 448, BLUE, RED)                                  # blue left, red right
IMAGE_A_REENCODED = png(448, 448, RED, BLUE, level=1, text=b"Comment\x00same pixels")  # same picture, other bytes


# ---- the requests ----------------------------------------------------------------------------------------------
def ask(msgs, max_tokens=MAX_TOKENS):
    body = {"model": "x", "max_tokens": max_tokens, "temperature": 0, "messages": msgs,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            m = json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:1200]
        raise SystemExit("the server refused the request (%d):\n%s\n\nAn image request needs a vision build "
                         "(--mmproj FILE) and --prompt-cache on." % (e.code, detail))
    except urllib.error.URLError as e:
        raise SystemExit("cannot reach %s: %s" % (URL, e.reason))
    wall = time.time() - t0
    t = m.get("timings") or {}
    if "prompt_reused" not in t:
        raise SystemExit("this server does not report timings.prompt_reused: rebuild tqserve from this tree.")
    text = (m["choices"][0]["message"].get("content") or "").strip()
    prompt_n, reused, ms = int(t.get("prompt_n", 0)), int(t["prompt_reused"]), float(t.get("prompt_ms", 0.0))
    return {"text": text, "prompt_n": prompt_n, "reused": reused, "ms": ms, "wall": wall,
            "fresh_tps": (prompt_n - reused) * 1000.0 / ms if ms > 0 else 0.0}


def user(text, image=None):
    if image is None:
        return {"role": "user", "content": text}
    return {"role": "user", "content": [{"type": "text", "text": text},
                                        {"type": "image_url", "image_url": {"url": image}}]}


NONCE = "%08x" % int.from_bytes(os.urandom(4), "big")  # a fresh prompt per run: the cold turns stay cold


def document(topic, code, tokens=9000):
    """About `tokens` tokens of prose (English runs ~4 characters per token), ending with the fact the questions ask."""
    unit = ("The %s logs each shipment by date, port and weight; most entries repeat the same three carriers, "
            "and the clerks copy the pallet code onto every page by hand. " % topic)
    body = "Batch %s.\n" % NONCE + unit * max(1, tokens * 4 // len(unit))
    return body + "\nThe pallet code is %s.\n" % code


TEXT_DOC = document("inland freight archive", "5172")
IMAGE_DOC = document("harbour manifest ledger", "8841")
ASK_CODE = "\n\nQuestion: what is the pallet code? Answer with the number only."
ASK_HALF = "\n\nWhich half of the image is red, the left half or the right half? Answer with one word."


# ---- reporting -------------------------------------------------------------------------------------------------
checks = []


def check(ok, label, detail=""):
    checks.append((bool(ok), label))
    print("  %s %s%s" % ("PASS" if ok else "FAIL", label, (" - " + detail) if detail else ""))
    return ok


def show(tag, r):
    print("  %-26s prompt %6d tok  reused %6d  prefill %8.1f ms  fresh %6.0f tok/s  wall %6.2f s  | %s"
          % (tag, r["prompt_n"], r["reused"], r["ms"], r["fresh_tps"], r["wall"], r["text"][:48].replace("\n", " ")))
    return r


def main():
    if not URL:
        print(__doc__.strip())
        print("\nTQSERVE_TEST_URL is not set: nothing was run.")
        return 2
    print("tqllm prompt-cache image keys: %s" % URL)

    # 1-2: the harness and the cache without images
    print("\ntext conversation")
    t1 = show("1 text turn 1 (cold)", ask([user(TEXT_DOC + ASK_CODE)]))
    t2 = show("2 text turn 2 (warm)", ask([user(TEXT_DOC + ASK_CODE),
                                           {"role": "assistant", "content": t1["text"]},
                                           user(ASK_CODE)]))
    check(t1["reused"] == 0, "text turn 1 reuses nothing", "reused %d" % t1["reused"])
    check("5172" in t1["text"], "text turn 1 reads the pallet code", repr(t1["text"][:80]))
    check(t2["reused"] >= 0.8 * t2["prompt_n"], "text turn 2 reuses its prefix",
          "reused %d of %d" % (t2["reused"], t2["prompt_n"]))
    check(t2["ms"] < t1["ms"], "text turn 2 is faster than the cold turn", "%.0f ms vs %.0f ms" % (t2["ms"], t1["ms"]))

    # 3-4: the same image, re-sent in the history
    print("\nimage A (red left, blue right)")
    a_img = data_uri(IMAGE_A)
    a1 = show("3 image A turn 1 (cold)", ask([user(IMAGE_DOC + ASK_HALF, a_img)]))
    a2 = show("4 image A turn 2 (warm)", ask([user(IMAGE_DOC + ASK_HALF, a_img),
                                              {"role": "assistant", "content": a1["text"]},
                                              user(ASK_CODE)]))
    check(a1["reused"] == 0, "image turn 1 reuses nothing", "reused %d" % a1["reused"])
    check(a2["reused"] >= 0.8 * a2["prompt_n"], "image turn 2 reuses its prefix, image included",
          "reused %d of %d" % (a2["reused"], a2["prompt_n"]))
    check(a2["ms"] < 0.6 * a1["ms"], "image turn 2 is much faster than the cold turn",
          "%.0f ms vs %.0f ms" % (a2["ms"], a1["ms"]))
    check("left" in a1["text"].lower(), "image A is read as red on the left", repr(a1["text"][:80]))
    check("8841" in a2["text"], "image turn 2 still reads the ledger", repr(a2["text"][:80]))

    # 5-6: another image of the same grid (the same image-pad tokens)
    print("\nimage B (blue left, red right: same grid, the same tokens)")
    b_img = data_uri(IMAGE_B)
    b1 = show("5 image B turn 1 (cold)", ask([user(IMAGE_DOC + ASK_HALF, b_img)]))
    b2 = show("6 image B turn 2 (warm)", ask([user(IMAGE_DOC + ASK_HALF, b_img),
                                              {"role": "assistant", "content": b1["text"]},
                                              user(ASK_CODE)]))
    check(b1["reused"] == 0, "another image of the same grid reuses nothing (no K/V from image A)",
          "reused %d of %d" % (b1["reused"], b1["prompt_n"]))
    check("right" in b1["text"].lower(), "image B is read as red on the right", repr(b1["text"][:80]))
    check(b1["text"] != a1["text"], "the answer follows the image, not the reused state",
          "%r vs %r" % (a1["text"][:60], b1["text"][:60]))
    check(b2["reused"] >= 0.8 * b2["prompt_n"], "image B's own state is reusable",
          "reused %d of %d" % (b2["reused"], b2["prompt_n"]))

    # 7: the same pixels as A, other encoded bytes
    print("\nimage A re-encoded (same pixels, other bytes)")
    r = show("7 re-encoded A (cold)", ask([user(IMAGE_DOC + ASK_HALF, data_uri(IMAGE_A_REENCODED))]))
    check(r["reused"] == 0, "re-encoding costs a re-prefill (a known, harmless cost)",
          "reused %d of %d" % (r["reused"], r["prompt_n"]))
    check("left" in r["text"].lower(), "the re-encoded image is read as red on the left", repr(r["text"][:80]))

    failed = [label for ok, label in checks if not ok]
    print("\n%d checks, %d failed" % (len(checks), len(failed)))
    for label in failed:
        print("  FAILED: " + label)
    if failed:
        print("\nIf the warm turns reused nothing, check that the server runs with --prompt-cache on --np 1.")
        print("With TQLLM_DEBUG=pcimg on the server, each decision prints as\n"
              "  tqllm: prompt cache: N image(s) in the request, M kept; resume at POS (boundary)\n"
              "  tqllm: prompt cache: last-message boundary POS refused: image at POS: kept HASH NxM, request HASH NxM")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
