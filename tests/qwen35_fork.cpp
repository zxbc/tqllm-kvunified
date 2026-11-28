// Fork at the kept-turn boundary (KV-unified port, Phase 2): a branch slot forked from the parent slot at the
// parent's kept position shares the parent's KV pages and takes its recurrent state, so the branch's request
// resumes there and prefills only its own suffix. Checks:
//   - the branch's continuation of the parent's prompt equals the parent's output (the recurrent state at the
//     fork equals the linear run's state at that position, and the shared KV pages read back identical rows);
//   - a divergent tail on the branch equals a cold prefill of the same prompt in a third slot (the branch slot
//     is healthy and correct on its own tokens);
//   - the parent is untouched by the fork: its KV bytes, dumped before the fork and after all branch runs, are
//     unchanged, and its output on the same prompt is unchanged;
//   - forking at a position that is not kept throws.
// Model test: TQLLM_TEST_MODEL (a qwen35 GGUF), skipped without it (exit 77).
#include "tqllm/model.hpp"
#include "tqllm/options.hpp"
#include "tqllm/tokenizer.hpp"
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

static std::vector<uint32_t> run(tqllm::Model & m, int slot, const std::vector<uint32_t> & in, uint32_t count) {
    m.select_slot(slot);
    m.spec_begin(in, count, 0);
    while (m.spec_advance()) {}
    return m.spec_finish();
}

static bool same_bytes(const std::string & fa, const std::string & fb, size_t & diff, size_t & shown) {
    std::ifstream A(fa, std::ios::binary), B(fb, std::ios::binary);
    if (!A || !B) return false;
    std::vector<char> a((std::istreambuf_iterator<char>(A)), {}), b((std::istreambuf_iterator<char>(B)), {});
    if (a.size() != b.size()) { diff = a.size() < b.size() ? a.size() : b.size(); return false; }
    diff = shown = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) { if (shown < 8) std::cout << "qwen35_fork: dumps differ at offset " << i << ":\n"; ++diff, ++shown; }
    return diff == 0;
}

int main() {
    const char * model = std::getenv("TQLLM_TEST_MODEL");
    if (!model) { std::cout << "qwen35_fork: skipped (set TQLLM_TEST_MODEL)\n"; return 77; }
    const char * tokp = std::getenv("TQLLM_TEST_TOKENIZER");
    // The prefill chunk the kept state sits on (multiples of it from 0), at least 64 tokens before the end:
    // the same constants the engine uses (TQLLM_VERIFY_COLUMNS 16, kTail 64), with the chunk pinned by ubatch below.
    constexpr uint32_t chunk = 384, kTail = 64;
    const char * notesenv = std::getenv("TQLLM_FORK_NOTES");
    const int notes = notesenv ? std::atoi(notesenv) : 40;
    const int ctx = 2048, count = 64;
    // The runs must take identical GEMM paths: pin the prefill path rule (the live-timed crossover reads free
    // memory) and the chunk width.
    if (!std::getenv("TQLLM_DEBUG")) setenv("TQLLM_DEBUG", "prefill_path:old", 1);
    setenv("TQLLM_KV_SHARE", "on", 1);  // the fork path is opt-in (default off); fork_state refuses without it
    try {
        tqllm::Tokenizer tok;
        tok.load(tokp ? tokp : model);
        std::string notestext;
        for (int i = 0; i < notes; ++i)
            notestext += "Note " + std::to_string(i) + ": shipment " + std::to_string(i * 37 % 101) + " left depot " +
                         std::to_string(i % 7) + ".\n";
        const std::string prompt = "user\nHere are notes:\n" + notestext + "Which depot shipped the most? Answer in two sentences.\n\n";
        const auto A = tok.encode(prompt);
        const uint32_t P = uint32_t(A.size());
        // the kept position of a cold prefill of A (kept_state_at: the chunk grid, kTail before the end)
        const uint32_t snap = P > kTail ? (P - kTail) / chunk * chunk : 0;
        if (snap < chunk || P - snap < 128) {
            std::cout << "qwen35_fork: FAIL: prompt is " << P << " tokens, the kept position would be " << snap
                      << " (needs " << chunk << " <= snap and >= 128 tokens past it; try TQLLM_FORK_NOTES)\n";
            return 1;
        }
        std::cout << "qwen35_fork: prompt " << P << " tokens, kept position " << snap << " (context " << ctx
                  << ", " << ctx / 256 << " pages of 256)\n";
        tqllm::EngineOptions o; o.kv_store = "paged"; o.kv = "bf16"; o.kv_host = 0; o.ubatch = int(chunk);
        o.fit_min_ctx = ctx;  // the default 4096 makes the slot fitter shrink 3 x 2048 slots to one (ctx * np / 4096)
        tqllm::Model m(model, tokp ? tokp : model, ctx, 3, o);
        const std::string tag = "tqllm_fork_" + std::to_string(::getpid()) + "_";
        const std::string dumpP = (std::filesystem::temp_directory_path() / (tag + "parent_before.bin")).string();
        const std::string dumpQ = (std::filesystem::temp_directory_path() / (tag + "parent_after.bin")).string();
        // The parent's K/V cache around the fork: TQLLM_KV_DUMP is read on every prefill and dumps the active slot's
        // whole cache, so the variable is switched around the parent's runs only (the branch's prefills must not
        // overwrite a dump). dumpP is taken on a SECOND parent run, not the first: the first run's decode writes
        // [P, P+count) after its prefill, so a dump during the first prefill would diff that region against
        // unwritten pool memory while dumpQ already carries the second run's identical decode there.
        std::vector<uint32_t> out1 = run(m, 0, A, count);  // no dump: its decode lands after the prefill
        if (out1.empty()) { std::cout << "qwen35_fork: FAIL: the parent run produced no tokens\n"; return 1; }
        std::cout << "qwen35_fork: parent output (" << out1.size() << " tokens):";
        for (size_t i = 0; i < out1.size(); ++i) std::cout << ' ' << out1[i];
        std::cout << "\n";
        setenv("TQLLM_KV_DUMP", dumpP.c_str(), 1);  // after run 1b's prefill: the cache before the fork
        const auto out1b = run(m, 0, A, count);
        unsetenv("TQLLM_KV_DUMP");
        if (out1b != out1) { std::cout << "qwen35_fork: FAIL: the parent's rerun on the same prompt differs\n"; return 1; }
        // a position that is not kept must refuse the fork, without touching the branch slot
        try {
            m.fork_state(0, 2, snap + 7);
            std::cout << "qwen35_fork: FAIL: forking at a non-kept position did not throw\n";
            return 1;
        } catch (const std::invalid_argument & e) {
            std::cout << "qwen35_fork: non-kept fork refused: " << e.what() << "\n";
        }
        m.fork_state(0, 1, snap);
        std::cout << "qwen35_fork: forked slot 0 into slot 1 at " << snap << "\n";
        const auto out2 = run(m, 1, A, count);  // the branch resumes at snap and prefills only [snap, P)
        if (out2 != out1) {
            std::cout << "qwen35_fork: FAIL: the branch's continuation of the parent's prompt differs\n";
            for (size_t i = 0; i < out2.size() && i < out1.size(); ++i)
                if (out2[i] != out1[i]) { std::cout << "qwen35_fork: first difference at token " << i << ": parent " << out1[i]
                          << ", branch " << out2[i] << "\n"; break; }
            return 1;
        }
        std::cout << "qwen35_fork: branch output on the shared prompt is identical to the parent's\n";
        // the branch's own tail: the shared prefix, then a different question (a different prompt tail past snap)
        const auto tail = tok.encode("How many notes mention depot 3? Answer with one number.\n\n");
        std::vector<uint32_t> A2(A.begin(), A.begin() + snap);
        A2.insert(A2.end(), tail.begin(), tail.end());
        const auto out3 = run(m, 1, A2, count);
        const auto out4 = run(m, 2, A2, count);  // the cold reference: a fresh slot prefills A2 from position 0
        if (out3 != out4) {
            std::cout << "qwen35_fork: FAIL: the branch's own-tail output differs from the cold prefill\n";
            for (size_t i = 0; i < out3.size() && i < out4.size(); ++i)
                if (out3[i] != out4[i]) { std::cout << "qwen35_fork: first difference at token " << i << ": branch " << out3[i]
                          << ", cold " << out4[i] << "\n"; break; }
            return 1;
        }
        std::cout << "qwen35_fork: branch output on its own tail equals the cold prefill (" << out3.size() << " tokens)\n";
        // the parent after the fork: same prompt, same output (its state survived the fork and the branch's runs)
        setenv("TQLLM_KV_DUMP", dumpQ.c_str(), 1);  // after run 5's prefill: the cache after the fork and all branch runs
        const auto out5 = run(m, 0, A, count);
        unsetenv("TQLLM_KV_DUMP");
        if (out5 != out1) { std::cout << "qwen35_fork: FAIL: the parent's output changed after the fork\n"; return 1; }
        std::cout << "qwen35_fork: parent output after the fork is unchanged\n";
        const auto out6 = run(m, 0, A, count);  // one more full parent run: still healthy
        if (out6 != out1) { std::cout << "qwen35_fork: FAIL: the parent's third run differs\n"; return 1; }
        size_t diff = 0, shown = 0;
        if (!same_bytes(dumpP, dumpQ, diff, shown)) {
            std::cout << "qwen35_fork: FAIL: the parent's K/V cache changed around the fork (" << diff << " of "
                      << (shown ? "..." : "0") << " bytes differ)\n";
            return 1;
        }
        std::cout << "qwen35_fork: the parent's K/V cache is byte-identical before and after the fork\n";
        std::cout << "qwen35_fork: OK\n";
        return 0;
    } catch (const std::exception & e) {
        std::cout << "qwen35_fork: FAIL: " << e.what() << "\n";
        return 1;
    }
}
