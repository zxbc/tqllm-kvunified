// Scheduler fork instead of copy (KV-unified port, Phase 3): admission forks a request into a free slot from the
// idle slot's conversation at the longest shared kept position, instead of overwriting the parent's state. The
// parent's KV pages stay in the pool, so its next turn resumes without re-prefilling the shared prefix. Checks:
//   A  a long notes prompt              -> slot 0, cold;
//   A  rerun (x2, before B)             -> slot 0 in place (its own next request), the K/V cache dumped (dumpP);
//   B  the same notes, a new question   -> forks into slot 1 at A's kept position: its prefill reuses exactly that
//      position (zero re-prefilled shared positions);
//   A  rerun (after B)                  -> admission takes the idle conversation with the longest kept prefix of the
//      prompt: B's kept position covers A's prompt further than A's own, so the rerun forks B into a free slot. The
//      text still equals run 1 (the shared notes pages carry identical K/V) and the store's first pages are
//      byte-identical to the pre-branch dump (dumpQ, over the pages below A's kept position);
//   A2 A's next turn                    -> resumes at least at the kept position (the shared prefix is re-prefilled
//      nowhere);
//   C  a new conversation               -> an idle slot, cold; then evicted from the pool (kept state to the park);
//   C2 C's next turn                    -> resumes from the park (tier 2) at C's kept position.
// Model test: TQLLM_TEST_MODEL (a qwen35 GGUF), skipped without it (exit 77).
#include "scheduler.hpp"
#include "tqllm/model.hpp"
#include "tqllm/options.hpp"
#include "tqllm/tokenizer.hpp"

#include <fcntl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) \
    do { \
        if (!(c)) { \
            std::cout << "serve_kv_share: FAIL: "; \
            std::cout << __FILE__ << ":" << __LINE__ << " "; \
            std::printf(__VA_ARGS__); \
            std::printf("\n"); \
            ++fails; \
        } \
    } while (0)

// The engine thread's stderr around one or more submits (the kv_dump summary line, the scheduler's fork / admit lines)
struct ErrCapture {
    const std::string path;
    int saved = -1;
    explicit ErrCapture(const std::string & p) : path(p) {
        saved = ::dup(2);
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        ::dup2(fd, 2);
        ::close(fd);
    }
    ~ErrCapture() {
        ::dup2(saved, 2);
        ::close(saved);
    }
    std::string text() const {
        std::ifstream f(path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }
};

// "tqllm: kv_dump: <path> (N attention layers, P pages of G)" -> N, P, G
static bool dump_layout(const std::string & err, unsigned & layers, long long & pages, long long & pg) {
    const size_t p = err.rfind("(");  // the summary line's '(' (the dump path has none)
    if (p == std::string::npos) return false;
    return std::sscanf(err.c_str() + p, "(%u attention layers, %lld pages of %lld)", &layers, &pages, &pg) == 3;
}

// the slot the scheduler admitted the request into ("tqserve: admit key %zx -> slot %d, reuse %u of %zu")
static int admit_slot(const std::string & err) {
    const char * s = std::strstr(err.c_str(), " -> slot ");
    return s ? std::atoi(s + 9) : -1;
}

// "tqserve: slot %d forks slot %d's conversation at %u"
static bool fork_line(const std::string & err, int & to, int & from, unsigned & pos) {
    const char * s = std::strstr(err.c_str(), " forks slot ");
    if (!s) return false;
    const char * t = std::strstr(err.c_str(), "tqserve: slot ");
    if (!t) return false;
    return std::sscanf(t, "tqserve: slot %d forks slot %d's conversation at %u", &to, &from, &pos) == 3;
}

static std::vector<char> read_file(const std::string & path, bool & ok) {
    std::ifstream f(path, std::ios::binary);
    ok = bool(f);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main() {
    const char * model = std::getenv("TQLLM_TEST_MODEL");
    if (!model) { std::cout << "serve_kv_share: skipped (set TQLLM_TEST_MODEL)\n"; return 77; }
    const char * tokp = std::getenv("TQLLM_TEST_TOKENIZER");
    // The kept-state grid: chunk width pinned by ubatch, kTail 64 (the engine's constants; the runs must take the same
    // prefill path, so the live-timed crossover is pinned too).
    constexpr uint32_t ctx = 8192, chunk = 384, kTail = 64, page = 256;
    const int notes = std::atoi(std::getenv("TQLLM_SERVE_NOTES") ? std::getenv("TQLLM_SERVE_NOTES") : "420");
    const int cnotes = std::atoi(std::getenv("TQLLM_SERVE_NOTES_C") ? std::getenv("TQLLM_SERVE_NOTES_C") : "300");
    // fork / admit lines for the checks below, the old prefill dispatch for identical numbers across runs
    setenv("TQLLM_KV_SHARE", "on", 1);  // the flag under test (default off: admission takes the park path instead)
    setenv("TQLLM_DEBUG", "prefill_path:old,park", 1);
    try {
        tqllm::Tokenizer tok;
        tok.load(tokp ? tokp : model);
        std::string notes_text, cnotes_text;
        for (int i = 0; i < notes; ++i)
            notes_text += "Note " + std::to_string(i) + ": shipment " + std::to_string(i * 37 % 101) + " left depot " +
                          std::to_string(i % 7) + ".\n";
        for (int i = 0; i < cnotes; ++i)
            cnotes_text += "Record " + std::to_string(i) + ": vessel " + std::to_string(i * 31 % 97) + " arrived at berth " +
                           std::to_string(i % 5) + ".\n";
        const std::string A = "user\nHere are notes:\n" + notes_text + "Which depot shipped the most? Answer in two sentences.\n\n";
        const std::string B = "user\nHere are notes:\n" + notes_text + "How many notes mention depot 3? Answer with one number.\n\n";
        const std::string C = "user\nHarbor records:\n" + cnotes_text + "How many records mention berth 4? Answer with one number.\n\n";
        const auto qA = tok.encode(A), qB = tok.encode(B), qC = tok.encode(C);
        const uint32_t P_A = uint32_t(qA.size()), P_B = uint32_t(qB.size()), P_C = uint32_t(qC.size());
        const uint32_t snap_A = (P_A - kTail) / chunk * chunk, snap_B = (P_B - kTail) / chunk * chunk,
                       snap_C = (P_C - kTail) / chunk * chunk;
        std::cout << "serve_kv_share: prompts A " << P_A << ", B " << P_B << ", C " << P_C << " tokens; kept positions A "
                  << snap_A << ", B " << snap_B << ", C " << snap_C << " (fork gain " << tqserve::kShareGain << ")\n";
        if (snap_A < tqserve::kShareGain) {
            std::cout << "serve_kv_share: FAIL: the kept position " << snap_A << " is below the fork gain; try TQLLM_SERVE_NOTES > "
                      << notes << "\n";
            return 1;
        }
        if (snap_C == snap_A || snap_C == snap_B) {
            std::cout << "serve_kv_share: FAIL: C's kept position " << snap_C << " equals A's or B's; try TQLLM_SERVE_NOTES_C != "
                      << cnotes << "\n";
            return 1;
        }
        tqllm::EngineOptions o;
        o.kv_store = "paged";
        o.kv = "bf16";
        o.kv_host = 0;
        o.ubatch = int(chunk);
        o.fit_min_ctx = ctx;
        tqllm::Model m(model, tokp ? tokp : model, ctx, 3, o);
        tqserve::Scheduler sched(tok, m, ctx);
        const std::string tag = "tqllm_share_" + std::to_string(::getpid()) + "_";
        const std::string dumpP = (std::filesystem::temp_directory_path() / (tag + "parent_before.bin")).string();
        const std::string dumpQ = (std::filesystem::temp_directory_path() / (tag + "parent_after.bin")).string();
        const std::string errA = (std::filesystem::temp_directory_path() / (tag + "err_a.txt")).string();
        const std::string errB = (std::filesystem::temp_directory_path() / (tag + "err_b.txt")).string();
        const std::string errC = (std::filesystem::temp_directory_path() / (tag + "err_c.txt")).string();
        auto req = [](const std::string & text) {
            tqserve::ChatRequest r;
            r.prompt_text = text;
            r.chat = false;
            r.max_tokens = 64;
            return r;
        };
        // A: the first request takes slot 0 cold
        {
            ErrCapture cap(errA);
            auto r = sched.submit(req(A));
            CHECK(r.error.empty(), "A failed: %s", r.error.c_str());
            CHECK(r.text.size() > 0, "A produced no text");
            CHECK(r.reused == 0, "A is a cold prefill (reused %u)", r.reused);
            CHECK(admit_slot(cap.text()) == 0, "A lands in slot 0");
        }
        const tqserve::DecodeResult out1 = sched.submit(req(A));  // same request: the conversation's own next request
        CHECK(out1.error.empty(), "A rerun failed: %s", out1.error.c_str());
        // A rerun with the dump: the parent's pages before the branch (its prefill reuses the kept position and writes
        // nothing below it)
        tqserve::DecodeResult out1b;
        {
            setenv("TQLLM_KV_DUMP", dumpP.c_str(), 1);
            {
                ErrCapture cap(errB);
                out1b = sched.submit(req(A));
            }
            unsetenv("TQLLM_KV_DUMP");
        }
        CHECK(out1b.error.empty(), "A rerun (dump) failed: %s", out1b.error.c_str());
        if (out1b.text != out1.text) { std::cout << "serve_kv_share: FAIL: the parent's rerun differs\n"; return 1; }
        CHECK(out1b.reused == snap_A, "A's rerun reuses the kept position (reused %u, kept %u)", out1b.reused, snap_A);
        unsigned A_layers;
        long long A_pages, A_pg;
        {
            std::ifstream fe(errB, std::ios::binary);  // the dump's summary line (read the file; ErrCapture would truncate it)
            const std::string err{std::istreambuf_iterator<char>(fe), std::istreambuf_iterator<char>()};
            CHECK(dump_layout(err, A_layers, A_pages, A_pg), "the kv_dump summary is missing from %s", err.c_str());
        }
        CHECK(A_pages == int64_t(ctx / page), "the store holds one page per %lld positions of the context (%lld pages)", page, A_pages);
        // B: a branch of A (the same notes, a new question): the admission forks it into a free slot at A's kept
        // position instead of overwriting slot 0
        tqserve::DecodeResult outB;
        int b_to = -1, b_from = -1;
        unsigned b_at = 0;
        {
            ErrCapture cap(errB);
            outB = sched.submit(req(B));
            CHECK(fork_line(cap.text(), b_to, b_from, b_at), "the admission forked B (no 'forks' line in %s)", cap.text().c_str());
            CHECK(admit_slot(cap.text()) == b_to, "B's admitted slot is the fork's branch");
        }
        CHECK(outB.error.empty(), "B failed: %s", outB.error.c_str());
        CHECK(b_from == 0 && b_to == 1, "B forks from slot 0 into slot 1 (from %d to %d)", b_from, b_to);
        CHECK(b_at == snap_A, "the fork is at A's kept position (%u, kept %u)", b_at, snap_A);
        CHECK(outB.reused == snap_A, "B's prefill reuses exactly the shared prefix (reused %u)", outB.reused);
        CHECK(m.prefill_reused(1) == snap_A, "the branch slot's engine counter agrees (prefill_reused %u)", m.prefill_reused(1));
        // A again, with the dump: the store holding A's rerun after the branch's runs (slot 0 in place, or a fork of
        // the highest-reuse idle conversation: either way its pages below the kept position are the notes' K/V)
        tqserve::DecodeResult out3;
        {
            setenv("TQLLM_KV_DUMP", dumpQ.c_str(), 1);
            {
                ErrCapture cap(errB);
                out3 = sched.submit(req(A));
            }
            unsetenv("TQLLM_KV_DUMP");
        }
        CHECK(out3.error.empty(), "A rerun 3 (dump) failed: %s", out3.error.c_str());
        if (out3.text != out1.text) { std::cout << "serve_kv_share: FAIL: the parent's output changed after the branch\n"; return 1; }
        CHECK(out3.reused >= snap_A, "A's rerun reuses at least the kept position (reused %u, kept %u)", out3.reused, snap_A);
        bool okP, okQ;
        const std::vector<char> P = read_file(dumpP, okP), Q = read_file(dumpQ, okQ);
        CHECK(okP && okQ, "both dumps were written");
        if (okP && okQ) {
            CHECK(P.size() == Q.size(), "the dumps differ in size (%zu vs %zu)", P.size(), Q.size());
            if (P.size() == Q.size()) {
                const uint64_t den = 2ull * A_layers * uint64_t(A_pages) * uint64_t(A_pg);
                const uint64_t R = P.size() / den;  // the K / V row bytes (2 x head_dim for bf16)
                CHECK(den && P.size() % den == 0 && R % 2 == 0 && R >= 64 && R <= 65536,
                      "implausible dump layout (%zu bytes, %u layers, %lld pages of %lld, row %llu)", P.size(), A_layers, A_pages,
                      A_pg, (unsigned long long)R);
                const uint64_t Fpages = (snap_A + page - 1) / page;  // the pages the fork shares with the parent
                CHECK(Fpages <= uint64_t(A_pages), "the shared pages exceed the store");
                uint64_t diff = 0, shown = 0;
                for (uint64_t b = 0; b < 2ull * A_layers; ++b) {
                    const uint64_t off = b * uint64_t(A_pages) * uint64_t(A_pg) * R;
                    for (uint64_t i = 0; i < Fpages * uint64_t(A_pg) * R; ++i)
                        if (P[off + i] != Q[off + i]) {
                            if (shown < 8) std::cout << "serve_kv_share: dumps differ at block " << b << " offset " << off + i << "\n";
                            ++diff, ++shown;
                        }
                }
                CHECK(diff == 0, "the branch changed the parent's shared pages (%llu bytes differ in the first %llu pages of each block)",
                      (unsigned long long)diff, (unsigned long long)Fpages);
                std::cout << "serve_kv_share: the parent's shared pages are byte-identical after the branch (" << Fpages
                          << " pages of each of " << 2 * A_layers << " blocks, row " << R << " bytes)\n";
            }
        }
        // A2: the main chat's next turn: its prompt extends A, so it reuses at least the kept position (the shared
        // prefix [0, snap_A) is re-prefilled nowhere)
        const std::string A2 = A + out1.text + "Why did that depot ship the most? Answer in one sentence.\n\n";
        {
            auto r = sched.submit(req(A2));
            CHECK(r.error.empty(), "A2 failed: %s", r.error.c_str());
            CHECK(r.reused >= snap_A, "the main chat's next turn re-prefills the shared prefix (reused %u, kept %u)", r.reused,
                  snap_A);
            std::cout << "serve_kv_share: A2 reused " << r.reused << " of " << r.prompt_tokens << " prompt tokens\n";
        }
        // C: a new conversation in the remaining idle slot, then evicted from the pool (kept state to the park)
        tqserve::DecodeResult outC;
        int c_slot = -1;
        {
            ErrCapture cap(errC);
            outC = sched.submit(req(C));
            c_slot = admit_slot(cap.text());
        }
        CHECK(outC.error.empty(), "C failed: %s", outC.error.c_str());
        CHECK(outC.reused == 0, "C is a cold prefill (reused %u)", outC.reused);
        CHECK(c_slot >= 0, "C's admitted slot is known");
        std::cout << "serve_kv_share: C in slot " << c_slot << ", evicting it from the pool\n";
        std::string evict_error;
        sched.on_engine([&](tqllm::Model & mm) {
            try {
                mm.evict_slot(c_slot);
            } catch (const std::exception & e) {
                evict_error = e.what();
            }
            return 0;
        });
        CHECK(evict_error.empty(), "evicting C's slot failed: %s", evict_error.c_str());
        // C2: C's next turn: the slot's pages are back in the pool, so the resume must come from the park (tier 2)
        const std::string C2 = C + outC.text + "Which berth was the busiest? Answer in one sentence.\n\n";
        uint32_t before[3];
        for (int s = 0; s < 3; ++s) before[s] = m.prefill_reused(s);
        {
            auto r = sched.submit(req(C2));
            CHECK(r.error.empty(), "C2 failed: %s", r.error.c_str());
            CHECK(r.reused == snap_C, "C2 resumes from the park at C's kept position (reused %u, kept %u)", r.reused, snap_C);
        }
        int resumed = -1;
        for (int s = 0; s < 3; ++s)
            if (m.prefill_reused(s) == snap_C && before[s] != snap_C) {
                CHECK(resumed < 0, "two slots resumed at C's kept position");
                resumed = s;
            }
        CHECK(resumed >= 0, "no slot resumed C from the park (engine counters %u %u %u, kept %u)", m.prefill_reused(0),
              m.prefill_reused(1), m.prefill_reused(2), snap_C);
        std::cout << "serve_kv_share: C2 resumed in slot " << resumed << " from the park at " << snap_C << "\n";
        std::cout << (fails ? "serve_kv_share: FAIL\n" : "serve_kv_share: OK\n");
        std::remove(dumpP.c_str());
        std::remove(dumpQ.c_str());
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::cout << "serve_kv_share: FAIL: " << e.what() << "\n";
        return 1;
    }
}
