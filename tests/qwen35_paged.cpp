// Paged KV vs flat KV (KV-unified port, Phase 1): the same prompt and the same greedy continuation must give the same
// tokens with --kv-store flat and with --kv-store paged (the attention kernels read the pool's per-position pages
// instead of one flat row arena). The prompt spans several 256-position pages. KV format: TQLLM_KV (default bf16; the
// two runs share it). Model test: TQLLM_TEST_MODEL (a qwen35 GGUF), TQLLM_TEST_TOKENIZER (optional: the model file);
// skipped without them (exit 77). TQLLM_TEST_DRAFTER (a DFlash2 GGUF) + TQLLM_TEST_DRAFT_VOCAB (optional) run the
// comparison with tree verify: the drafter's tree blocks are verified against the paged page tables, not one flat row
// arena.
#include "tqllm/model.hpp"
#include "tqllm/options.hpp"
#include "tqllm/tokenizer.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

// Byte-compares the two TQLLM_KV_DUMP dumps: same layout on both sides ([attn layer][side K/V][page][position][record]),
// so the first differing byte localises where paged and flat disagree. Offsets are raw: the kv_dump stderr line on each
// run carries the geometry (layers, pages, rows) to decode them.
static void diff_kv(const std::string & fa, const std::string & fb) {
    std::ifstream A(fa, std::ios::binary), B(fb, std::ios::binary);
    if (!A || !B) {
        std::cout << "qwen35_paged: KV dump: a dump file is missing (TQLLM_KV_DUMP off?)\n";
        return;
    }
    std::vector<char> a((std::istreambuf_iterator<char>(A)), {}), b((std::istreambuf_iterator<char>(B)), {});
    std::cout << "qwen35_paged: KV dump: flat " << a.size() << " B, paged " << b.size() << " B\n";
    if (a.size() != b.size()) {
        std::cout << "qwen35_paged: KV dump: FAIL: the dumps differ in size\n";
        return;
    }
    size_t shown = 0, total = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) continue;
        ++total;
        if (shown < 8)
            std::cout << "qwen35_paged: KV dump: differ at offset " << i << ": flat " << (int)(unsigned char)a[i]
                      << ", paged " << (int)(unsigned char)b[i] << "\n";
        ++shown;
    }
    std::cout << "qwen35_paged: KV dump: " << total << " of " << a.size() << " bytes differ\n";
}

static std::vector<uint32_t> run(tqllm::Model & m, const std::vector<uint32_t> & in, uint32_t count) {
    m.select_slot(0);
    m.spec_begin(in, count, 3);
    while (m.spec_advance()) {}
    return m.spec_finish();
}

int main() {
    const char * model = std::getenv("TQLLM_TEST_MODEL");
    if (!model) { std::cout << "qwen35_paged: skipped (set TQLLM_TEST_MODEL)\n"; return 77; }
    const char * tokp = std::getenv("TQLLM_TEST_TOKENIZER");
    const char * drafter = std::getenv("TQLLM_TEST_DRAFTER");
    const char * dvocab = std::getenv("TQLLM_TEST_DRAFT_VOCAB");
    const char * kvfmt = std::getenv("TQLLM_KV");
    const std::string kv = kvfmt ? kvfmt : "bf16";
    // The two runs must start from bit-identical hidden states, or the test compares paged-vs-flat through a wedge:
    // the prefill GEMM path is picked by live timing (calibrate_prefill) and the prefill chunk by free memory, and
    // the flat and the paged engine free slightly different amounts. Pin both to deterministic values.
    if (!std::getenv("TQLLM_DEBUG")) setenv("TQLLM_DEBUG", "prefill_path:old", 1);
    try {
        tqllm::Tokenizer tok;
        tok.load(tokp ? tokp : model);
        std::string notes;
        for (int i = 0; i < 60; ++i)
            notes += "Note " + std::to_string(i) + ": shipment " + std::to_string(i * 37 % 101) + " left depot " +
                     std::to_string(i % 7) + ".\n";
        const std::string prompt = "user\nHere are notes:\n" + notes + "Which depot shipped the most? Answer in two sentences.\n\n";
        const auto p1 = tok.encode(prompt);
        if (p1.size() <= 256) { std::cout << "qwen35_paged: FAIL: the prompt is only " << p1.size() << " tokens (needs > 256 to span pages)\n"; return 1; }
        const uint32_t count = 48;
        std::vector<uint32_t> ref, got;
        const std::string tag = "tqllm_paged_" + std::to_string(::getpid()) + "_";
        const std::string dfl = (std::filesystem::temp_directory_path() / (tag + "flat.bin")).string();
        const std::string dpg = (std::filesystem::temp_directory_path() / (tag + "paged.bin")).string();
        setenv("TQLLM_KV_DUMP", dfl.c_str(), 1);  // every prefill dumps the whole K/V cache
        {  // flat reference (the two runs must share the KV format)
            tqllm::EngineOptions of; of.kv_store = "flat"; of.kv = kv; of.kv_host = 0; of.ubatch = 1024;
            if (drafter) of.draft_model = drafter;
            if (dvocab) of.draft_vocab = dvocab;
            tqllm::Model mf(model, tokp ? tokp : model, 1024, 1, of);
            ref = run(mf, p1, count);
        }
        if (ref.empty()) { std::cout << "qwen35_paged: FAIL: the flat run produced no tokens\n"; return 1; }
        setenv("TQLLM_KV_DUMP", dpg.c_str(), 1);
        {  // paged: the same prompt must give the same tokens
            tqllm::EngineOptions o; o.kv_store = "paged"; o.kv = kv; o.kv_host = 0; o.ubatch = 1024;
            if (drafter) o.draft_model = drafter;
            if (dvocab) o.draft_vocab = dvocab;
            tqllm::Model m(model, tokp ? tokp : model, 1024, 1, o);
            got = run(m, p1, count);
        }
        unsetenv("TQLLM_KV_DUMP");
        diff_kv(dfl, dpg);  // after the last prefill: what the decode actually saw
        std::cout << "qwen35_paged: KV " << kv << (drafter ? " (tree verify)" : "") << ": " << p1.size()
                  << " prompt tokens (" << p1.size() / 256 + 1
                  << " pages of 256), " << got.size() << " generated tokens:";
        for (size_t i = 0; i < got.size(); ++i) std::cout << ' ' << got[i];
        std::cout << "\n";
        if (ref != got) {
            std::cout << "qwen35_paged: FAIL: the paged tokens differ from the flat ones\n";
            for (size_t i = 0; i < got.size() && i < ref.size(); ++i)
                if (got[i] != ref[i]) { std::cout << "qwen35_paged: first difference at token " << i << ": flat " << ref[i] << ", paged " << got[i] << "\n"; break; }
            return 1;
        }
        std::cout << "qwen35_paged: OK: paged and flat give identical tokens\n";
        return 0;
    } catch (const std::exception & e) {
        std::cout << "qwen35_paged: FAIL: " << e.what() << "\n";
        return 1;
    }
}
