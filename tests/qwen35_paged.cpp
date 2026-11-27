// Paged KV vs flat KV (KV-unified port, Phase 1): the same prompt and the same greedy continuation must give the same
// tokens with --kv-store flat and with --kv-store paged (the attention kernels read the pool's per-position pages
// instead of one flat row arena). The prompt spans several 256-position pages. KV format: TQLLM_KV (default bf16; the
// two runs share it). Model test: TQLLM_TEST_MODEL (a qwen35 GGUF), TQLLM_TEST_TOKENIZER (optional: the model file);
// skipped without them (exit 77).
#include "tqllm/model.hpp"
#include "tqllm/options.hpp"
#include "tqllm/tokenizer.hpp"
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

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
    const char * kvfmt = std::getenv("TQLLM_KV");
    const std::string kv = kvfmt ? kvfmt : "bf16";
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
        {  // flat reference (the two runs must share the KV format)
            tqllm::EngineOptions of; of.kv_store = "flat"; of.kv = kv; of.kv_host = 0;
            tqllm::Model mf(model, tokp ? tokp : model, 1024, 1, of);
            ref = run(mf, p1, count);
        }
        if (ref.empty()) { std::cout << "qwen35_paged: FAIL: the flat run produced no tokens\n"; return 1; }
        {  // paged: the same prompt must give the same tokens
            tqllm::EngineOptions o; o.kv_store = "paged"; o.kv = kv; o.kv_host = 0;
            tqllm::Model m(model, tokp ? tokp : model, 1024, 1, o);
            got = run(m, p1, count);
        }
        std::cout << "qwen35_paged: KV " << kv << ": " << p1.size() << " prompt tokens (" << p1.size() / 256 + 1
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
