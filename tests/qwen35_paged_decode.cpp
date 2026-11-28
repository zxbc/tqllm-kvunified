// Paged KV vs flat KV, direct decode path (KV-unified port, Phase 1 follow-up): step() is the
// single-token path for TQ3_4S / BF16 weights (attention_decode / attn_split_k) — the spec path
// (spec_begin / spec_advance, what serving and qwen35_paged use) verifies and never reaches it.
// Same prompt and greedy continuation: --kv-store flat and --kv-store paged must give the same
// tokens, and the run reports prefill / decode tok/s for both (the paged-vs-flat decode cost).
//
// The model's layer-0 FFN weights must be TQ3_4S or BF16: anything else makes step() take the
// verify(1) + commit(1) fallback (qwen35_forward.cpp), which is the path qwen35_paged already
// covers — the test refuses to measure that here (it would not exercise attn_split_k).
//
// The single-token path has no prefill GEMM to calibrate, so no TQLLM_DEBUG / ubatch pins are
// needed: both runs take the same arithmetic and must be bit-identical.
//
// Model test: TQLLM_TEST_MODEL (a qwen35 GGUF with TQ3_4S / BF16 weights), skipped without it
// (exit 77). TQLLM_PAGED_TOKENS: decode tokens (default 48); TQLLM_PAGED_NOTES: prompt notes
// (default 60, the 60-note pattern of qwen35_paged).
#include "tqllm/model.hpp"
#include "tqllm/options.hpp"
#include "tqllm/tokenizer.hpp"
#include "gguf.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
const char * type_name(uint32_t t) {
    switch (t) {
    case tqllm::GGML_TQ3_4S: return "TQ3_4S";
    case tqllm::GGML_BF16: return "BF16";
    case tqllm::GGML_Q8_0: return "Q8_0";
    case tqllm::GGML_IQ4_XS: return "IQ4_XS";
    case 0: return "absent";
    default: return "?";
    }
}

struct Run {
    std::vector<uint32_t> tokens;
    double prefill_s = 0, decode_s = 0;
};

// The direct single-token path: the prompt through step(), then greedy tokens. The last prompt
// token is sampled (matching Model::generate), so the decode loop starts at its next token.
// Times the prefill and the decode loop separately.
Run run(tqllm::Model & m, const std::vector<uint32_t> & in, uint32_t count) {
    using clock = std::chrono::steady_clock;
    Run r;
    m.select_slot(0);
    const size_t P = in.size();
    const auto t0 = clock::now();
    uint32_t next = 0;
    for (size_t i = 0; i < P; ++i)
        next = m.forward(in[i], (uint32_t)i, i + 1 == P);
    r.prefill_s = std::chrono::duration<double>(clock::now() - t0).count();
    r.tokens.push_back(next);
    const auto t1 = clock::now();
    for (uint32_t k = 1; k < count; ++k) {
        next = m.forward(next, (uint32_t)(P + k - 1), true);
        r.tokens.push_back(next);
    }
    r.decode_s = std::chrono::duration<double>(clock::now() - t1).count();
    return r;
}

double tok_s(const Run & r, size_t work, double s) { return s > 0 ? work / s : 0; }
}  // namespace

int main() {
    const char * model = std::getenv("TQLLM_TEST_MODEL");
    if (!model) { std::cout << "qwen35_paged_decode: skipped (set TQLLM_TEST_MODEL)\n"; return 77; }
    const char * tokp = std::getenv("TQLLM_TEST_TOKENIZER");
    const int notes = getenv("TQLLM_PAGED_NOTES") ? std::atoi(getenv("TQLLM_PAGED_NOTES")) : 60;
    const uint32_t count = getenv("TQLLM_PAGED_TOKENS") ? (uint32_t)std::atoi(getenv("TQLLM_PAGED_TOKENS")) : 48;
    try {
        // Probe guard: step() takes the direct path only when layer 0's FFN probe — w_gu (gate + up
        // cat) if both parts are present, else w_down — is TQ3_4S / BF16 (qwen35_forward.cpp step()).
        const auto f = tqllm::gguf_open(model);
        const auto ttype = [&f](const char * n) {
            const auto it = f.tensors.find(n);
            return it == f.tensors.end() ? 0u : it->second.type;
        };
        const uint32_t tg = ttype("blk.0.ffn_gate.weight"), tu = ttype("blk.0.ffn_up.weight"), td = ttype("blk.0.ffn_down.weight");
        const uint32_t probe = tg && tg == tu ? tg : td;
        if (probe != tqllm::GGML_TQ3_4S && probe != tqllm::GGML_BF16) {
            std::cout << "qwen35_paged_decode: FAIL: layer-0 FFN probe is " << type_name(probe) << " (ffn_gate " << type_name(tg)
                      << " / ffn_up " << type_name(tu) << " / ffn_down " << type_name(td)
                      << "): step() takes the verify(1) + commit(1) path, not attn_split_k — qwen35_paged covers that; "
                         "use a TQ3_4S / BF16 weights model here\n";
            return 1;
        }
        std::cout << "qwen35_paged_decode: layer-0 FFN probe " << type_name(probe) << ": the direct decode path (attn_split_k)\n";

        tqllm::Tokenizer tok;
        tok.load(tokp ? tokp : model);
        std::string text;
        for (int i = 0; i < notes; ++i)
            text += "Note " + std::to_string(i) + ": shipment " + std::to_string(i * 37 % 101) + " left depot " +
                    std::to_string(i % 7) + ".\n";
        const std::string prompt = "user\nHere are notes:\n" + text + "Which depot shipped the most? Answer in two sentences.\n\n";
        const auto p1 = tok.encode(prompt);
        if (p1.size() <= 256) { std::cout << "qwen35_paged_decode: FAIL: the prompt is only " << p1.size() << " tokens (needs > 256 to span pages)\n"; return 1; }
        uint32_t ctx = 1024;
        while (ctx < p1.size() + count + 64) ctx *= 2;
        auto run_store = [&](const char * store) {
            tqllm::EngineOptions o;
            o.kv_store = store;
            o.kv = "bf16";  // the direct decode path reads uncompressed KV only
            o.kv_host = 0;
            tqllm::Model m(model, tokp ? tokp : model, ctx, 1, o);
            std::cout << "qwen35_paged_decode: " << store << " fit: " << (m.fit_note().empty() ? "(defaults)" : m.fit_note()) << "\n";
            return run(m, p1, count);
        };
        const Run flat = run_store("flat");
        const Run paged = run_store("paged");
        const auto report = [&p1, count](const char * store, const Run & r) {
            std::cout << "qwen35_paged_decode: " << store << ": " << p1.size() << " prompt tokens, prefill "
                      << tok_s(r, p1.size(), r.prefill_s) << " tok/s (" << r.prefill_s << " s), decode " << count << " tokens, "
                      << tok_s(r, count > 1 ? count - 1 : 0, r.decode_s) << " tok/s (" << r.decode_s << " s)\n";
        };
        report("flat", flat);
        report("paged", paged);
        const double flat_tok = tok_s(flat, count > 1 ? count - 1 : 0, flat.decode_s), paged_tok = tok_s(paged, count > 1 ? count - 1 : 0, paged.decode_s);
        std::cout << "qwen35_paged_decode: decode " << count << " tokens: flat " << flat_tok << " tok/s, paged " << paged_tok
                  << " tok/s (paged " << (flat_tok > 0 ? paged_tok / flat_tok : 0.0) << "x flat)\n";
        for (size_t i = 0; i < flat.tokens.size(); ++i) std::cout << ' ' << flat.tokens[i];
        std::cout << "\n";
        if (flat.tokens != paged.tokens) {
            std::cout << "qwen35_paged_decode: FAIL: the paged tokens differ from the flat ones\n";
            for (size_t i = 0; i < flat.tokens.size() && i < paged.tokens.size(); ++i)
                if (flat.tokens[i] != paged.tokens[i]) { std::cout << "qwen35_paged_decode: first difference at token " << i << ": flat " << flat.tokens[i] << ", paged " << paged.tokens[i] << "\n"; break; }
            return 1;
        }
        std::cout << "qwen35_paged_decode: OK: paged and flat give identical tokens on the direct decode path\n";
        return 0;
    } catch (const std::exception & e) {
        std::cout << "qwen35_paged_decode: FAIL: " << e.what() << "\n";
        return 1;
    }
}
