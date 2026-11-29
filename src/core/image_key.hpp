#pragma once
// Prompt-cache image keys: which images a kept prompt prefix was built from.
//
// The prompt cache keys on token ids. An image contributes only nx * ny copies of the image-pad token, so two
// different images of the same grid produce the same tokens: a kept K/V state built from one must not serve the
// other. This key carries the image's placeholder position, grid and a hash of its encoded bytes; a kept prefix is
// reusable only when every image inside it matches (qwen35 pc_match, the park and the KV-share fork).
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace tqllm {

// One image of a prompt: `at` is the first prompt token of its placeholder run (the run is nx * ny tokens); `hash`
// fingerprints the encoded image bytes (0: unknown, which never matches a kept image).
struct ImageKey {
    uint32_t at = 0;
    int32_t nx = 0, ny = 0;
    uint64_t hash = 0;
};

inline bool operator==(const ImageKey & a, const ImageKey & b) {
    return a.at == b.at && a.nx == b.nx && a.ny == b.ny && a.hash == b.hash;
}
inline bool operator!=(const ImageKey & a, const ImageKey & b) { return !(a == b); }

// FNV-1a 64 over the encoded bytes and the decoded size. The same image re-sent by a client hashes the same; a
// re-encoded one (other bytes, same pixels) does not, which only costs a re-prefill.
inline uint64_t image_hash(const void * data, size_t bytes, int w, int h) {
    uint64_t v = 1469598103934665603ull;  // FNV offset basis
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < bytes; ++i) v = (v ^ p[i]) * 1099511628211ull;
    for (int x : {w, h})  // the decoded size: two files of the same bytes cannot differ, but keep the key self-contained
        for (int k = 0; k < 4; ++k) v = (v ^ uint8_t(uint32_t(x) >> (8 * k))) * 1099511628211ull;
    return v ? v : 1;  // 0 means unknown
}

// True when the kept prefix [0, n) holds exactly the images the request has in [0, n): the same placeholder
// position, grid and content hash, and no image on either side that the other lacks. A hash of 0 never matches.
inline bool images_share(const std::vector<ImageKey> & kept, const std::vector<ImageKey> & now, uint32_t n) {
    for (const auto & k : kept) {
        if (k.at >= n) continue;
        const ImageKey * m = nullptr;
        for (const auto & x : now)
            if (x.at == k.at) { m = &x; break; }
        if (!m || !k.hash || m->hash != k.hash || m->nx != k.nx || m->ny != k.ny) return false;
    }
    for (const auto & m : now) {
        if (m.at >= n) continue;
        bool found = false;
        for (const auto & k : kept)
            if (k.at == m.at) { found = true; break; }
        if (!found) return false;  // the state predates this image
    }
    return true;
}

// Why images_share(kept, now, n) is false, for TQLLM_DEBUG=pcimg: the first image that differs, or "".
inline std::string image_mismatch(const std::vector<ImageKey> & kept, const std::vector<ImageKey> & now, uint32_t n) {
    auto hex = [](uint64_t v) {
        char b[17];
        std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
        return std::string(b);
    };
    for (const auto & k : kept) {
        if (k.at >= n) continue;
        const ImageKey * m = nullptr;
        for (const auto & x : now)
            if (x.at == k.at) { m = &x; break; }
        if (!m) return "kept image at " + std::to_string(k.at) + " is missing from the request";
        if (!k.hash) return "kept image at " + std::to_string(k.at) + " has no hash";
        if (m->hash != k.hash || m->nx != k.nx || m->ny != k.ny)
            return "image at " + std::to_string(k.at) + ": kept " + hex(k.hash) + " " + std::to_string(k.nx) + "x" +
                   std::to_string(k.ny) + ", request " + hex(m->hash) + " " + std::to_string(m->nx) + "x" + std::to_string(m->ny);
    }
    for (const auto & m : now) {
        if (m.at >= n) continue;
        bool found = false;
        for (const auto & k : kept)
            if (k.at == m.at) { found = true; break; }
        if (!found) return "request image at " + std::to_string(m.at) + " was not in the kept prefix";
    }
    return {};
}

// The keys of one side, for TQLLM_DEBUG=pcimg: " at=60 24x24 h=0f3c..." per image ("" for none). One line per request
// names what the slot kept and what the request carried, so a refused resume is readable without the model's state.
inline std::string image_keys_text(const std::vector<ImageKey> & keys) {
    std::string s;
    for (const auto & k : keys) {
        char h[17];
        std::snprintf(h, sizeof h, "%016llx", static_cast<unsigned long long>(k.hash));
        s += " at=" + std::to_string(k.at) + " " + std::to_string(k.nx) + "x" + std::to_string(k.ny) + " h=" + h;
    }
    return s;
}

}  // namespace tqllm
