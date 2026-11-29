// Prompt-cache image keys (src/core/image_key.hpp), no GPU: the fingerprint of an image and the rule that decides
// whether a kept prompt prefix was built from the images a request carries. The cache keys on token ids, and an image
// is nx * ny copies of the image-pad token, so two images of the same grid are indistinguishable there: this is the
// only thing that stops a kept K/V state built from one image from serving another.
#include "../src/core/image_key.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace tqllm;
static int failures = 0;
static void check(bool ok, const std::string & what) { if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; } }

int main() {
    {   // the fingerprint: stable, non-zero, and different for different bytes or a different decoded size
        const std::string a = "PNG-A", b = "PNG-B";
        const uint64_t ha = image_hash(a.data(), a.size(), 640, 480);
        check(ha == image_hash(a.data(), a.size(), 640, 480), "the same bytes hash the same");
        check(ha != 0 && ha != 1, "a real image has a non-zero hash (0 means unknown)");
        check(ha != image_hash(b.data(), b.size(), 640, 480), "different bytes hash differently");
        check(ha != image_hash(a.data(), a.size(), 480, 640), "a different decoded size hashes differently");
        const std::string empty;
        check(image_hash(empty.data(), 0, 0, 0) != 0, "an empty input still yields a usable hash");
    }
    {   // the matching rule at a kept boundary
        const std::vector<ImageKey> kept = {{10, 4, 6, 0xaa}, {100, 2, 2, 0xbb}};
        const std::vector<ImageKey> same = kept;
        check(images_share(kept, same, 200), "the same images at the same places match");
        check(images_share({}, {}, 200), "a prefix with no images matches a request with none");
        check(images_share({}, {}, 0), "nothing kept, nothing requested");

        auto other = kept; other[0].hash = 0xab;
        check(!images_share(kept, other, 200), "another image of the same grid does not match");
        auto grid = kept; grid[1].nx = 4, grid[1].ny = 4;
        check(!images_share(kept, grid, 200), "the same hash at another grid does not match (a different placeholder run)");
        auto moved = kept; moved[0].at = 11;
        check(!images_share(kept, moved, 200), "the same image at another position does not match");

        // the boundary decides: an image past it belongs to neither prefix
        check(images_share(kept, other, 10), "an image at the boundary is outside the kept prefix");
        check(!images_share(kept, {}, 200), "a request that dropped a kept image does not match");
        check(!images_share({}, kept, 200), "a request that added an image to a kept prefix does not match");
        check(images_share(kept, {}, 10), "a boundary before the first image is image-free");

        // a state whose key was never computed cannot be reused
        std::vector<ImageKey> unknown = kept; unknown[1].hash = 0;
        check(!images_share(unknown, unknown, 200), "a key of hash 0 never matches");
        check(!images_share(kept, unknown, 200), "a request key of hash 0 never matches");
    }
    {   // the diagnostic names what differs (TQLLM_DEBUG=pcimg)
        const std::vector<ImageKey> kept = {{10, 4, 6, 0xaa}};
        check(image_mismatch(kept, kept, 200).empty(), "a match has nothing to report");
        const std::string miss = image_mismatch(kept, {}, 200);
        check(miss.find("missing") != std::string::npos, "a kept image the request lacks is named: " + miss);
        auto other = kept; other[0].hash = 0xab;
        const std::string diff = image_mismatch(kept, other, 200);
        check(diff.find("00000000000000aa") != std::string::npos && diff.find("00000000000000ab") != std::string::npos,
              "both fingerprints are printed: " + diff);
        const std::string added = image_mismatch({}, kept, 200);
        check(added.find("not in the kept prefix") != std::string::npos, "a new image is named: " + added);
    }
    if (failures) { std::printf("%d image-key check(s) failed\n", failures); return 1; }
    std::printf("image-key: all checks passed\n");
    return 0;
}
