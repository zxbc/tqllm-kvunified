// Host-only tests for branch sharing in KV storage (src/kv/kv_store.hpp, phase 0): refcounted pool pages,
// KvStore::fork_from, the mark/reserved semantics, and eviction and protection around shared pages.
// A byte-budget fake memory stands in for the GPU (no virtual memory management is needed).
#include "kv_store.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>

using namespace tqllm;

static int fails = 0;
#define CHECK(c, ...) \
    do { \
        if (!(c)) { \
            std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__); \
            std::printf("\n"); \
            ++fails; \
        } \
    } while (0)
#define THROWS(e, ...) \
    do { \
        bool threw = false; \
        try { e; } catch (const std::exception &) { threw = true; } \
        CHECK(threw, __VA_ARGS__); \
    } while (0)

struct FakeMemory : KvMemory {
    size_t dev_budget, host_budget, dev_live = 0, host_live = 0;
    std::map<void *, size_t> dev, host;
    FakeMemory(size_t d, size_t h) : dev_budget(d), host_budget(h) {}
    ~FakeMemory() {
        for (auto & [p, n] : dev) std::free(p);
        for (auto & [p, n] : host) std::free(p);
    }
    void * get(std::map<void *, size_t> & m, size_t & live, size_t budget, size_t n) {
        if (live + n > budget) return nullptr;
        void * p = std::calloc(1, n);
        m[p] = n;
        live += n;
        return p;
    }
    void put(std::map<void *, size_t> & m, size_t & live, void * p) {
        live -= m.at(p);
        m.erase(p);
        std::free(p);
    }
    void * device_alloc(size_t n) override { return get(dev, dev_live, dev_budget, n); }
    void device_free(void * p) override { put(dev, dev_live, p); }
    void * host_alloc(size_t n) override { return get(host, host_live, host_budget, n); }
    void host_free(void * p) override { put(host, host_live, p); }
    void copy(void * d, const void * s, size_t n) override { std::memcpy(d, s, n); }
};

// 4 layers, 64-byte K and V rows, 256 positions per page (the built-in policies' kPage)
static KvGeometry geom() { return KvGeometry{4, 64, 64, 256}; }
static const int64_t kCtx = 4096, kPg = 256;

static uint8_t byte_of(int l, bool key, uint8_t v) { return uint8_t(v + l + (key ? 0 : 100)); }

static void fill(KvStore & s, int64_t pos, uint8_t v) {
    for (int l = 0; l < 4; ++l)
        for (bool key : {true, false}) {
            void * r = s.row(l, key, pos);
            CHECK(r, "fill: a row of pos %lld is off the device", (long long)pos);
            if (r) std::memset(r, byte_of(l, key, v), 64);
        }
}

static bool same(const KvStore & s, int64_t pos, uint8_t v) {
    for (int l = 0; l < 4; ++l)
        for (bool key : {true, false}) {
            const auto * p = static_cast<const uint8_t *>(s.row(l, key, pos));
            if (!p) return false;
            for (int i = 0; i < 64; ++i)
                if (p[i] != byte_of(l, key, v)) return false;
        }
    return true;
}

static bool rows_equal(const KvStore & a, const KvStore & b, int64_t pos) {
    for (int l = 0; l < 4; ++l)
        for (bool key : {true, false}) {
            const void * ra = a.row(l, key, pos), * rb = b.row(l, key, pos);
            if (!ra || !rb || std::memcmp(ra, rb, 64)) return false;
        }
    return true;
}

static void test_pool_refcounting() {
    FakeMemory mem(size_t(1) << 26, size_t(1) << 26);
    KvPool pool(mem, geom(), 4, 8);
    CHECK(pool.ref(KvTier::device, 2) == 0, "free pages have no owners");
    const int32_t p = pool.take(KvTier::device);
    CHECK(p == 0 && pool.ref(KvTier::device, p) == 1 && pool.free_pages(KvTier::device) == 3, "take owns the page once");
    pool.alias(KvTier::device, p);
    CHECK(pool.ref(KvTier::device, p) == 2, "alias raises the owner count");
    pool.give(KvTier::device, p);
    CHECK(pool.ref(KvTier::device, p) == 1 && pool.free_pages(KvTier::device) == 3, "a release of a shared page frees nothing");
    pool.give(KvTier::device, p);
    CHECK(pool.ref(KvTier::device, p) == 0 && pool.free_pages(KvTier::device) == 4, "the last release frees the page");
    THROWS(pool.alias(KvTier::device, p), "aliasing a free page throws");
    THROWS(pool.give(KvTier::device, p), "giving an unowned page throws");
    const int32_t a = pool.take(KvTier::device);
    pool.alias(KvTier::device, a);
    THROWS(pool.move(KvTier::device, a, KvTier::device, a), "moving into a shared page throws");
    THROWS(pool.move_part(KvTier::device, a, KvTier::device, a, 4), "move_part into a shared page throws");
    CHECK(pool.ref(KvTier::device, a) == 2, "a refused write leaves the page shared");
    pool.give(KvTier::device, a);
    CHECK(pool.take(KvTier::host) >= 0 && pool.ref(KvTier::host, 0) == 1, "the host arena is counted the same way");
}

static void test_fork_basic() {
    FakeMemory mem(size_t(1) << 26, 0);
    const auto * pol = kv_store_policy("paged");
    KvPool pool(mem, geom(), 16, 0);
    auto parent = pol->make(pool, kCtx);
    CHECK(parent->reserve(600), "the parent reserves three pages");
    for (int64_t pos = 0; pos < 600; ++pos) fill(*parent, pos, uint8_t(pos % 200 + 1));
    const int32_t p0 = parent->device_table()[0], p1 = parent->device_table()[1];
    auto branch = pol->make(pool, kCtx);
    CHECK(branch->fork_from(*parent, 400), "fork at a kept position");
    CHECK(branch->pages() == 2 && branch->reserved() == 400, "a shared page and a partial page, mark at the fork point");
    CHECK(branch->device_table()[0] == p0, "the whole page is the parent's page");
    CHECK(branch->device_table()[1] != p1, "the partial page is the branch's own");
    CHECK(pool.ref(KvTier::device, p0) == 2 && pool.ref(KvTier::device, p1) == 1, "the fork only aliases the whole page");
    CHECK(pool.free_pages(KvTier::device) == 12, "one new device page for the partial copy");
    CHECK(branch->row(0, true, 100) == parent->row(0, true, 100), "a shared row is literally the same address");
    CHECK(branch->row(0, true, 300) != parent->row(0, true, 300), "a partial-page row is a copy at its own address");
    for (int64_t pos = 0; pos < 400; pos += 7)
        CHECK(rows_equal(*branch, *parent, pos), "shared rows read identically (pos %lld)", (long long)pos);
    for (int64_t pos = 0; pos < 600; pos += 11)
        CHECK(same(*parent, pos, uint8_t(pos % 200 + 1)), "the parent is byte-identical after the fork (pos %lld)", (long long)pos);
    // the branch continues from the fork point; its writes stay out of the parent's pages
    CHECK(branch->reserve(600), "the branch reserves from its mark");
    for (int64_t pos = 400; pos < 600; ++pos) fill(*branch, pos, uint8_t(150 + pos % 50));
    for (int64_t pos = 400; pos < 600; pos += 7)
        CHECK(same(*branch, pos, uint8_t(150 + pos % 50)), "the branch writes its own tail (pos %lld)", (long long)pos);
    for (int64_t pos = 400; pos < 600; pos += 9)
        CHECK(same(*parent, pos, uint8_t(pos % 200 + 1)), "the parent's tail is untouched (pos %lld)", (long long)pos);
}

static void test_fork_boundaries() {
    FakeMemory mem(size_t(1) << 26, 0);
    const auto * pol = kv_store_policy("paged");
    KvPool pool(mem, geom(), 4, 0);
    auto parent = pol->make(pool, kCtx);
    CHECK(parent->reserve(4 * kPg), "fills the pool");
    for (int64_t pos = 0; pos < 4 * kPg; ++pos) fill(*parent, pos, uint8_t(pos % 251 + 1));
    // a page-aligned fork wants no partial page: it succeeds with the pool full
    auto b1 = pol->make(pool, kCtx);
    CHECK(b1->fork_from(*parent, 2 * kPg), "an aligned fork needs no free page");
    CHECK(b1->pages() == 2 && b1->reserved() == 2 * kPg && pool.free_pages(KvTier::device) == 0, "all whole pages, nothing taken");
    for (int64_t pos = 0; pos < 2 * kPg; pos += 13)
        CHECK(rows_equal(*b1, *parent, pos), "the aligned fork reads the prefix (pos %lld)", (long long)pos);
    // a mid-page fork with no free device page fails and leaves both stores untouched
    auto b2 = pol->make(pool, kCtx);
    const int32_t r1 = pool.ref(KvTier::device, parent->device_table()[1]);
    CHECK(!b2->fork_from(*parent, 500), "a mid-page fork with no free page fails");
    CHECK(b2->pages() == 0 && b2->reserved() == 0, "the failed fork leaves the branch empty");
    CHECK(pool.ref(KvTier::device, parent->device_table()[1]) == r1, "…and aliases nothing (b1 already shares page 1)");
    CHECK(b1->row(0, true, 100) != nullptr, "…and breaks nothing");
    // a fork at zero starts from nothing
    auto b3 = pol->make(pool, kCtx);
    CHECK(b3->fork_from(*parent, 0), "a fork at zero");
    CHECK(b3->pages() == 0 && b3->reserved() == 0, "…and starts from nothing");
    CHECK(!b3->reserve(1), "it cannot grow while the pool is full");
    b1.reset();  // its aliased pages are the parent's: releasing frees nothing
    CHECK(pool.free_pages(KvTier::device) == 0, "an aligned fork's pages free nothing");
    CHECK(pool.ref(KvTier::device, parent->device_table()[0]) == 1, "…the count is back to the parent's");
}

static void test_mark_and_reserve() {
    FakeMemory mem(size_t(1) << 26, 0);
    const auto * pol = kv_store_policy("paged");
    KvPool pool(mem, geom(), 16, 0);
    auto parent = pol->make(pool, kCtx);
    CHECK(parent->reserve(3 * kPg), "the parent has three pages of data");
    auto b = pol->make(pool, kCtx);
    CHECK(b->fork_from(*parent, 400), "fork mid-page");
    CHECK(b->reserved() == 400 && b->pages() == 2, "the mark sits behind the pages");
    CHECK(b->reserve(512) && b->pages() == 2 && b->reserved() == 512, "growing within a page only moves the mark");
    CHECK(b->reserve(513) && b->pages() == 3 && b->reserved() == 513, "crossing a page takes a page and moves the mark");
    b->truncate(300);
    CHECK(b->reserved() == 300 && b->pages() == 2, "truncating clamps the mark, returns the page");
    // the parent's view is untouched by the branch's bookkeeping
    CHECK(parent->reserved() == 3 * kPg, "the parent keeps its own reserved range");
}

static void test_fork_host_pages() {
    // Whole pages a fork would alias must be on the device (attention reads device pages; the page table of a paged
    // store holds no host page): a fork whose whole pages reach a host page is refused, the branch left empty.
    FakeMemory mem(size_t(1) << 26, size_t(1) << 26);
    const auto * pol = kv_store_policy("tiered");
    const int64_t pg = kPg;
    KvPool pool(mem, geom(), 8, 8);
    auto parent = pol->make(pool, kCtx);
    CHECK(parent->reserve(8 * pg), "eight device pages");
    for (int64_t pos = 0; pos < 8 * pg; ++pos) fill(*parent, pos, uint8_t(pos % 233 + 1));
    CHECK(parent->reserve(10 * pg), "the next two pages offload the two oldest");
    for (int64_t pos = 8 * pg; pos < 10 * pg; ++pos) fill(*parent, pos, uint8_t(pos % 233 + 1));
    CHECK(parent->tier(0) == KvTier::host && parent->tier(1) == KvTier::host && parent->tier(2) == KvTier::device,
          "the two oldest pages are on the host");
    parent->truncate(7 * pg);  // give the branches room for their private pages
    CHECK(pool.free_pages(KvTier::device) == 3, "the rollback frees device pages");
    auto c = pol->make(pool, kCtx);
    CHECK(!c->fork_from(*parent, 300), "a fork past a host page is refused");
    CHECK(c->pages() == 0 && c->reserved() == 0, "…and leaves the branch empty");
    CHECK(pool.ref(KvTier::device, parent->device_table()[2]) == 1, "…and aliases nothing");
    // The partial page is a private copy, so it may come from host memory: no whole page is shared when the fork
    // point sits inside the first (offloaded) page.
    auto b = pol->make(pool, kCtx);
    CHECK(b->fork_from(*parent, 100), "a fork inside the first host page copies it");
    CHECK(b->pages() == 1 && b->reserved() == 100, "one private page holds the prefix");
    CHECK(b->row(0, true, 50) != nullptr, "…on the device");
    for (int64_t pos = 0; pos < 100; pos += 7)
        CHECK(same(*b, pos, uint8_t(pos % 233 + 1)), "the prefix matches the parent's host page (pos %lld)", (long long)pos);
    CHECK(parent->tier(0) == KvTier::host, "the parent's page stays where it was");
}

static void test_destruction_order() {
    const auto * pol = kv_store_policy("paged");
    const int64_t pg = kPg;
    // the branch dies first: its aliased pages drop to the parent's count, its private page is freed
    {
        FakeMemory mem(size_t(1) << 26, 0);
        KvPool pool(mem, geom(), 16, 0);
        auto parent = pol->make(pool, kCtx);
        CHECK(parent->reserve(3 * pg), "three pages of parent");
        fill(*parent, 0, 9);
        fill(*parent, 2 * pg, 17);
        const int32_t shared = parent->device_table()[0];
        {
            auto branch = pol->make(pool, kCtx);
            CHECK(branch->fork_from(*parent, 300), "fork");
            CHECK(pool.ref(KvTier::device, shared) == 2, "the aliased page holds two stores");
            CHECK(pool.free_pages(KvTier::device) == 12, "one shared page plus one partial page");
        }
        CHECK(pool.ref(KvTier::device, shared) == 1, "the branch's release drops the count, keeps the page");
        CHECK(pool.free_pages(KvTier::device) == 13, "the branch's private page is back");
        parent.reset();
        CHECK(pool.free_pages(KvTier::device) == 16, "the parent's pages return home");
    }
    // the parent dies first: the branch's pages survive on their own count
    {
        FakeMemory mem(size_t(1) << 26, 0);
        KvPool pool(mem, geom(), 16, 0);
        auto parent = pol->make(pool, kCtx);
        CHECK(parent->reserve(3 * pg), "three pages of parent");
        for (int64_t pos = 0; pos < 3 * pg; ++pos) fill(*parent, pos, uint8_t(pos % 211 + 1));
        auto branch = pol->make(pool, kCtx);
        CHECK(branch->fork_from(*parent, 300), "fork");
        const int32_t shared = parent->device_table()[0];
        parent.reset();
        CHECK(pool.ref(KvTier::device, shared) == 1 && pool.free_pages(KvTier::device) == 14,
              "the parent's give only drops its own ownership");
        CHECK(same(*branch, 100, uint8_t(100 % 211 + 1)) && same(*branch, 280, uint8_t(280 % 211 + 1)),
              "the branch still reads its shared page");
        branch.reset();
        CHECK(pool.free_pages(KvTier::device) == 16, "every page is back after both die");
    }
    // a branch that rolls back unrefs exactly what it adopted
    {
        FakeMemory mem(size_t(1) << 26, 0);
        KvPool pool(mem, geom(), 16, 0);
        auto parent = pol->make(pool, kCtx);
        CHECK(parent->reserve(3 * pg), "three pages of parent");
        auto branch = pol->make(pool, kCtx);
        CHECK(branch->fork_from(*parent, 400), "fork mid-page");
        const int32_t shared = parent->device_table()[0];
        CHECK(pool.ref(KvTier::device, shared) == 2, "the page is shared");
        branch->truncate(128);
        CHECK(branch->pages() == 1 && pool.ref(KvTier::device, shared) == 2, "rolling back inside the shared page keeps it");
        branch->truncate(0);
        CHECK(branch->pages() == 0 && pool.ref(KvTier::device, shared) == 1, "a full rollback unrefs the shared page");
        CHECK(pool.free_pages(KvTier::device) == 13, "…and frees the branch's partial page");
    }
}

static void test_eviction_and_protect() {
    FakeMemory mem(size_t(1) << 26, size_t(1) << 26);
    const auto * pol = kv_store_policy("tiered");
    const int64_t pg = kPg;
    KvPool pool(mem, geom(), 5, 8);
    auto a = pol->make(pool, kCtx);
    CHECK(a->reserve(4 * pg), "fills the device pool");
    for (int64_t pos = 0; pos < 4 * pg; ++pos) fill(*a, pos, uint8_t(pos % 229 + 1));
    auto b = pol->make(pool, kCtx);
    CHECK(b->fork_from(*a, 300), "the fork takes the last device page");
    CHECK(pool.free_pages(KvTier::device) == 0, "the pool is full");
    CHECK(a->reserve(5 * pg), "room is made by offloading");
    CHECK(a->tier(0) == KvTier::device, "the shared page is never evicted");
    CHECK(a->tier(1) == KvTier::host, "the oldest private page goes instead");
    CHECK(b->row(0, true, 30) != nullptr && same(*b, 30, uint8_t(30 % 229 + 1)), "the branch still reads its shared page");
    a->protect(true);
    CHECK(!a->reserve(6 * pg), "a protected store offloads nothing");
    CHECK(pool.free_pages(KvTier::host) == 7, "…and nothing more moved to the host");
    a->protect(false);
    CHECK(a->reserve(6 * pg), "unprotected it offloads again");
    CHECK(a->tier(0) == KvTier::device, "…and still never the shared page");
    CHECK(a->is_protected() == false && b->is_protected() == false, "protection is explicit");
}

static void test_detach() {
    const auto * pol = kv_store_policy("paged");
    // a new conversation on the branch (write from 0): the shared pages go private, the parent's are untouched
    {
        FakeMemory mem(size_t(1) << 26, 0);
        KvPool pool(mem, geom(), 16, 0);
        auto parent = pol->make(pool, kCtx);
        CHECK(parent->reserve(600), "the parent has three pages");
        for (int64_t pos = 0; pos < 600; ++pos) fill(*parent, pos, uint8_t(pos % 200 + 1));
        const int32_t p0 = parent->device_table()[0];
        auto branch = pol->make(pool, kCtx);
        CHECK(branch->fork_from(*parent, 400), "fork mid-page");
        CHECK(branch->shared_upto() == kPg, "the shared region is the whole page below the fork point");
        CHECK(branch->detach_shared(0), "the detach takes the pool's free pages");
        CHECK(branch->shared_upto() == 0, "nothing is shared after the detach");
        CHECK(pool.ref(KvTier::device, p0) == 1, "the parent's page is back to one owner");
        CHECK(branch->device_table()[0] != p0, "the branch took its own page for the prefix");
        for (int64_t pos = 0; pos < 600; pos += 9)
            CHECK(same(*parent, pos, uint8_t(pos % 200 + 1)), "the parent is byte-identical after the branch's detach (pos %lld)",
                  (long long)pos);
    }
    // a resume that starts mid-page (keep inside a shared page): the page's first rows stay, the rest goes private
    {
        FakeMemory mem(size_t(1) << 26, 0);
        KvPool pool(mem, geom(), 16, 0);
        auto parent = pol->make(pool, kCtx);
        CHECK(parent->reserve(3 * kPg), "the parent has three pages");
        for (int64_t pos = 0; pos < 3 * kPg; ++pos) fill(*parent, pos, uint8_t(pos % 211 + 1));
        auto branch = pol->make(pool, kCtx);
        CHECK(branch->fork_from(*parent, 512), "a page-aligned fork shares two whole pages");
        CHECK(branch->shared_upto() == 2 * kPg, "both whole pages are shared");
        const int32_t p0 = parent->device_table()[0], p1 = parent->device_table()[1];
        CHECK(branch->detach_shared(300), "detach with the write starting mid second page");
        CHECK(branch->shared_upto() == kPg, "…the whole page below the write stays the parent's");
        CHECK(branch->device_table()[0] == p0, "the page below the write stays aliased");
        CHECK(branch->device_table()[1] != p1, "the page holding the write became private");
        CHECK(pool.ref(KvTier::device, p0) == 2 && pool.ref(KvTier::device, p1) == 1, "page 0 is shared, page 1 the parent's alone");
        for (int64_t pos = 0; pos < 300; pos += 7)
            CHECK(same(*branch, pos, uint8_t(pos % 211 + 1)), "the rows the write keeps are intact (pos %lld)", (long long)pos);
        for (int64_t pos = 0; pos < 3 * kPg; pos += 11)
            CHECK(same(*parent, pos, uint8_t(pos % 211 + 1)), "the parent is untouched (pos %lld)", (long long)pos);
    }
    // a write that stays above the shared region detaches nothing
    {
        FakeMemory mem(size_t(1) << 26, 0);
        KvPool pool(mem, geom(), 16, 0);
        auto parent = pol->make(pool, kCtx);
        CHECK(parent->reserve(3 * kPg), "three pages of parent");
        auto branch = pol->make(pool, kCtx);
        CHECK(branch->fork_from(*parent, 2 * kPg), "an aligned fork");
        const int32_t p0 = parent->device_table()[0];
        CHECK(branch->detach_shared(2 * kPg), "a write at the shared bound is a no-op");
        CHECK(branch->shared_upto() == 2 * kPg && branch->device_table()[0] == p0 && branch->device_table()[1] == parent->device_table()[1],
              "…and the pages are still the parent's");
    }
    // a pool with no free page: the detach refuses and leaves the store exactly as it was
    {
        FakeMemory mem(size_t(1) << 26, 0);
        KvPool pool(mem, geom(), 4, 0);
        auto parent = pol->make(pool, kCtx);
        CHECK(parent->reserve(3 * kPg), "the parent has three of the four pages");
        auto branch = pol->make(pool, kCtx);
        CHECK(branch->fork_from(*parent, 300), "the fork takes the last page");
        CHECK(pool.free_pages(KvTier::device) == 0, "the pool is full");
        const int32_t b0 = branch->device_table()[0], b1 = branch->device_table()[1];
        CHECK(!branch->detach_shared(0), "no free page: the detach refuses");
        CHECK(branch->shared_upto() == kPg && branch->device_table()[0] == b0 && branch->device_table()[1] == b1,
              "…and leaves the store unchanged");
        CHECK(pool.free_pages(KvTier::device) == 0, "…taking nothing");
    }
    // two branches of one parent detach independently: each drops its own reference only
    {
        FakeMemory mem(size_t(1) << 26, 0);
        KvPool pool(mem, geom(), 16, 0);
        auto parent = pol->make(pool, kCtx);
        CHECK(parent->reserve(2 * kPg), "two pages of parent");
        for (int64_t pos = 0; pos < 2 * kPg; ++pos) fill(*parent, pos, uint8_t(pos % 191 + 1));
        const int32_t p0 = parent->device_table()[0];
        auto b1 = pol->make(pool, kCtx);
        CHECK(b1->fork_from(*parent, kPg), "first branch");
        auto b2 = pol->make(pool, kCtx);
        CHECK(b2->fork_from(*parent, kPg), "second branch, aligned (no partial page)");
        CHECK(pool.ref(KvTier::device, p0) == 3, "three owners of the page");
        CHECK(b1->detach_shared(0) && b2->detach_shared(0), "both detach");
        CHECK(pool.ref(KvTier::device, p0) == 1, "the page is the parent's alone again");
        for (int64_t pos = 0; pos < 2 * kPg; pos += 13)
            CHECK(same(*parent, pos, uint8_t(pos % 191 + 1)), "the parent's rows survive both detaches (pos %lld)", (long long)pos);
    }
}

static void test_fork_guarded() {
    FakeMemory mem(size_t(1) << 26, 0);
    const auto * paged = kv_store_policy("paged");
    const auto * flat = kv_store_policy("flat");
    KvPool pool(mem, geom(), 16, 0);
    KvPool other(mem, geom(), 16, 0);
    auto parent = paged->make(pool, kCtx);
    CHECK(parent->reserve(2 * kPg), "a parent with two pages");
    auto fresh = paged->make(pool, kCtx);
    THROWS(fresh->fork_from(*parent, 1000), "a position past the parent's data throws");
    THROWS(fresh->fork_from(*parent, -1), "a negative position throws");
    auto grown = paged->make(pool, kCtx);
    CHECK(grown->reserve(kPg), "a store that is not fresh…");
    THROWS(grown->fork_from(*parent, 100), "…cannot fork");
    auto abroad = paged->make(other, kCtx);
    THROWS(abroad->fork_from(*parent, 100), "forking across pools throws");
    KvPool flat_pool(mem, KvGeometry{4, 64, 64, kCtx}, 4, 0);  // a flat page spans the whole context
    auto flat_parent = flat->make(flat_pool, kCtx);
    CHECK(flat_parent->reserve(kCtx), "a flat parent holds the whole context");
    auto flat_branch = flat->make(flat_pool, kCtx);
    THROWS(flat_branch->fork_from(*flat_parent, 100), "a flat store cannot share pages");
    auto paged_branch = paged->make(pool, kCtx);
    THROWS(paged_branch->fork_from(*flat_parent, 100), "…and a paged store cannot fork a flat one");
}

int main() {
    test_pool_refcounting();
    test_fork_basic();
    test_fork_boundaries();
    test_mark_and_reserve();
    test_fork_host_pages();
    test_destruction_order();
    test_eviction_and_protect();
    test_detach();
    test_fork_guarded();
    if (fails) std::printf("kv_store_share: %d failure(s)\n", fails);
    else std::printf("kv_store_share: ok\n");
    return fails ? 1 : 0;
}
