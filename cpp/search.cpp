#include "search.hpp"

#include "env.hpp"
#include "lines.hpp"
#include "picture.hpp"
#include "probe_order.hpp"
#include "types.hpp"

// Vendored: ankerl::unordered_dense (MIT, v4.8.1), licence in its header.
#include "external/ankerl/unordered_dense.h"

#include <fcntl.h>
#include <malloc.h>
#include <sys/mman.h>
#include <unistd.h>
#include <x86intrin.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// The string-keyed line cache, for lines longer than kMaxFastCells. A key's
// LineSpec pointer plays the role of Python's `id(clue)`: the specs live as long as
// the puzzle. Cleared at the entry of solve().

struct LineKey {
    std::string line_bytes;
    const LineSpec* states_ptr;

    bool operator==(const LineKey& o) const noexcept {
        return states_ptr == o.states_ptr && line_bytes == o.line_bytes;
    }
};

// A view over the line's cells, so that a hit needs no std::string.
struct LineKeyView {
    std::string_view line_bytes;
    const LineSpec* states_ptr;
};

inline std::size_t mix_line_key(std::string_view bytes, const LineSpec* p) noexcept {
    namespace wy = ankerl::unordered_dense::detail::wyhash;
    std::uint64_t h = wy::hash(bytes.data(), bytes.size());
    return wy::hash(h ^ reinterpret_cast<std::uintptr_t>(p));
}

struct LineKeyHash {
    using is_transparent = void;
    using is_avalanching = void;  // wyhash output is already well-mixed
    std::size_t operator()(const LineKey& k) const noexcept {
        return mix_line_key(k.line_bytes, k.states_ptr);
    }
    std::size_t operator()(const LineKeyView& k) const noexcept {
        return mix_line_key(k.line_bytes, k.states_ptr);
    }
};

struct LineKeyEq {
    using is_transparent = void;
    bool operator()(const LineKey& a, const LineKey& b) const noexcept {
        return a.states_ptr == b.states_ptr && a.line_bytes == b.line_bytes;
    }
    bool operator()(const LineKey& a, const LineKeyView& b) const noexcept {
        return a.states_ptr == b.states_ptr && std::string_view(a.line_bytes) == b.line_bytes;
    }
    bool operator()(const LineKeyView& a, const LineKey& b) const noexcept {
        return a.states_ptr == b.states_ptr && a.line_bytes == std::string_view(b.line_bytes);
    }
};

// No LRU, as only rare, huge puzzles ever fill it: at capacity it is cleared.
class LineCache {
public:
    std::size_t max_entries_ = 1'000'000;  // default; set by reset_line_cache

    void set_max_entries(std::size_t n) { max_entries_ = std::max<std::size_t>(1, n); }
    void set_reserve_enabled(bool e) { reserve_enabled_ = e; }

    void clear() { map_.clear(); reserve_at_ = kReserveTrigger; }

    LineSolveResult* find_and_promote(const LineKeyView& key) {
        auto it = map_.find(key);
        return it == map_.end() ? nullptr : &it->second;
    }

    LineSolveResult* insert(LineKey key, LineSolveResult value) {
        if (map_.size() >= max_entries_) {
            map_.clear();  // OOM-safe generational eviction (cold path)
            reserve_at_ = kReserveTrigger;
        }
        // Reserving ahead saves large enumerations the rehash moves that
        // dominate their inserts. In anytime mode alone, as medium ones would
        // reserve too much.
        if (reserve_enabled_ && map_.size() >= reserve_at_ && reserve_at_ < max_entries_) {
            reserve_at_ = std::min(max_entries_, reserve_at_ * 8);
            map_.reserve(reserve_at_);
        }
        auto res = map_.emplace(std::move(key), std::move(value));
        return &res.first->second;
    }

private:
    static constexpr std::size_t kReserveTrigger = 1u << 18;  // 262144
    std::size_t reserve_at_ = kReserveTrigger;
    bool reserve_enabled_ = false;
    ankerl::unordered_dense::map<LineKey, LineSolveResult, LineKeyHash, LineKeyEq> map_;
};

// Not a function-local static, which would cost an init-guard check per line solve.
LineCache g_legacy_cache;

// The line cache for lines of at most kMaxFastCells cells. Its key is Picture's
// 2-bit packed line key and a 16-bit tag (spec id, row/col). Open addressing with
// linear probing over slots that hold key, tag and deductions inline (one byte
// each: pos | val << 7), so a hit touches one cache line. Slots take 32 bytes for
// keys of up to 2 words (lines <= 64 cells), else 64: on a deep enumeration the
// table is far larger than L3, so the slot sets the working set. On pikachu 97% of
// the entries have <= 12 deductions, what a 32-byte slot has room for with a 2-word
// key; the rest spill to an arena, one more miss a hit.
//
// Slot layout (byte offsets, kw = key words, S = slot bytes):
//   [0, 8kw)        key words
//   [8kw, 8kw+2)    tag: bits 0-9 spec id * 2 + orientation, bits 10-15 a hash
//                   fingerprint, as many entries share a spec. Complemented, so
//                   that a zero word marks a free slot and a fresh table needs no
//                   clearing. Id 511 with fingerprint 63 reads as free: that entry
//                   is lost.
//   [8kw+2]         deduction count
//   [8kw+3]         flags: bit0 = line satisfiable, bit1 = deductions spilled
//   [8kw+4, S)      deductions inline, or (spilled) uint32 offset into arena_

// Solution counts: products of region counts pass 2^64 on real puzzles.
__extension__ typedef unsigned __int128 u128;

constexpr int kMaxFastCells = 128;   // 7-bit positions in the deduction bytes
constexpr std::uint16_t kEmptyStored = 0;  // complemented tag of a free slot
constexpr std::uint8_t kFlagSat = 1;
constexpr std::uint8_t kFlagSpilled = 2;
constexpr std::size_t kHugePage = 2u << 20;

// Where the kernel gives huge pages unasked it is not asked: for advised memory it
// first moves pages about until one is free, which with memory in fragments took
// 12% of hard/3867's cycles and 29% of medium/38332's.
bool huge_unasked() {
    static const bool always = [] {
        char mode[16] = {};
        const int fd = open("/sys/kernel/mm/transparent_hugepage/enabled", O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        const ssize_t n = read(fd, mode, sizeof mode - 1);
        close(fd);
        return n > 0 && std::strstr(mode, "[always]") != nullptr;
    }();
    return always;
}

// Zero-filled buffer for a hash table. From one huge page up it is a fresh
// anonymous mapping on a 2 MB boundary, prefaulted (MADV_POPULATE_WRITE): the
// kernel zeroes the pages once, where a second clearing was 4% of a 90 x 69 count
// run, and the lookups take no faults (faulted in page by page at random, the
// mapping got 4 KB pages and 4.6x the kernel time).
struct SlotBuf {
    unsigned char* p = nullptr;
    std::size_t bytes = 0, held = 0;  // held: the address space from p on that is its own
    SlotBuf() = default;
    SlotBuf(const SlotBuf&) = delete;
    SlotBuf& operator=(const SlotBuf&) = delete;
    ~SlotBuf() { release(); }
    void release() {
        if (p != nullptr) {
            munmap(p, held);
        }
        p = nullptr;
        bytes = held = 0;
    }
    // `whole`: all of a small buffer is going to be used. most: what a large
    // one is to have room for.
    void allocate(std::size_t n, bool whole = false, std::size_t most = 0) {
        release();
        if (n < kHugePage) {
            // No huge page for a small table: zeroing one is ~0.3 ms of startup
            // on puzzles that solve in 0.1 ms.
            held = std::max(n, std::min(most, kHugePage / 2));  // no room for a huge page
            void* mem = mmap(nullptr, held, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | (whole && held == n ? MAP_POPULATE : 0), -1, 0);
            if (mem == MAP_FAILED) throw std::bad_alloc();
            p = static_cast<unsigned char*>(mem);
            bytes = n;
            if (whole && held > n) madvise(p, n, MADV_POPULATE_WRITE);
            return;
        }
        const std::size_t len = (std::max(n, most) + kHugePage - 1) / kHugePage * kHugePage;
        void* raw = mmap(nullptr, len + kHugePage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw == MAP_FAILED) throw std::bad_alloc();
        const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(raw);
        const std::uintptr_t start = (lo + kHugePage - 1) / kHugePage * kHugePage;
        if (start > lo) munmap(raw, start - lo);
        const std::uintptr_t end = start + len;
        if (end < lo + len + kHugePage) munmap(reinterpret_cast<void*>(end), lo + len + kHugePage - end);
        p = reinterpret_cast<unsigned char*>(start);
        held = len;
        if (!huge_unasked()) madvise(p, len, MADV_HUGEPAGE);  // advisory; failure is harmless
        extend(n);
    }
    // Adds zeroed memory in place, up to n bytes. False where there is no room.
    bool extend(std::size_t n) {
        const std::size_t len = held < kHugePage ? n : (n + kHugePage - 1) / kHugePage * kHugePage;
        if (len > held) return false;
        madvise(p + bytes, len - bytes, MADV_POPULATE_WRITE);  // prefault; on failure pages fault in on first touch
        bytes = len;
        return true;
    }
    void swap(SlotBuf& o) { std::swap(p, o.p); std::swap(bytes, o.bytes); std::swap(held, o.held); }
};

// NONOGRAM_DEBUG_CACHE_STATS=1: counters, printed to stderr when solve() returns.
// Needs a `make stats` build (-DNONOGRAM_STATS): the run-time checks alone are 3%
// of the instructions in anytime mode, so the default build folds them away.
#ifdef NONOGRAM_STATS
const bool g_debug_stats = env_knob("DEBUG_CACHE_STATS") != nullptr;
#else
constexpr bool g_debug_stats = false;
#endif
std::uint64_t g_stat_lookups = 0;
std::uint64_t g_stat_misses = 0;
std::uint64_t g_stat_probe_steps = 0;  // slots visited by line-cache lookups (probe length)
std::uint64_t g_stat_probes = 0;
std::uint64_t g_stat_ded_hist[kMaxFastCells + 1] = {};
std::uint64_t g_stat_unsat = 0, g_stat_noded = 0, g_stat_ded = 0;  // lookup outcomes
std::uint64_t g_stat_nodes = 0;  // solve_backtrack entries that branched
std::uint64_t g_stat_probe_lookups_hist[64] = {};  // lookups per probe (capped)
std::uint64_t g_stat_probe_cur = 0;
std::uint64_t g_stat_probe_ok = 0;
// State cache by the node's unknown-cell count (bucket = log2); saved: the branch
// nodes the hits saved.
std::uint64_t g_stat_sc_lookups[24] = {}, g_stat_sc_hits[24] = {}, g_stat_sc_saved[24] = {}, g_stat_sc_gated[24] = {};
// Cycles in subtrees rooted at the topmost node with <= 31 / <= 15 unknown cells.
std::uint64_t g_stat_small31_cycles = 0, g_stat_small15_cycles = 0, g_stat_small31_roots = 0, g_stat_small15_roots = 0;
int g_stat_small_depth31 = 0, g_stat_small_depth15 = 0;
struct SmallTimer {
    std::uint64_t t0 = 0;
    int which = 0;  // 0 none, 1 = <=31 root, 2 = <=15 root (and 31 if also topmost)
    bool root31 = false, root15 = false;
    SmallTimer(int n_unknown) {
        if (!g_debug_stats) return;
        if (n_unknown <= 31 && g_stat_small_depth31++ == 0) { root31 = true; ++g_stat_small31_roots; }
        if (n_unknown <= 15 && g_stat_small_depth15++ == 0) { root15 = true; ++g_stat_small15_roots; }
        if (root31 || root15) t0 = __rdtsc();
        which = (n_unknown <= 31) + (n_unknown <= 15);
    }
    ~SmallTimer() {
        if (!g_debug_stats) return;
        if (which >= 1) --g_stat_small_depth31;
        if (which >= 2) --g_stat_small_depth15;
        if (root31 || root15) {
            const std::uint64_t dt = __rdtsc() - t0;
            if (root31) g_stat_small31_cycles += dt;
            if (root15) g_stat_small15_cycles += dt;
        }
    }
};

// Below this many unknown cells a node branches by the cheap latched scan instead
// of probing every cell (two probes a cell to pick one). The root keeps probing, so
// that the strategy label of a puzzle solved there is unchanged. At 31, on
// partially solved puzzles: hard/3867 reaches in 60 s what took 300 s, webpbn 7290
// explores 0.79% instead of 0.14%; the corpus has 9.3% more branch nodes and 27%
// fewer probes. 47 against 31, 60 s: 7785 +21%, 9798 +19%, four others level,
// corpus nodes +1.7%, 7382 12.7 -> 10.8 s, 12130 2.8 -> 1.9 s. 63 grows the corpus
// 37% and loses 7290 4.4x; 16 is half the gain.
constexpr int kSmallNoProbe = 47;

// Count mode: a region of at most kSweepBelow unknown cells (any region once
// probing is latched off) is counted by a sweep, which branches on the first
// unknown cell row by row or column by column. The state cache keys on what the
// lines still admit, so a sweep is a DP over the states of the lines it cuts. Which
// of the four directions is short differs by puzzle by 5-100x, so a region that
// kSweepRace branch nodes do not finish is estimated in each (Sweeper::estimate).
// The share explored in a few thousand nodes is no guide: it ranked hard/3867's
// best direction last (33.7G instructions against 16-25G by the sampling's luck,
// 13.7G at best).
//
// kSweepBelow (instructions over 2 to 4 sampling seeds): at 200 hard/3867 2.3 times,
// hard/23210 +17%; at 150 +54% and +30%, easy_large/36950 +59%; at 350 hard/23210
// +11%, easy_medium/8098 +26%.
//
// Not shipped: a correction of the estimates learned from finished sweeps (no gain);
// taking the border line with the fewest unknowns next, up to 9x the nodes of the
// best direction, or in each state that of the next two in the tuned order
// (medium/18297 +19%; of the next eight over 6 times); keying only the nodes where a
// sweep enters a new line, 1.1x (easy_large/12534) to 2.3x (medium/38332) the nodes;
// sweeping a root of so few cells whole instead of branching on it once
// (instructions over 4 to 8 seeds: medium/38332 +17%, easy_medium/38583 -40%, seven
// others within 10%). Not built: sweeping from both ends to a line where the states
// of the two sides are joined. Both ways a sweep has about as many states at a line,
// and most of them at the same one: counted exactly, before the cost of the join, it
// would save none of hard/3867's and extreme/30254's nodes, 2% of insane/7785's and
// 3% of medium/38332's, and by the estimates none of extreme/2712's. Nor do stronger keys: of the states that begin a line on
// medium/38332 98 in 100 leave another set of fillings than any other there.
constexpr int kSweepBelow = 250;
constexpr int kSweepRace = 2000;
// Where states are met again (see kTuneRare), the direction that won last first
// runs for kSweepAgain times what the last sweep took, up to kSweepAgainMost, as
// the regions of a search are much alike. Over sampling seeds (20 but where given),
// instructions: hard/3867 -9%, hard/23210 -3%, medium/38332 -7%, easy_large/40244
// -7%; easy_medium/38583 -5%, easy_large/36950 -1%, easy_medium/12130 +5%,
// easy_large/7382 +7% (16); extreme/30254 level (6), extreme/2712 -3% (11),
// insane/7785 +5% (4). Not shipped: without a limit (hard/3867 -12%, but
// extreme/30254 +24%); at 1 times (hard/23210 +3%); where few states are met again
// (medium/18297 +11%).
constexpr double kSweepAgain = 0.5, kSweepAgainMost = 100000;
// The race runs the direction whose sweep is thought to take the fewest nodes for
// the chance to finish (SweepOdds), until that figure is kSweepHold times the next
// direction's. The estimate of the direction that won last counts 1 / kSweepLoyal.
// Against running the least estimate for three times that, over sampling seeds, the
// mean and the most instructions: medium/18297 19.4G and 43G to 19.0G and 24G (22
// seeds), extreme/30254 120G and 223G to 100G and 115G (9), hard/3867 18.2G and 33G
// to 18.4G and 25G (10); hard/23210, easy_large/7382 and medium/38332 within 10% on
// the mean (10), extreme/2712 level and insane/7785 7% more (3). Not shipped:
// loyalty of 2 (hard/3867 20.6G) and of 1 (20.1G), a hold of 2 (hard/23210 3.8G
// against 3.4G); loyalty times 1.4 for each win in a row, up to 2.8 (hard/3867
// twice the instructions over 6 seeds, hard/23210 -4% over 20, medium/18297 -1%
// over 24).
constexpr double kSweepLoyal = 1.4, kSweepHold = 4.0;
// After kSweepTried nodes a small region is counted line by line instead (LayerCount),
// by its bound on the keys, and after the estimates one that is thought to take fewer
// fillings that way than kNodeFillings for each node of the best sweep:
// kBoundFillings times the bound to the power kBoundPower. That was within a factor
// of 4 for most of 22 regions of ten puzzles with bounds of 7e5 to 1.2e10. At a
// kMostKeysEver of 2e10 insane/7785 takes twice the cycles (4 sampling seeds), as
// its regions of 3.0e10 and 3.4e10 are swept; from 1.2e11 on extreme/30254 takes
// twice as many, for regions of 115M to 268M fillings and 3 GiB. It is given up
// after as many fillings as take about as long as the sweep, kLayersNode a node. Not
// shipped: one on trial too (level on 14 puzzles after the estimates, up to +1.4%
// instructions before them as well). Instructions over 8 sampling seeds: a kMostKeys
// of 1e9 hard/3867 +19%, as one region of 12M fillings is swept first, and
// easy_large/36950 +35%; over the corpus one of 7e9 takes 3% more, as
// easy_medium/8424 takes twice as many. After a sweep of kSweepRace nodes instead,
// easy_medium/108 and trivial/35648 twice as many and five others +20 to +45%; after
// one of 50 to 300 nodes level. Nor is it made longer by what the bound says of the
// fillings, 0.003 to 0.03 nodes for each: easy_large/5281 no longer takes twice as
// many, but easy_medium/30110 three times and easy_small/4774 +28%. Level on 16
// puzzles (8 sampling seeds): a kNodeFillings of 6, 24 and 48, and a kLayersNode of
// 64 but for easy_medium/8098 (+5%); one of 16 takes 39% more on hard/23210.
constexpr int kSweepTried = 100;
constexpr double kMostKeys = 5e9, kMostKeysEver = 5e10, kNodeFillings = 12, kBoundFillings = 5.6, kBoundPower = 0.65;
constexpr std::uint64_t kShapeFillings = 100000;  // from which a region's count is kept by its shape
constexpr std::uint64_t kLayersNode = 32, kMostFillings = 30000000;
constexpr double kSweepStep = 1.2;  // a direction's next run takes it to this many times the nodes it had, at least
constexpr double kSweepFirst = 0.25;  // and its first to this share of its estimate
// An estimate stops at this many times the least so far. Over four sampling seeds
// of seven puzzles 8 takes 2.8% more instructions on average, 1.3 on hard/23210 1.6
// times as many.
constexpr double kSweepHopeless = 2.0;
// The direction that won last is estimated first. The others are not where it won
// the last two sweeps of over kSweepRace nodes, the very last sweep was one of them,
// and it is thought to take less than kSweepSure times the nodes its estimate took.
// Instructions over 8 sampling seeds: easy_large/7382 -11%, medium/18297 -2%,
// hard/23210 -5% (16), insane/7785 -4% and extreme/30254 level (4), extreme/2712 -1%
// (2), three others level. Not shipped: after one win of any length (hard/3867 +5%, as
// a sweep of 443 nodes settles it) or of over kSweepRace nodes (extreme/2712 +58%,
// insane/7785 +9%); after four without the limit (insane/7785 +6%); counting a shorter
// sweep of another direction as the end of a row (medium/18297 level).
constexpr double kSweepSure = 40.0;
// While probing is on and states are met again, up to kRounds more estimates are
// averaged into the first ones while the least is over kRoundPays times what they all
// took. From one 32 samples rank the directions by luck, and an average ranks them
// better than as many samples at once do: those come out too high alike, as most
// meetings of states go unseen. Instructions over 16 sampling seeds:
// easy_medium/38583 -21%, medium/38332 -9%, hard/3867 and hard/23210 level; over 8
// and 4 extreme/2712 -14%, as one seed no longer takes 2.5 times the others',
// extreme/30254 +3%, insane/7785 -5%. Not shipped: two at once everywhere
// (easy_large/40244 and easy_large/7382 +12%), also while probing is switched off
// (hard/30532 +35%), at 10 times what they took (medium/18297 +11%), up to seven
// (hard/3867 +3%); two of half the samples each for the finer estimates below
// (level), four (hard/3867 +13%). Nor a cap on a layer's states by how many of its
// samples met once and twice (Chao's estimate): it took the error of 256 samples on
// medium/38332 from 170 times to 2, but is too low where a few states take most
// paths, in some directions alone, and hard/3867 took 2.5 times the instructions,
// averaged with the other or not.
constexpr int kRounds = 3;
constexpr double kRoundPays = 30.0;
// The directions within kSweepFar of the least are estimated again from kFiner
// times the samples once the runs since the last estimates took kFinerPays times
// the nodes that costs, and either a direction ran kSweepOutran times its estimate
// or what is left is thought to take kFinerWorth times that cost. The state table
// holds what the runs finished, so these estimates are of what is left. Regions of
// some 750 cells were estimated over 100 times too short from 32 samples. Not
// shipped: more samples before any run (hard/30532 eight times the instructions);
// only once one outran its estimate (extreme/30254 193G instructions against 102G,
// medium/18297 20.7G against 19.3G, but hard/3867 16.7G against 18.4G and
// extreme/2712 553G against 705G); the coarser estimate averaged into the finer one
// (hard/3867 +4%, four others level, 8 seeds); more samples before a trial is given
// up (five corpus puzzles level over 8 seeds, extreme/2712 and extreme/30254 over
// 4).
// None are made while the direction ahead won last and is thought to take less than
// kSweepProven times what that sweep took, as they seldom change it. Instructions:
// hard/23210 -8% (16 seeds), hard/3867 -3% (12), extreme/2712 -19% (3),
// extreme/30254 -10% (2), four others level (8). Not shipped: waiting for 10 times
// the cost whoever is ahead (hard/3867 +3%, extreme/2712 -2% and +24%), for 20 times
// (hard/3867 +20%) or for 1 (medium/38332 +61%); estimating only the nearest two
// again (hard/3867 +18%).
constexpr std::size_t kFiner = 8;
constexpr double kFinerPays = 3.0, kFinerWorth = 10.0, kSweepOutran = 1.5, kSweepFar = 8.0, kSweepProven = 4.0;
// The deviation of log2(nodes / estimate) at 32, 256 and 2048 samples.
constexpr double kSpread[] = {2.0, 1.4, 0.9};
// A region thought to take kAcrossFrom nodes may be swept in a way that first takes
// some lines across (SweepWay): 713 cells of extreme/2712 take 0.40M nodes by the
// last 9 columns and then the rows, 2.5M by the rows alone. Once the runs took
// kAcrossAfter times the nodes of the estimates, or a trial looks hopeless, the race
// estimates all such ways of kAcross lines, the best kAcrossKept of them kRounds
// times more and kAcrossFiner of those twice from kFiner times the samples. Those thought
// to take 1 / kAcrossGain of the nodes join it. Looks that found none take one node
// in kAcrossShare at most, but for the first. 32 and 256 samples err by 5 to 100
// times here, each on other ways, so the log mean of the two ranks them better than
// either, and one with those of 2048 samples better than the last alone: with one
// seed of 24 extreme/2712 kept to a way thought to take 69M nodes from 256 samples
// and 1.1M from 2048 for all of its 10M (107G instructions, 59G now). A way that won
// a sweep of kAcrossLearnt nodes joins the race of each later region thought to take
// kAcrossKnown from its start, and no others are looked for. Its estimates count for
// less by as much as it beat those of the four directions, up to kAcrossTrust times,
// the finer ones by the root of that. Instructions over sampling seeds: extreme/2712
// 189G to 98G (24), extreme/30254 +6% (8), mostly for looks that find nothing; ten
// others level (8), whose regions are smaller. Not shipped, extreme/2712 over 24
// seeds: a fixed trust of kAcrossTrust 140G against 118G; without it at 2048 samples
// 111G against 98G; letting in all that are thought shorter (extreme/30254 +31%);
// looks from any size on (hard/23210 +31%, easy_large/40244 +46%).
// In a region thought to take kAcrossFrom nodes the known way's neighbours in kAcross
// are estimated too, and the best of the three joins: 32 samples settle the first width
// by luck, and extreme/2712 took its last 6 columns first where the last 9 take 15 to
// 30% fewer nodes. Not shipped, extreme/2712: 256 samples three times instead of twice
// (+5%, 8 seeds), once (level, 18 seeds, but not with the one that ships) or with all
// the weight (+10%); some lines along before or between those
// across, or some from either end (true nodes of three regions level to -15%).
constexpr int kAcross[] = {3, 6, 9, 12, 18, 24};
constexpr double kAcrossFrom = 1e6, kAcrossAfter = 4, kAcrossGain = 4, kAcrossShare = 100;
constexpr std::size_t kAcrossKept = 5, kAcrossFiner = 3;
constexpr double kAcrossKnown = 20000, kAcrossLearnt = 50000, kAcrossTrust = 10;
// Which of two neighbouring lines a sweep takes first changes the states between
// them alone, so the order is tuned pair by pair from the same samples
// (SweeperBase::tune), once the first estimates think a sweep of kTuneFrom nodes is
// ahead. The samples count the paths to a state, not the states, so this holds only
// where few states are met again: with fewer than one lookup in kTuneRare a hit. With
// probing switched off that is asked only after kTuneLatched lookups, as a first sweep
// meets few states in its first nodes and many later: hard/23210 +12% over 16 seeds
// when asked at 2200, medium/18297 +8% over 8 when never.
// Instructions over eight sampling seeds: medium/18297 -24%, easy_large/40244 -4%.
// The tuned direction keeps its estimate if the next one is higher, as tuning only
// shortens it: 32 samples can come out five times too high, and another direction
// then runs for most of a sweep (medium/18297 -8% over 28 seeds, two others level;
// the mean of the two +3%, and 128 samples +50%, as those are weighed otherwise
// than the other directions' 32).
// Not shipped, medium/18297 over 12 seeds: 32 or 128 samples to tune by, tuning from
// 25000 or 100000 nodes on, swaps for any gain (+2 to +19%); two passes at a time,
// swaps for a tenth alone (level); each direction tuned once (+28%).
// Not shipped: tuning whatever the hits (hard/3867 2.4 times the nodes,
// medium/38332 1.8 times); the line with the fewest open cells or fillings among
// the next two to six (medium/18297 down to -21%, but hard/23210 2.4 to 6.6 times);
// trying pairs both ways while a sweep runs, whatever the hits: five corpus puzzles
// -4% and extreme/30254 -14% (8 seeds), but extreme/2712 +10% (11) and insane/7785
// +6% (4), and that only with a swap for no less than half the cost and the
// estimates made on the lines as they lie, else extreme/2712 +41%.
constexpr double kTuneRare = 24, kTuneFrom = 50000;
constexpr std::uint64_t kTuneAfter = 1000, kTuneLatched = 20000;  // lookups
constexpr std::uint64_t kTuneShare = 4;     // tuning takes one node in so many
constexpr std::size_t kTuneSampled = 64;
// Past kSweepBelow a sweep is a trial, made once probes settle nothing more
// (easy_large/7382 -15% instructions, 8 sampling seeds; others level). Whether it
// beats probing varies by orders of magnitude between regions of one size, so a
// region of up to kTrialBelow cells is given back to probing when the estimate or
// the trial comes to kTrialCap times the search's work so far (probes and branch
// nodes, less the trials given up). None starts before kTrialStart of that work, nor
// while the trials given up outweigh it, so they cost a bounded factor at worst. At
// a cap of 6, before the two rules below (2 to 8 sampling seeds), insane/7785 -15%,
// extreme/30254 -14%, extreme/2712 +12%, hard/3867 +23%. Not shipped: a cap that
// grows with the search's work past a million (three far puzzles level, 2 to 4
// seeds); racing two directions to the end, hard/3867 slower and medium/18297 1.5x
// the nodes; no size limit, easy_large/27174 -33% instructions but medium/18297
// 2.5x, easy_large/32291 7x and hard/30532 60x; sweeping the root, which in its best
// direction would save hard/3867 a third and insane/7785 a fifth, but from 2048
// samples hard/3867's second best, four times as long, is thought the best. Other
// limits (2 sampling seeds): 900 cells medium/18297 4.5 times, easy_large/7382 +20%,
// easy_large/32291 +19%; 1200 cells 7 times, +30% and 5 times, hard/30532 6 times.
// Other caps (3 and 4): 2 medium/18297 +7%, others level; 5 easy_large/40244 +19%,
// hard/23210 +5%. Other kTrialStarts (16): at 10000 hard/23210 +22%, easy_large/40244
// +38%, easy_large/7382 -5% and hard/3867 -6% (4); at 40000 easy_large/7382 +63%.
constexpr int kTrialBelow = 800;
constexpr double kTrialCap = 3.0;
// An estimate stops at what the trial has left, so one that gets there counts
// kTrialHopeless times as much; and before a trial is given up finer ones are made
// where they cost under 1 / kFinerWorth of that. With the trials after the probes,
// instructions: extreme/30254 -22% (8 seeds), extreme/2712 (16) and insane/7785 (4)
// level. Without the finer ones extreme/2712 +20% (6), as a sweep of 10M nodes was
// thought to take over 30M; without kTrialHopeless extreme/30254 -3%. Not shipped: a
// cap of 5 instead (extreme/2712 +19%); trials before the probes until regions come
// out dead (extreme/2712 +20%, 8); finer estimates as well once the direction that
// won last outran its own (insane/7785 +10%, extreme/2712 +43%).
constexpr double kTrialHopeless = 4.0;
// Nor is one given up when nearly through: once its longest run, over half of its nodes,
// is thought to have less than half of kTrialMore times those left, it gets that many
// more, once. That is asked where the estimate costs under 1 / kTrialLook of the trial.
// 805 cells of extreme/2712 were given up after 4.4M nodes of 4.9M. With the neighbours
// above, instructions: extreme/2712 -22% (18 seeds), extreme/30254 -9% (3), insane/7785
// (1) and 13 puzzles of the corpus (8) the same.
constexpr double kTrialMore = 0.5, kTrialLook = 4.0;
// Nor is one made where a branch is better: where regions without a solution took
// most of the nodes of the trials that ended, and the two halves are thought to take
// fewer than the whole, each kTrialHalves cells that a branch settles halving a
// sweep. A branch cuts dead states short, but the living ones are counted in both
// halves. Instructions over 8 seeds: medium/18297 -42%, easy_large/40244 -6%.
// In living regions too extreme/2712 +60% (4); 30 and 40 cells instead of 20 cost
// medium/18297 2%.
constexpr double kTrialHalves = 20.0;
constexpr std::uint64_t kTrialStart = 20000;
// By the same measure a branch is chosen in count mode while kDeadShare times as many
// branch values had no solution as had one, from kDeadChildren such on: the cell
// whose two halves are thought to take the fewest nodes together. Elsewhere it is the
// cell whose lesser probe settles the most, as living states are counted in both
// halves. Instructions over 8 sampling seeds: easy_large/27174 -67%, medium/18297
// -37%, hard/30532 -10%, easy_large/40244 +3%, easy_large/32291 2.2 times. Not
// shipped (over 6 or 8 draws of ties): everywhere, hard/30532 2.5 times, easy_large/7382
// +40%; 15 cells instead of kTrialHalves easy_large/27174 +74%, 25 and 30
// medium/18297 +17% and +28%; a share of 3 or 30 medium/18297 +6% and +16%;
// fills in bits of the lines' fillings lost (easy_large/27174 3 to 33 times the
// branches); ending a pass once 70% of its cells in a row settled nothing
// (medium/18297 3.3 times).
constexpr std::uint64_t kDeadChildren = 8, kDeadShare = 10;
// That sum as a number of cells, at most the lesser of the two fills.
inline double dead_score(int a, int b) {
    return std::min(a, b) - kTrialHalves * std::log2(1 + std::exp2(-std::abs(a - b) / kTrialHalves));
}
std::uint64_t g_stat_race_roots = 0, g_stat_race_ran = 0;

// NONOGRAM_BRANCH_K=<k> (stats build only): score branch cells by k*min - max. 4-8
// halve 9-Dom's tree and cut webpbn 12548 13x, but 18297 grows 7-18x, and k=3 grows
// medium/3929 by 50%, so it is not shipped.
#ifdef NONOGRAM_STATS
const bool g_branch_k_set = env_knob("BRANCH_K") != nullptr;
const double g_branch_k = g_branch_k_set ? std::atof(env_knob("BRANCH_K")) : 0.0;
#else
constexpr bool g_branch_k_set = false;
constexpr double g_branch_k = 0.0;
#endif

// NONOGRAM_DEBUG_IMPL=<n> (stats build only): implication graph. A probe p=c that
// settles q=v yields p_c -> q_v and its contrapositive q_!v -> p_!c (Wu et al.
// 2013's FP2; only paths with a contrapositive edge can add anything to
// propagation). A literal that reaches its own negation is false. 1 counts the
// cells that forces at each branch node, 2 commits them and restarts the node. Not
// shipped: 9-Dom 10 forced cells over 3,232 nodes (one node fewer), extreme/6574
// none over 154, easy_large/5281 3 and a slightly larger tree.
#ifdef NONOGRAM_STATS
const int g_debug_impl = env_knob("DEBUG_IMPL") ? std::atoi(env_knob("DEBUG_IMPL")) : 0;
// NONOGRAM_ANYTIME_TB=1 breaks anytime-mode ties on the max toward the larger min,
// =2 toward the smaller (shipped: first found).
const int g_anytime_tb = env_knob("ANYTIME_TB") ? std::atoi(env_knob("ANYTIME_TB")) : 0;
// NONOGRAM_BRANCH_MAX=1 scores branch cells by the larger probe fill, as anytime
// mode, in every mode. Not shipped: count mode then clears dead and sparse subtrees
// far faster (in 300 s pikachu 47% of the space against 10%, 7785 50% against 8%),
// but the corpus has 24% more branch nodes and 9x the probes, 9-Dom 3,232 ->
// 114,021 nodes, 6574 154 -> 102,529.
const bool g_branch_max = env_knob("BRANCH_MAX") != nullptr;
// NONOGRAM_FIRST_VAL=1 explores first the branch value whose probe settled FEWER
// cells.
const bool g_first_val_low = env_knob("FIRST_VAL") != nullptr;
// NONOGRAM_NO_SKIP=1 never latches the probing shut-off in default mode.
const bool g_no_skip = env_knob("NO_SKIP") != nullptr;
// NONOGRAM_SMALL_NOPROBE=<n> overrides kSmallNoProbe (0 disables it).
const int g_small_noprobe = env_knob("SMALL_NOPROBE") ? std::atoi(env_knob("SMALL_NOPROBE")) : kSmallNoProbe;
// NONOGRAM_EARLY_SOLVE=1 (anytime mode): stop the probe pass at the first probe
// that completes the grid and branch on that cell. Not shipped: pikachu --anytime
// --max 300000 takes 6% fewer probes, wall within noise.
const bool g_early_solve = env_knob("EARLY_SOLVE") != nullptr;
// NONOGRAM_PROBE_WINDOW / NONOGRAM_PROBE_THRESH: the shut-off's window and yield
// threshold. NONOGRAM_SWEEP_BELOW / NONOGRAM_SWEEP_RACE / NONOGRAM_TRIAL_BELOW:
// kSweepBelow, kSweepRace and kTrialBelow (0: no trials).
const int g_trial_below = env_knob("TRIAL_BELOW") ? std::atoi(env_knob("TRIAL_BELOW")) : kTrialBelow;
const int g_sweep_below = env_knob("SWEEP_BELOW") ? std::atoi(env_knob("SWEEP_BELOW")) : kSweepBelow;
const int g_sweep_race = env_knob("SWEEP_RACE") ? std::atoi(env_knob("SWEEP_RACE")) : kSweepRace;
const std::size_t g_probe_window = env_knob("PROBE_WINDOW") ? std::strtoull(env_knob("PROBE_WINDOW"), nullptr, 10) : 100;
const double g_probe_thresh = env_knob("PROBE_THRESH") ? std::atof(env_knob("PROBE_THRESH")) : 0.01;
// NONOGRAM_DEAD_WINDOW / NONOGRAM_DEAD_FRAC: the dead-work watchdog's.
const std::uint64_t g_dead_window = env_knob("DEAD_WINDOW") ? std::strtoull(env_knob("DEAD_WINDOW"), nullptr, 10) : 4096;
const double g_dead_frac = env_knob("DEAD_FRAC") ? std::atof(env_knob("DEAD_FRAC")) : 0.95;
// NONOGRAM_NO_STATE_CACHE=1 (count mode) turns the region state cache off.
const bool g_no_state_cache = env_knob("NO_STATE_CACHE") != nullptr;
// NONOGRAM_STATE_CACHE_PROBE_ONLY=1 looks every node up but takes no hit: against
// NONOGRAM_NO_STATE_CACHE=1, the cache's own cost on the same tree.
const bool g_state_cache_probe_only = env_knob("STATE_CACHE_PROBE_ONLY") != nullptr;
// NONOGRAM_NO_PROBE_SKIP=1 probes every cell both ways (see ProbeBounds).
const bool g_no_probe_skip = env_knob("NO_PROBE_SKIP") != nullptr;
#else
constexpr bool g_no_state_cache = false;
constexpr bool g_state_cache_probe_only = false;
constexpr bool g_no_probe_skip = false;
constexpr std::uint64_t g_dead_window = 4096;
constexpr double g_dead_frac = 0.95;
constexpr int g_debug_impl = 0;
constexpr int g_anytime_tb = 0;
constexpr bool g_branch_max = false;
constexpr bool g_first_val_low = false;
constexpr bool g_no_skip = false;
constexpr int g_small_noprobe = kSmallNoProbe;
constexpr bool g_early_solve = false;
constexpr int g_sweep_below = kSweepBelow;
constexpr int g_sweep_race = kSweepRace;
constexpr int g_trial_below = kTrialBelow;
constexpr std::size_t g_probe_window = 100;
constexpr double g_probe_thresh = 0.01;
#endif
// NONOGRAM_STATE_CACHE_YIELD=<x> overrides the state cache's gate (branch nodes
// saved per lookup below which a node-size bucket stops using it; 0 never gates, as
// `nodes.py` sets it). Read in every build. One node saved per ten lookups is
// break-even at the cost of a small branch node against a lookup.
const double g_state_cache_yield = env_knob("STATE_CACHE_YIELD") ? std::atof(env_knob("STATE_CACHE_YIELD")) : 0.1;
std::uint64_t g_stat_probe_pairs = 0, g_stat_probe_hits = 0;  // probe pairs, and those with a contradiction

// Probe memo. A probe solves the rows and columns of the cells it settles. If none
// of those lines has had a committed change since (on the solve() trail; a probe's
// own changes do not count), it comes out the same, so the memo answers it and the
// tree is the same. Each line carries the generation of its last committed change,
// a memo the one it was taken at: it is valid while no line it touched has a later
// stamp. When the generation wraps every memo is dropped, as a stale one read as
// valid would lose solutions. Not shipped (NONOGRAM_PROBE_MEMO=1 in the stats
// build): it answers 25-29% of the probes on hard/3867, easy_large/7382 and
// hard/23210, but the short, cache-hot ones: instructions 3867 (150k nodes) -5.3%,
// 7382 -3.8%, 12130 -0.4%, cycles +0.3%, +3.6% and +3.0%; at 1.5M nodes of
// hard/3867 instructions +1.7%. Memos only for probes of <= 12 cells are no better.
struct ProbeMemo {
    std::uint32_t gen = 0;          // 0 = none
    std::uint16_t fill = 0;         // cells the probe settled, itself included
    std::uint8_t ok = 0;            // consistent
    std::uint8_t pad = 0;
    std::uint64_t touched[3] = {};  // lines: rows, then columns at H + c
};
struct alignas(64) ProbeMemoPair { ProbeMemo v[2]; };  // [0] EMPTY, [1] FULL
static_assert(sizeof(ProbeMemoPair) == 64, "a cell's memo pair must be one cache line");
constexpr int kMemoWords = 3;
#ifdef NONOGRAM_STATS
const bool g_probe_memo = env_knob("PROBE_MEMO") != nullptr;
bool g_memo_enabled = false;              // this puzzle fits the memo: fast mode, H + W <= 192
#else
constexpr bool g_memo_enabled = false;    // every memo hook folds away
#endif
int g_memo_H = 0, g_memo_words = 0;
std::vector<ProbeMemoPair> g_memo;        // by row * W + col
std::vector<std::uint32_t> g_line_stamp;  // per line, the generation of its last committed change
std::uint32_t g_gen = 1;
std::uint64_t g_stat_memo_checked = 0, g_stat_memo_valid = 0;
inline void memo_next_gen() {
    if (++g_gen == 0) {  // wrapped: forget everything
        std::fill(g_memo.begin(), g_memo.end(), ProbeMemoPair{});
        std::fill(g_line_stamp.begin(), g_line_stamp.end(), 0u);
        g_gen = 1;
    }
}
inline void stamp_cell(int row, int col) {
    if (g_memo_enabled) {
        g_line_stamp[static_cast<std::size_t>(row)] = g_gen;
        g_line_stamp[static_cast<std::size_t>(g_memo_H + col)] = g_gen;
    }
}
thread_local double g_explored_mass = 0.0;  // a helper's (see crew.hpp) is of no use
std::atomic<int> g_stop_requested{0};
std::string g_stop_path;  // SolveState::path_string() when the stop was taken
double g_progress_interval = 0.0;
std::chrono::steady_clock::time_point g_progress_start, g_progress_next;

// Solutions in the finished subtrees: a node adds each child's count as it returns
// and takes its own total back when it returns to its parent. A region split's
// product joins once the split is complete.
thread_local u128 g_counted_so_far = 0;
bool g_first_solution_printed = false;

std::string u128_str(u128 v) {
    std::string s;
    do { s.insert(s.begin(), static_cast<char>('0' + static_cast<int>(v % 10))); v /= 10; } while (v != 0);
    for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<std::size_t>(i), ",");
    return s;
}

std::string eta_str(double seconds) {
    // A fraction below the print precision extrapolates to 1e60 seconds and
    // more, which "%.1fd" overflows the buffer with. The chain also sends NaN
    // to "inf".
    constexpr double year = 365.25 * 86400.0;
    char buf[64];
    if (seconds < 120.0) std::snprintf(buf, sizeof buf, "%.0fs", seconds);
    else if (seconds < 7200.0) std::snprintf(buf, sizeof buf, "%.1fmin", seconds / 60.0);
    else if (seconds < 172800.0) std::snprintf(buf, sizeof buf, "%.1fh", seconds / 3600.0);
    else if (seconds < 2.0 * year) std::snprintf(buf, sizeof buf, "%.1fd", seconds / 86400.0);
    else if (seconds < 1e6 * year) std::snprintf(buf, sizeof buf, "%.3gy", seconds / year);
    else std::snprintf(buf, sizeof buf, "inf");
    return buf;
}

// The total and the time are extrapolated from the explored fraction, which moves
// in jumps.
void print_progress_line(double elapsed) {
    const double frac = g_explored_mass;
    std::printf("progress: explored %.8f%% after %.0fs, counted %s so far", frac * 100.0, elapsed, u128_str(g_counted_so_far).c_str());
    if (frac > 0.0 && frac < 1.0) {
        std::printf(", est~%.3g total, eta~%s", static_cast<double>(g_counted_so_far) / frac, eta_str(elapsed / frac - elapsed).c_str());
    }
    std::printf("\n");
    std::fflush(stdout);
}

void maybe_print_progress() {
    const auto now = std::chrono::steady_clock::now();
    if (now < g_progress_next) return;
    print_progress_line(std::chrono::duration<double>(now - g_progress_start).count());
    g_progress_next = now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(g_progress_interval));
}
// 2^-d, and 0 for a d past the normal numbers: mass that small could never register.
inline double half_pow(std::uint64_t d) {
    const std::uint64_t bits = d < 1023 ? (1023 - d) << 52 : 0;
    double x;
    std::memcpy(&x, &bits, sizeof x);
    return x;
}
// Leaf mass is scaled by 1/k inside a k-region split, as each region's search sums
// to the split node's whole share.
thread_local double g_mass_scale = 1.0;

// For the stats build's search-area report.
const std::vector<std::vector<int>>* g_row_clues = nullptr;
const std::vector<std::vector<int>>* g_col_clues = nullptr;

// The fillings of a line of n cells, every `step`th from `cells`, that its known
// cells admit. A double, as they can exceed 2^63.
double count_line_completions(const std::int8_t* cells, std::size_t step, int n, const std::vector<int>& clue) {
    const int k = static_cast<int>(clue.size());
    auto at = [&](int i) { return cells[static_cast<std::size_t>(i) * step]; };
    // no_full[i] = no FULL cell in i..n-1
    std::vector<char> no_full(static_cast<std::size_t>(n) + 1, 1);
    for (int i = n - 1; i >= 0; --i) no_full[i] = no_full[i + 1] && at(i) != FULL;
    // f[i][j]: ways to fill cells i..n-1 with blocks j..k-1
    std::vector<double> f(static_cast<std::size_t>(n + 2) * (k + 1), 0.0);
    auto F = [&](int i, int j) -> double& { return f[static_cast<std::size_t>(i) * (k + 1) + j]; };
    for (int i = n; i >= 0; --i) {
        for (int j = k; j >= 0; --j) {
            if (j == k) { F(i, j) = no_full[i] ? 1.0 : 0.0; continue; }
            if (i >= n) { F(i, j) = 0.0; continue; }
            double v = 0.0;
            if (at(i) != FULL) v += F(i + 1, j);
            const int b = clue[j], end = i + b;
            if (end <= n) {
                bool ok = true;
                for (int t = i; t < end && ok; ++t) ok = at(t) != EMPTY;
                if (ok) {
                    if (end == n) v += (j + 1 == k) ? 1.0 : 0.0;
                    else if (at(end) != FULL) v += F(end + 1, j + 1);
                }
            }
            F(i, j) = v;
        }
    }
    return F(0, 0);
}
// Latched (no-probing) subtrees of 2^i .. 2^(i+1)-1 nodes, without a solution and
// with one.
std::uint64_t g_stat_dead_hist[40] = {};
std::uint64_t g_stat_live_hist[40] = {};
std::uint64_t g_stat_all_nodes = 0;
std::uint64_t g_stat_impl_nodes = 0, g_stat_impl_nodes_forced = 0, g_stat_impl_forced = 0, g_stat_impl_dead = 0;
std::uint64_t g_stat_impl_edges = 0;
// For each successful probe its cell, then the cells it settled, as (trail_pack <<
// 1) | (val == FULL).
std::vector<int> g_impl_rec;
std::vector<int> g_impl_off;

inline std::uint16_t load_u16(const unsigned char* p) { std::uint16_t v; std::memcpy(&v, p, 2); return v; }
inline std::uint32_t load_u32(const unsigned char* p) { std::uint32_t v; std::memcpy(&v, p, 4); return v; }
inline void store_u16(unsigned char* p, std::uint16_t v) { std::memcpy(p, &v, 2); }
inline void store_u32(unsigned char* p, std::uint32_t v) { std::memcpy(p, &v, 4); }

class FastLineCache {
public:
    void set_grow_ahead(bool e) { grow_ahead_ = e; }

    void init(int key_words, std::size_t budget_bytes) {
        kw_ = key_words;
        hdr_ = 8 * static_cast<std::size_t>(kw_);
        slot_shift_ = (kw_ <= 2) ? 5 : 6;
        inline_cap_ = (std::size_t{1} << slot_shift_) - hdr_ - 4;
        std::size_t want = std::max<std::size_t>(budget_bytes >> slot_shift_, kMinSlots);
        max_slots_ = kMinSlots;
        while (max_slots_ * 2 <= want) max_slots_ *= 2;
        base_ = first_;
        nslots_ = mask_ = 0;
        arena_.clear();
    }
    // Until then nothing is kept: propagation alone meets one line in 13 again
    // (39 small puzzles), and nine in ten puzzles need no more.
    void open() { alloc(kMinSlots); }

    int key_words() const { return kw_; }
    std::size_t header_offset() const { return hdr_; }
    const std::uint8_t* arena() const { return arena_.data(); }

    static std::uint16_t full_tag(std::uint16_t tag, std::uint64_t h) {
        return static_cast<std::uint16_t>(~(tag | (((h >> 26) & 63) << 10)));
    }
    // From the tag's complement: the tag is below 1024, so bits 10-15 of ~tag
    // are set and the or-and-complement is one xor.
    static std::uint16_t full_tag_n(std::uint16_t ntag, std::uint64_t h) {
        return static_cast<std::uint16_t>(ntag ^ (((h >> 26) & 63) << 10));
    }

    // A miss remembers the empty slot it stopped at for the insert that
    // follows. KW: the key's word count, 0 for the runtime kw_, with which hash
    // and compare become loops.
    template <int KW>
    unsigned char* find(const std::uint64_t* key, std::uint16_t tag) {
        return find<KW>(key, tag, hash<KW>(key, tag));
    }
    void prefetch(std::uint64_t h) const { __builtin_prefetch(slot(h & mask_)); }
    template <int KW>
    unsigned char* find(const std::uint64_t* key, std::uint16_t tag, std::uint64_t h) {
        return find<KW>(view(), key, static_cast<std::uint16_t>(~tag), h);
    }

    // The table's geometry for a drain's locals: the drain's byte stores alias
    // every member, so through `this` all would be reloaded after each. To be
    // refreshed after every miss, as insert() may grow the table.
    struct View {
        unsigned char* base;
        std::size_t mask;
        int shift;
        std::size_t hdr;
    };
    View view() const { return View{base_, mask_, static_cast<int>(slot_shift_), hdr_}; }
    template <int KW>
    static void prefetch(const View& v, std::uint64_t h) {
        const int shift = KW > 0 ? (KW <= 2 ? 5 : 6) : v.shift;
        __builtin_prefetch(v.base + ((h & v.mask) << shift));
    }
    // ntag: the line's complemented tag (the low 16 bits of g_row_tag /
    // g_col_tag).
    template <int KW>
    unsigned char* find(const View& v, const std::uint64_t* key, std::uint16_t ntag, std::uint64_t h) {
        const std::size_t hdr = KW > 0 ? 8 * static_cast<std::size_t>(KW) : v.hdr;
        const int shift = KW > 0 ? (KW <= 2 ? 5 : 6) : v.shift;  // as init() sets it
        std::size_t idx = h & v.mask;
        const std::uint16_t tag = full_tag_n(ntag, h);
        for (;;) {
            if (g_debug_stats) ++g_stat_probe_steps;
            unsigned char* s = v.base + (idx << shift);
            const std::uint16_t t = load_u16(s + hdr);
            if (t == kEmptyStored) { miss_slot_ = s; miss_tag_ = tag; return nullptr; }
            if (t == tag && keys_equal<KW>(s, key)) return s;
            idx = (idx + 1) & v.mask;
        }
    }

    // Precondition: find() of the same key has just returned nullptr.
    unsigned char* insert(const std::uint64_t* key, std::uint16_t tag, const LineSolveResult& res) {
        std::uint8_t* out;
        unsigned char* const s = insert<0>(key, tag, res.total != 0, res.deductions.size(), out);
        for (const int enc : res.deductions) *out++ = static_cast<std::uint8_t>(deduce_pos(enc) | (deduce_val(enc) << 7));
        return s;
    }
    template <int KW>
    __attribute__((always_inline)) unsigned char* insert(const std::uint64_t* key, std::uint16_t tag, bool sat, std::size_t n, std::uint8_t*& out) {
        const std::size_t hdr = KW > 0 ? 8 * static_cast<std::size_t>(KW) : hdr_;
        unsigned char* s;
        std::uint16_t ftag;
        // Load factor 1/8: a collision's extra step is a line no prefetch
        // fetched. Against 1/3, hard/3867 at 1.5M nodes took 0.07 extra steps a
        // lookup instead of 0.21 and 8% fewer cycles (1/6: -5%, 1/4: -2%). With
        // a budget of 128 MB, full inside those nodes, 1/8 had 23% more misses
        // and still -4.5% (1/6 -5.8%). Not shipped: growing at 1/8 but filling
        // to 1/3 at the budget, -2% there; prefetching the next slot too, at
        // 1/3, -3% for +1% instructions. A table that a nearer cache holds has
        // cheap extra steps.
        if (nslots_ == 0) {
            s = first_;
            ftag = kEmptyStored;
            arena_.clear();
        } else if ((count_ + 1) * (nslots_ <= kNearSlots ? 2 : 8) > nslots_) {
            if (nslots_ >= max_slots_) {
                clear_slots();  // OOM-safe generational eviction (cold path)
            } else {
                grow();
            }
            const std::uint64_t h = hash(key, tag);
            s = free_slot(h);
            ftag = full_tag(tag, h);
        } else {
            s = miss_slot_;  // precondition: find(key, tag) just missed
            ftag = miss_tag_;
        }
        std::memcpy(s, key, hdr);
        store_u16(s + hdr, ftag);
        if (g_debug_stats) ++g_stat_ded_hist[n];
        s[hdr + 2] = static_cast<std::uint8_t>(n);
        std::uint8_t flags = sat ? kFlagSat : 0;
        if (n <= inline_cap_) {
            out = s + hdr + 4;
        } else {
            flags |= kFlagSpilled;
            store_u32(s + hdr + 4, static_cast<std::uint32_t>(arena_.size()));
            arena_.resize(arena_.size() + n);
            out = arena_.data() + (arena_.size() - n);
        }
        s[hdr + 3] = flags;
        ++count_;
        return s;
    }

    // The tag's part in the hash, kept per line (g_row_tag / g_col_tag): its
    // low 16 bits are the tag's complement, the upper 48 a multiply's.
    static std::uint64_t tag_mul(std::uint16_t tag) {
        return ((static_cast<std::uint64_t>(tag) * 0x9E3779B97F4A7C15ULL) & ~0xFFFFULL) | static_cast<std::uint16_t>(~tag);
    }
    template <int KW = 0>
    std::uint64_t hash(const std::uint64_t* key, std::uint16_t tag) const {
        return hash_tm<KW>(key, tag_mul(tag));
    }
    template <int KW = 0>
    std::uint64_t hash_tm(const std::uint64_t* key, std::uint64_t t) const {
        const int kw = KW > 0 ? KW : kw_;
        // The 32-bit result indexes tables of up to 2^26 slots, with the tag's
        // six hash bits (26-31) above the index.
        std::uint64_t h = _mm_crc32_u64(t, key[0]);
        if (kw >= 2) h = _mm_crc32_u64(h, key[1]);
        if (kw >= 3) h = _mm_crc32_u64(h, key[2]);
        if (kw >= 4) h = _mm_crc32_u64(h, key[3]);
        return h;
    }

    template <int KW = 0>
    bool keys_equal(const unsigned char* s, const std::uint64_t* key) const {
        // Three words as one 32-byte compare take 3 instructions a lookup
        // instead of 7, but the drain's frame is then realigned, with a
        // vzeroupper at every call and return: -0.15% and +0.5% instructions on
        // hard/3867 for two forms of it.
        if (KW == 2 || KW == 3 || KW == 4) {
            __m128i d = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(key)));
            if (KW == 4) {
                d = _mm_or_si128(d, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16)),
                                                  _mm_loadu_si128(reinterpret_cast<const __m128i*>(key + 2))));
            } else if (KW == 3) {
                // Words 1 and 2, overlapping the first compare.
                d = _mm_or_si128(d, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 8)),
                                                  _mm_loadu_si128(reinterpret_cast<const __m128i*>(key + 1))));
            }
            return _mm_testz_si128(d, d) != 0;
        }
        const int kw = KW > 0 ? KW : kw_;
        std::uint64_t diff = 0;
        for (int w = 0; w < kw; ++w) {
            std::uint64_t v;
            std::memcpy(&v, s + 8 * static_cast<std::size_t>(w), 8);
            diff |= v ^ key[w];
        }
        return diff == 0;
    }

private:
    static constexpr std::size_t kMinSlots = 1u << 10;  // 32 KiB at 32-byte slots
    static constexpr std::size_t kNearSlots = 1u << 13;  // a nearer cache holds as many

    unsigned char* slot(std::size_t idx) const { return base_ + (idx << slot_shift_); }

    unsigned char* free_slot(std::uint64_t h) {
        std::size_t idx = h & mask_;
        while (load_u16(slot(idx) + hdr_) != kEmptyStored) idx = (idx + 1) & mask_;
        return slot(idx);
    }

    void alloc(std::size_t n) {
        buf_.allocate(n << slot_shift_, true);  // zero-filled: every slot free
        base_ = buf_.p;
        nslots_ = n;
        mask_ = n - 1;
        count_ = 0;
    }

    // Not shipped: keeping half of the entries through a clear (hard/3867 with
    // 128 MB: 8% fewer misses, but +4.4% cycles).
    void clear_slots() {
        std::memset(buf_.p, 0, buf_.bytes);
        count_ = 0;
        arena_.clear();
    }

    void grow() {
        SlotBuf old;
        old.swap(buf_);
        const std::size_t old_n = nslots_;
        const std::size_t slot_bytes = std::size_t{1} << slot_shift_;
        // Every doubling re-walks every entry, a DRAM miss each.
        std::size_t factor = old_n == kMinSlots ? 4 : old_n == kNearSlots || (grow_ahead_ && old_n >= kGrowAheadFrom) ? 8 : 2;
        while (factor > 2 && old_n * factor > max_slots_) factor /= 2;
        alloc(old_n * factor);
        for (std::size_t i = 0; i < old_n; ++i) {
            const unsigned char* s = old.p + (i << slot_shift_);
            const std::uint16_t t = load_u16(s + hdr_);
            if (t == kEmptyStored) continue;
            std::uint64_t key[kMaxFastCells / 32];
            std::memcpy(key, s, hdr_);
            std::memcpy(free_slot(hash(key, static_cast<std::uint16_t>(~t & 0x3FF))), s, slot_bytes);
            ++count_;
        }
    }

    static constexpr std::size_t kGrowAheadFrom = 1u << 20;  // slots
    bool grow_ahead_ = false;
    unsigned char* miss_slot_ = nullptr;
    std::uint16_t miss_tag_ = 0;
    int kw_ = 1;
    std::size_t hdr_ = 8;
    unsigned slot_shift_ = 5;
    std::size_t inline_cap_ = 20;
    std::size_t nslots_ = 0;
    std::size_t mask_ = 0;
    std::size_t count_ = 0;
    std::size_t max_slots_ = kMinSlots;
    SlotBuf buf_;
    unsigned char* base_ = nullptr;             // the slots: buf_'s, or first_ before open()
    alignas(64) unsigned char first_[64] = {};  // the last line solved, never found again
    std::vector<std::uint8_t> arena_;
};

FastLineCache g_fast_cache;
bool g_fast_mode = false;
std::size_t g_line_cache_budget = 0;  // LINE_CACHE_BUDGET_MB; a sweep's table takes half of it more
// The packed key cannot tell trailing EMPTY cells from cells beyond the line's end,
// so rows and columns of different lengths must not share entries; on square
// puzzles they do.
std::uint16_t g_tag_col_bit = 1;
// Set exactly for UNKNOWN cells.
constexpr std::uint64_t kUnknownBits = 0xAAAAAAAAAAAAAAAAULL;
// Per line FastLineCache::tag_mul() of its tag. One array, as two held two
// registers in a loop that spills.
std::vector<std::uint64_t> g_row_tag;
std::vector<std::uint64_t> g_col_tag;

// Per line, rows first.
std::vector<LineSweepMemo> g_line_memo;
std::vector<std::uint64_t> g_line_memo_arena;
// What settling a cell of line i to value v xors into its cross line's key, at [2 *
// i + v]: loaded by the value, so that write_intersection_many holds no shift
// count.
std::vector<std::uint64_t> g_cross_xor;

// The sweep memos: n + 1 words of forward and of backward states for a line of n
// cells. Only lines with an automaton have a use for them.
LineSweepMemo* lay_out_memos(const std::vector<const LineSpec*>& mapped_rows, const std::vector<const LineSpec*>& mapped_cols,
                             std::vector<LineSweepMemo>& memo, std::vector<std::uint64_t>& arena) {
    const std::size_t H = mapped_rows.size(), W = mapped_cols.size();
    std::size_t words = 0;
    for (const LineSpec* s : mapped_rows) if (s->automaton) words += 2 * (W + 1);
    for (const LineSpec* s : mapped_cols) if (s->automaton) words += 2 * (H + 1);
    memo.assign(words == 0 ? 0 : H + W, LineSweepMemo{});
    arena.assign(words, 0);
    if (words == 0) return nullptr;
    std::uint64_t* p = arena.data();
    for (std::size_t i = 0; i < H + W; ++i) {
        if (!(i < H ? mapped_rows[i] : mapped_cols[i - H])->automaton) continue;
        const std::size_t n = (i < H ? W : H) + 1;
        memo[i].fwd = p; p += n;
        memo[i].bwd = p; p += n;
    }
    return memo.data();
}

void set_line_tags(const std::vector<const LineSpec*>& mapped_rows, const std::vector<const LineSpec*>& mapped_cols) {
    g_row_tag.resize(mapped_rows.size());
    for (std::size_t i = 0; i < mapped_rows.size(); ++i)
        g_row_tag[i] = FastLineCache::tag_mul(static_cast<std::uint16_t>(mapped_rows[i]->id * 2));
    g_col_tag.resize(mapped_cols.size());
    for (std::size_t i = 0; i < mapped_cols.size(); ++i)
        g_col_tag[i] = FastLineCache::tag_mul(static_cast<std::uint16_t>(mapped_cols[i]->id * 2 + g_tag_col_bit));
    lay_out_memos(mapped_rows, mapped_cols, g_line_memo, g_line_memo_arena);
    const std::size_t lines = std::max(mapped_rows.size(), mapped_cols.size());
    g_cross_xor.resize(2 * lines);
    for (std::size_t i = 0; i < lines; ++i) {
        g_cross_xor[2 * i] = static_cast<std::uint64_t>(UNKNOWN ^ EMPTY) << (2 * (i & 31));
        g_cross_xor[2 * i + 1] = static_cast<std::uint64_t>(UNKNOWN ^ FULL) << (2 * (i & 31));
    }
}

// NONOGRAM_LINE_CACHE_LEGACY=1 takes the string-keyed cache for every puzzle, to
// test the two against each other.
void reset_line_cache(int height, int width, std::size_t budget_bytes, bool reserve_enabled) {
    const int max_line_len = std::max(height, width);
    g_line_cache_budget = budget_bytes;
    g_fast_mode = max_line_len <= kMaxFastCells && env_knob("LINE_CACHE_LEGACY") == nullptr;
    if (g_fast_mode) {
        g_fast_cache.init((max_line_len + 31) / 32, budget_bytes);
        g_fast_cache.set_grow_ahead(reserve_enabled);
        g_tag_col_bit = (height != width) ? 1 : 0;
    }
    auto& c = g_legacy_cache;
    c.clear();
    std::size_t per_entry = 295 + 2 * static_cast<std::size_t>(max_line_len);
    c.set_max_entries(std::max<std::size_t>(1, budget_bytes / per_entry));
    c.set_reserve_enabled(reserve_enabled);
}


// The cells settled, so that they can be undone in place. solve() owns one; a
// branch takes its size as a mark and reverts down to it. A probe has its own, as
// it reverts all it did.

// What the trail uses of std::vector<int>, and append(n), which hands back n new
// entries without zeroing them.
class CellTrail {
public:
    CellTrail() = default;
    ~CellTrail() { std::free(buf_); }
    CellTrail(const CellTrail&) = delete;
    CellTrail& operator=(const CellTrail&) = delete;

    std::size_t size() const { return static_cast<std::size_t>(end_ - buf_); }
    std::size_t capacity() const { return static_cast<std::size_t>(cap_ - buf_); }
    int* data() { return buf_; }
    const int* data() const { return buf_; }
    int* begin() { return buf_; }
    int* end() { return end_; }
    const int* begin() const { return buf_; }
    const int* end() const { return end_; }
    void clear() { end_ = buf_; }
    void reserve(std::size_t n) { if (n > capacity()) grow(n); }
    void resize(std::size_t n) { if (n > capacity()) grow(n); end_ = buf_ + n; }
    void push_back(int v) {
        if (end_ == cap_) grow(capacity() + 1);
        *end_++ = v;
    }
    // Unchecked: every entry is a distinct cell, and every Trail is reserved to
    // H * W before its first append. The stats build verifies.
    int* append(std::size_t n) {
        int* const p = end_;
#ifdef NONOGRAM_STATS
        if (static_cast<std::size_t>(cap_ - p) < n) {
            std::fprintf(stderr, "CellTrail::append: %zu entries past the reserved capacity\n", n);
            std::abort();
        }
#endif
        end_ = p + n;
        return p;
    }

private:
    __attribute__((noinline)) void grow(std::size_t want) {
        const std::size_t n = size();
        std::size_t cap = std::max(want, 2 * capacity());
        if (cap < 64) cap = 64;
        int* const nb = static_cast<int*>(std::realloc(buf_, cap * sizeof(int)));
        if (nb == nullptr) throw std::bad_alloc();
        buf_ = nb;
        end_ = nb + n;
        cap_ = nb + cap;
    }

    int* buf_ = nullptr;
    int* end_ = nullptr;
    int* cap_ = nullptr;
};

struct Trail {
    CellTrail changed_cell_indices;  // packed (row, col); see trail_pack
    // UNKNOWN counts per line at the last branch node, kept from the trail
    // alone: the node entry subtracts the entries pushed since `counted`,
    // revert_branch adds back those it pops. Counting in Picture instead, where
    // probes would pay too, cost pikachu --anytime 3.3% of instructions. Of the
    // solve() trail only.
    std::vector<int> row_unknown;
    std::vector<int> col_unknown;
    std::size_t counted = 0;
    // Rows by their unknown count as bitsets (row_words words each), and a
    // histogram of column counts, for the latched branch-cell scan.
    std::vector<std::uint64_t> row_bucket;
    std::vector<int> col_hist;
    // Off in count mode, whose sweeps never scan for a cell: then only bucket 0
    // (rows without unknowns) is kept.
    bool buckets = true;
    int row_words = 0;
    // Lines whose key changed since the state cache last read their hash (count
    // mode only). Flagged here, not in Picture, as probes change and revert
    // thousands of cells a node.
    bool track_hash = false;
    bool stamps = false;  // the solve() trail: its cell changes stamp their lines (probe memo)
    std::vector<std::uint8_t> row_hash_dirty, col_hash_dirty;
    std::vector<int> dirty_rows, dirty_cols;
    void mark_hash_dirty(int r, int c) {
        if (!row_hash_dirty[static_cast<std::size_t>(r)]) { row_hash_dirty[static_cast<std::size_t>(r)] = 1; dirty_rows.push_back(r); }
        if (!col_hash_dirty[static_cast<std::size_t>(c)]) { col_hash_dirty[static_cast<std::size_t>(c)] = 1; dirty_cols.push_back(c); }
    }

    void settle(int r, int c) {
        if (track_hash) mark_hash_dirty(r, c);
        const int old = row_unknown[r]--;
        std::uint64_t* b = row_bucket.data() + static_cast<std::size_t>(r >> 6);
        const std::uint64_t bit = 1ULL << (r & 63);
        if (!buckets) {
            if (old == 1) b[0] |= bit;
            --col_unknown[c];
            return;
        }
        b[static_cast<std::size_t>(old) * row_words] &= ~bit;
        b[static_cast<std::size_t>(old - 1) * row_words] |= bit;
        const int oc = col_unknown[c]--;
        --col_hist[oc];
        ++col_hist[oc - 1];
    }
    // No hash flag: a revert is always followed by the key restore, which
    // clears every flag or sets its own.
    void unsettle(int r, int c) {
        const int old = row_unknown[r]++;
        std::uint64_t* b = row_bucket.data() + static_cast<std::size_t>(r >> 6);
        const std::uint64_t bit = 1ULL << (r & 63);
        if (!buckets) {
            b[0] &= ~bit;
            ++col_unknown[c];
            return;
        }
        b[static_cast<std::size_t>(old) * row_words] &= ~bit;
        b[static_cast<std::size_t>(old + 1) * row_words] |= bit;
        const int oc = col_unknown[c]++;
        --col_hist[oc];
        ++col_hist[oc + 1];
    }
};

// Row and column, so that a revert needs no division.
inline int trail_pack(int row, int col) { return (row << 16) | col; }

// x << (n mod 64): the instruction masks its count itself, where the compiler
// leaves an `and` per cell.
inline std::uint64_t shl_mod64(std::uint64_t x, std::uint64_t n) {
    std::uint64_t r;
    asm("shlx %2, %1, %0" : "=r"(r) : "r"(x), "r"(n));
    return r;
}
inline int trail_row(int e) { return e >> 16; }
inline int trail_col(int e) { return e & 0xFFFF; }

// On huge pages where SlotBuf gives them: the state table is accessed at random.
template <class T>
class HugeArray {
public:
    HugeArray() = default;
    ~HugeArray() { release(); }
    HugeArray(const HugeArray&) = delete;
    HugeArray& operator=(const HugeArray&) = delete;
    void assign(std::size_t n, bool whole = false, std::size_t most = 0) {
        buf_.allocate(n * sizeof(T), whole, most * sizeof(T));
        data_ = reinterpret_cast<T*>(buf_.p);
        n_ = n;
    }
    // A table that grows so takes half the memory from the kernel: kernel
    // cycles -8 to -31% on five puzzles.
    bool extend(std::size_t n) {
        if (!buf_.extend(n * sizeof(T))) return false;
        n_ = n;
        return true;
    }
    void swap(HugeArray& o) noexcept { buf_.swap(o.buf_); std::swap(data_, o.data_); std::swap(n_, o.n_); }
    T& operator[](std::size_t i) { return data_[i]; }
    const T& operator[](std::size_t i) const { return data_[i]; }
    const T* begin() const { return data_; }
    const T* end() const { return data_ + n_; }
    std::size_t size() const { return n_; }

private:
    void release() { buf_.release(); data_ = nullptr; n_ = 0; }
    SlotBuf buf_;
    T* data_ = nullptr;
    std::size_t n_ = 0;
};

// to = from, a word at a time: a count just stored as two words and read back as
// one vector waits for the store queue.
inline void copy_words(u128& to, u128 from) {
    std::uint64_t lo = static_cast<std::uint64_t>(from), hi = static_cast<std::uint64_t>(from >> 64);
    asm("" : "+r"(lo), "+r"(hi));
    to = static_cast<u128>(hi) << 64 | lo;
}

// Region counts by state (see SolveState::state_cache), in a budget of
// NONOGRAM_STATE_CACHE_MB (default 512). Open addressing over 16-byte slots, four
// to a cache line: 88 bits of the key, the entry's work (log2 of the branch nodes
// its subtree cost) and the count. The key is a hash: at a full budget (2^25
// entries) the chance of a false hit is 2^-63 a lookup. An insert into full lines
// evicts the entry with the least work. Slots of 32 bytes with the whole key and
// count took 5 to 8% more cycles on four puzzles. Once the budget is full, an
// eviction takes kAge quarters of a doubling off the work of the entries in its
// windows, and a hit adds kHitWorth, so that the large entries of searches long
// over go too. Instructions at 4 and 16 MB: medium/38332 -40% and -41%, hard/3867
// -33% and -10%. Not shipped: a hit worth 1, 5, 6 or 15 doublings; ageing by one or
// four quarters (medium/38332 +7% and +10% at 4 MB); a filter of one bit per key in
// front of the table (61% of hard/3867's lookups miss, but the filter's word
// arrives with the windows: 3867 +2% to +3% cycles at every size, hard/30532
// -1.5%).
class StateTable {
public:
    struct Key { std::uint64_t a, b; };
    // key: the key's first word, 0 in an empty slot. rest, from the top: the
    // work byte, 24 bits of the second word, then the count, or with kFar set
    // the place in far_ that has it.
    struct Slot { std::uint64_t key, rest; };
    static constexpr int kWindow = 4;  // a cache line
    static constexpr std::uint64_t kWorkMask = 0xFFULL << 56, kKeyMask = 0xFFFFFFULL << 32, kFar = 1ULL << 31;
    static constexpr std::uint64_t kAge = 2, kHitWorth = 12;

    // For a table that other threads use too (see crew.hpp).
    struct Shared;
    void share(Shared& table);
    __attribute__((noinline)) const Slot* find_shared(Key k);
    __attribute__((noinline)) bool insert_shared(Key k, u128 count, std::uint64_t work_nodes);
    const Slot* find_any(Key k) { return shared_ != nullptr ? find_shared(k) : find(k); }
    bool insert_any(Key k, u128 count, std::uint64_t work_nodes) { return shared_ != nullptr ? insert_shared(k, count, work_nodes) : insert(k, count, work_nodes); }
    void look_again();  // once it has grown
    bool wants_growth = false;
    std::atomic<std::uint64_t>* on_growth = nullptr;  // set to zero when it does

    // Grows when three quarters full, up to the budget. Growing when half full,
    // medium/38332 took 6% more cycles.
    void init(std::size_t budget_bytes) {
        std::size_t want = std::max<std::size_t>(budget_bytes / sizeof(Slot), kMinSlots);
        max_slots_ = kMinSlots;
        while (max_slots_ * 2 <= want) max_slots_ *= 2;
        nslots_ = kMinSlots;
        slots_.assign(nslots_);
        base_ = &slots_[0];
        mask_ = nslots_ / kWindow - 1;
        count_ = 0;
    }
    std::size_t size() const { return count_; }
    std::size_t slots() const { return nslots_; }
    bool crowded() const { return crowded_; }

    static Key normalize(std::uint64_t a, std::uint64_t b) { return Key{a + (a == 0), b & ~kWorkMask}; }

    // A key's slots are the cache line its first word names, then the one that
    // word's upper half names. An entry takes the first free slot, and an
    // eviction happens only with both lines full, so a scan stops at the first
    // empty slot. In a full table a miss reads every slot: with two windows of
    // four lines each, insane/7785 took a quarter more cycles. Not shipped: the
    // second line in the first's 4 KB page, for one TLB miss instead of two:
    // over four sampling seeds extreme/30254 took 5% fewer nodes and 11% fewer
    // cycles, but extreme/2712 13% more nodes and 12% more cycles, and
    // hard/3867 at 4 MB, over ten, 30% more nodes.
    __attribute__((always_inline)) const Slot* find(Key k) const {
        for (const std::uint64_t h : {k.a, k.a >> 32}) {
            const Slot* const l = line(h);
#ifdef __AVX512F__
            const __m512i in = _mm512_load_si512(l);
            const __m512i want = _mm512_broadcast_i64x2(_mm_set_epi64x(static_cast<long long>(k.b), static_cast<long long>(k.a)));
            const __m512i part = _mm512_broadcast_i64x2(_mm_set_epi64x(static_cast<long long>(kKeyMask), -1));
            const unsigned same = _mm512_testn_epi64_mask(_mm512_xor_si512(in, want), part);
            const unsigned hit = same & (same >> 1) & 0x55;  // both words of a slot
            if (hit != 0) return l + (__builtin_ctz(hit) >> 1);
            if ((_mm512_testn_epi64_mask(in, in) & 0x55) != 0) return nullptr;
#else
            for (int p = 0; p < kWindow; ++p) {
                if (l[p].key == k.a && ((l[p].rest ^ k.b) & kKeyMask) == 0) return l + p;
                if (l[p].key == 0) return nullptr;
            }
#endif
        }
        return nullptr;
    }
    u128 count(const Slot* s) const {
        const std::uint64_t c = s->rest & (kFar - 1);
        return __builtin_expect((s->rest & kFar) != 0, 0) ? far_[c] : c;
    }
    static int work(const Slot* s) { return static_cast<int>(s->rest >> 56); }
    // Both lines, as the first is often full long before the table is: with the
    // first alone three puzzles take 3 to 5% more cycles. Not shipped: a mark
    // at the lines that a key has found full (level).
    void prefetch(Key k) const {
        __builtin_prefetch(line(k.a));
        __builtin_prefetch(line(k.a >> 32));
    }
    void used(const Slot* hit) {
        ++hits_;
        if (__builtin_expect(crowded_, 0)) const_cast<Slot*>(hit)->rest += std::min(kHitWorth, 255 - (hit->rest >> 56)) << 56;
    }

    // Returns true when an occupied slot was overwritten.
    bool insert(Key k, u128 count, std::uint64_t work_nodes) {
        ++inserts_;
        if ((count_ + 1) * 4 > nslots_ * 3 && nslots_ < max_slots_ && pays()) grow();
        std::uint64_t c = static_cast<std::uint64_t>(count);
        if (__builtin_expect(count >= kFar, 0)) {
            if (free_far_.empty()) {
                free_far_.push_back(far_.size());
                far_.push_back(0);
            }
            c = free_far_.back();
            free_far_.pop_back();
            far_[c] = count;
            c |= kFar;
        }
        return place(Slot{k.a, static_cast<std::uint64_t>(encode_work(work_nodes)) << 56 | (k.b & kKeyMask) | c});
    }
    // log2 of the node count with two fraction bits (byte = 4*lg + next two
    // mantissa bits), so decode_work is within 20%.
    static int encode_work(std::uint64_t n) {
        if (n < 4) return static_cast<int>(n);  // 0..3 exact: byte/4 == 0 plus the fraction
        const int lg = 63 - __builtin_clzll(n);
        const int frac = static_cast<int>((n >> (lg - 2)) & 3);
        return std::min(255, lg * 4 + frac);
    }
    static std::uint64_t decode_work(int byte) {
        const int lg = byte >> 2, frac = byte & 3;
        if (lg == 0) return static_cast<std::uint64_t>(frac);
        return (4ULL + static_cast<std::uint64_t>(frac)) << (lg - 2);
    }

private:
    static constexpr std::size_t kMinSlots = 4096;
    static constexpr std::size_t kCheapSlots = std::size_t{1} << 19;  // 8 MB
    static constexpr std::uint64_t kHitPays = 16;

    Slot* line(std::uint64_t h) { return &base_[(static_cast<std::size_t>(h) & mask_) * kWindow]; }
    const Slot* line(std::uint64_t h) const { return &base_[(static_cast<std::size_t>(h) & mask_) * kWindow]; }

    std::uint64_t far_place();

    // A full table grows past kCheapSlots only while enough of what it stores
    // is asked for again: medium/18297 hits 2% of its states, the others 10 to
    // 50%. A share of 1/8 or 1/32 changes nothing, and held at 1 to 4 MB
    // medium/18297 takes 1 to 2% fewer cycles, within the noise.
    bool pays() {
        held_ = nslots_ >= kCheapSlots && hits_ * kHitPays < inserts_;
        if (held_ && inserts_ > nslots_) hits_ = inserts_ = 0;
        return !held_;
    }

    // 4x from 128k slots (2 MB, one huge page), since every growth re-places
    // every entry. Not shipped: 2x from 8 MB on (hard/3867 and easy_large/7382
    // +5% cycles, two others level); growing in place, as an entry in its
    // second line must go back to its first (medium/38332 and hard/3867 +0.7
    // and +0.9% instructions, cycles level); an entry placed without a branch
    // on what is there (1 to 5% fewer mispredicted, cycles level).
    void grow() {
        HugeArray<Slot> old;
        old.swap(slots_);
        std::size_t factor = (nslots_ >= (std::size_t{1} << 17)) ? 4 : 2;
        while (factor > 2 && nslots_ * factor > max_slots_) factor /= 2;
        nslots_ *= factor;
        hits_ = inserts_ = 0;
        crowded_ = false;
        mask_ = nslots_ / kWindow - 1;
        slots_.assign(nslots_);
        base_ = &slots_[0];
        count_ = 0;
        for (const Slot& s : old) if (s.key != 0) place(s);
    }

    // Returns true when an occupied slot was overwritten.
    bool place(const Slot& entry) {
        Slot* const lines[2] = {line(entry.key), line(entry.key >> 32)};
        Slot* victim = nullptr;
        std::uint64_t victim_work = ~0ULL;
        for (Slot* const l : lines) {
            for (int p = 0; p < kWindow; ++p) {
                if (l[p].key == 0) {
                    l[p] = entry;
                    ++count_;
                    return false;
                }
                if (l[p].rest >> 56 < victim_work) { victim_work = l[p].rest >> 56; victim = &l[p]; }
            }
        }
        crowded_ = nslots_ == max_slots_ || held_;
        if (crowded_) {
            for (Slot* const l : lines)
                for (int p = 0; p < kWindow; ++p) l[p].rest -= std::min(kAge, l[p].rest >> 56) << 56;
        }
        if (__builtin_expect((victim->rest & kFar) != 0, 0)) free_far_.push_back(victim->rest & (kFar - 1));
        *victim = entry;
        return true;
    }

    HugeArray<Slot> slots_;
    Slot* base_ = nullptr;      // slots_, or those of shared_
    Shared* shared_ = nullptr;
    Slot found_{};              // what find_shared() found, its count in far_[0] if kFar
    std::uint64_t uncounted_ = 0;  // entries shared_ has not been told of
    std::vector<u128> far_;                // the counts of kFar and more
    std::vector<std::uint64_t> free_far_;  // the places in it not in use
    std::size_t nslots_ = 0, mask_ = 0, count_ = 0, max_slots_ = 0;
    std::uint64_t hits_ = 0, inserts_ = 0;  // of late
    bool held_ = false;     // full, and not worth growing
    bool crowded_ = false;  // has evicted at its full size, or held
};

// A line's 128-bit seed for the state cache. tag: its index and a row/column bit.
inline StateTable::Key line_seed(std::uint64_t tag) {
    namespace wy = ankerl::unordered_dense::detail::wyhash;
    return StateTable::Key{wy::mix(0x243F6A8885A308D3ULL ^ tag, 0xE7037ED1A0B428DBULL),
                           wy::mix(0x13198A2E03707344ULL ^ tag, 0x8EBC6AF09C88C6E3ULL)};
}

// Mirrors picture.py SolveState (without print_state).

class SweeperBase;

class Crew;
struct SolveState;
struct RegionPart;
bool goes_on(SolveState& st);

// A sweep takes the region's lines along its direction (0 and 1 from the first and the
// last row, 2 and 3 from the first and the last column), but before those the `across`
// first or last ones of the lines it crosses.
struct SweepWay { int dir = 0, across = 0; bool last = false; };
#ifdef NONOGRAM_STATS
// NONOGRAM_SWEEP_WAY=<dir>/<across>/<last> has every sweep go that way.
const std::optional<SweepWay> g_sweep_way = [] {
    SweepWay way;
    int last = 0;
    const char* const set = env_knob("SWEEP_WAY");
    if (set == nullptr || std::sscanf(set, "%d/%d/%d", &way.dir, &way.across, &last) != 3) return std::optional<SweepWay>();
    way.last = last != 0;
    return std::optional<SweepWay>(way);
}();
#else
constexpr std::optional<SweepWay> g_sweep_way;
#endif

struct SolveState {

    int probing_min_solutions;

    int solutions_found = 0;
    bool used_contradiction = false;
    bool used_backtrack = false;
    int branch_depth = 0;
    bool grown = false;  // the node about to be entered is the last one again, with more cells settled
    ProbeOrder probe_order;
    int settled_row = -1, settled_col = -1;  // the cell a branch or a probe settled last, -1 for none
    // The path from the root to the node being searched: '0' / '1' for the
    // first / second branch value, 'a' + i for the i-th region of a split. Two
    // runs of the same tree compare by it lexicographically, which the explored
    // fraction cannot do once both sit inside one big subtree. A preallocated
    // buffer, as a std::string push/pop per node was 3.5% of the branch node on
    // easy_medium/108.
    std::unique_ptr<char[]> path_buf;
    std::size_t path_len = 0;
    void path_push(char c) { path_buf[path_len++] = c; }
    void path_pop() { --path_len; }
    std::string path_string() const { return std::string(path_buf.get(), path_len); }
    // Count mode (see solve()): every solve_real / solve_backtrack call leaves
    // the number of solutions of its subtree in `result`.
    bool count_mode = false;
    u128 result = 0;
    std::vector<char> region_row;   // empty = whole grid
    std::vector<std::uint64_t> region_bits;  // the same rows as a bitset (trail.row_words words)
    std::uint64_t regions_split = 0, region_calls = 0;
    // The count of the current region by state, looked up at every count-mode
    // branch node, so that two branch orders which settle the same cells are
    // searched once. Against none: corpus branch nodes 5,121,344 -> 1,571,730,
    // probes -30%; time 7382 22.2 -> 16.3 s, 12130 6.8 -> 5.7 s, 4774 0.30 ->
    // 0.36 s. Of partially solved puzzles it explores up to 32x as much in 300
    // s, never less.
    StateTable state_cache;
    // Count mode on lines of at most kMaxFastCells cells, as wide as the key
    // builder's tables are.
    bool use_state_cache = false;
    // Per-line contributions to the state key (zero for a line without
    // unknowns) and their sum, brought up to date from the trail's dirty lists
    // at every branch node.
    std::vector<StateTable::Key> row_hash, col_hash;
    std::vector<StateTable::Key> row_seed, col_seed;  // line_seed per row / column
    StateTable::Key grid_key{0, 0};
    // The current region's part of grid_key, kept by the same per-line deltas:
    // summing it at every node was 2% of hard/3867's instructions.
    StateTable::Key region_key{0, 0};
    std::vector<char> region_col;   // the region's columns (with region_row)
    const RegionPart* part = nullptr;  // the region's cells when its lines have others too
    std::vector<RegionPart> parts;     // of a node about to branch that turned out to have some
    // Undo trail of the contributions: once a child's cells are reverted its
    // parent restores what the child's subtree replaced, so the sibling
    // recomputes only the lines it changes itself.
    struct KeyUndo { int line; StateTable::Key old; };  // line: row r, or H + c
    std::vector<KeyUndo> key_undo;
    std::uint64_t state_lookups = 0, state_hits = 0, state_evictions = 0;
    // Adaptive gate by node size (bucket = log2 of the unknown cells), as which
    // sizes pay differs by puzzle: 10810's 16-63-cell buckets took 2.2M lookups
    // for 363 hits, 3867's all pay up to 31 cells. A bucket whose kScWindow
    // lookups saved fewer than sc_yield branch nodes each is not used for
    // kScResample nodes, then sampled again.
    static constexpr int kScBuckets = 24;
    static constexpr std::uint32_t kScWindow = 16384;
    static constexpr std::uint32_t kScResample = 16 * kScWindow;
    std::uint32_t sc_lookups[kScBuckets] = {}, sc_skipped[kScBuckets] = {};
    std::uint64_t sc_saved[kScBuckets] = {};
    bool sc_off[kScBuckets] = {};
    double sc_yield = 0.1;
    // The direction of the sweep this node is in (0 rows from the top, 1 from
    // the bottom, 2 columns from the left, 3 from the right), -1 outside one.
    int sweep_dir = -1;
    SweepWay sweep_way;  // of a Sweeper's sweep
    SweepWay crossed_way;  // the last long winner that began across (across: 0 when none has), see kAcrossTrust
    double crossed_trust = 1;
    double crossed_lost = 0;  // the nodes of the looks for such a way that found none
    std::shared_ptr<SweeperBase> sweeper;  // made at the first sweep, on lines the state cache takes
    int sweep_pref = 0;             // the direction that won last
    std::atomic<std::uint64_t> race_limit{~0ULL};  // branch_nodes past which a sweep on trial gives up unless goes_on()
    Crew* crew = nullptr;            // with --threads
    int helper = 0;                  // which of its helpers this is the state of, 0 for none
    std::uint64_t last_node = ~0ULL;  // with a crew: race_limit but for its calls
    LineSweepMemo* line_memo = g_line_memo.data();
    bool race_abort = false;
    int long_pref = -1, long_wins = 0;  // the direction that won the last sweep past kSweepRace, and how many of those in a row
    double last_sweep = 0;           // branch nodes of the last region that one of the four directions finished, its race included
    bool on_trial = false;           // in the sweep of a region past kSweepBelow
    std::uint64_t tuned = 0;         // branch nodes that tuning the sweeps' order of lines took (see kTuneFrom)
    bool shapes_kept = false;        // whether the state table has a region's count by its shape (count_layers())
    std::uint64_t probe_work = 0;    // probes of the passes run
    std::uint64_t trial_spent = 0;   // branch nodes of the trials given up
    std::uint64_t trials = 0, trials_won = 0;
    std::uint64_t trial_nodes[2] = {};  // branch nodes of the trials that ended, by whether the region had a solution
    std::uint64_t children[2] = {};     // branch values searched, by whether they had a solution
    // Whether the search mostly proves that there is none (see dead_score()).
    bool proves_dead() const { return children[0] >= kDeadChildren && children[0] >= kDeadShare * children[1]; }
    std::uint64_t useful_work() const { return probe_work + branch_nodes - trial_spent; }
    bool skip_probing = false;
    // Dead-work watchdog for the latched (no-probing) mode. A low yield of
    // contradictions is the wrong signal for a puzzle whose tree is mostly dead
    // subtrees that line solving alone discovers late: medium/3929 latches,
    // then spends 89% of its 556k latched nodes in dead subtrees, where probing
    // throughout gives a 36k-node tree. So when a window of 4096 latched
    // subtrees is over 95% dead, probing is back on for good. At 50%/1024 or
    // 75%/1024 easy_small/4774 (195k solutions, 11% dead) un-latches and loses
    // 4x; at 90%/4096 it stays latched and 3929 still goes 1.63s -> 0.27s, but
    // hard/23210's best sweep, 91% dead in one window, is given up (+26%
    // instructions over 8 sampling seeds).
    std::uint64_t latched_dead = 0, latched_live = 0;
    bool probing_pinned = false;  // watchdog fired: never latch again

    void note_latched_subtree(bool dead) {
        if (dead) ++latched_dead; else ++latched_live;
        if (latched_dead + latched_live < g_dead_window) return;
        if (static_cast<double>(latched_dead) > g_dead_frac * static_cast<double>(latched_dead + latched_live)) {
            skip_probing = false;
            probing_pinned = true;
            probe_outcomes.clear();
            probe_outcome_sum = 0;
        }
        latched_dead = latched_live = 0;
    }
    bool keep_probing = false;  // anytime mode: never latch skip_probing
    double balance_k = 0.0;     // see solve(): K*min - max branch score when > 0
    std::deque<int> probe_outcomes;
    int probe_outcome_sum = 0;  // sum of probe_outcomes

    // NONOGRAM_MAX_NODES (benchmarks): abort after that many backtrack nodes, 0
    // = unlimited.
    std::uint64_t node_limit = 0;
    std::uint64_t nodes = 0;
    std::uint64_t branch_nodes = 0;  // every branch node; the state cache's work measure

    SolveState() {
        const char* env = env_knob("PROBING_MIN_SOLUTIONS");
        probing_min_solutions = 2;
        if (env != nullptr) {
            try {
                probing_min_solutions = std::stoi(env);
            } catch (...) {
                probing_min_solutions = 2;
            }
        }
        const char* nenv = env_knob("MAX_NODES");
        if (nenv != nullptr) {
            try {
                node_limit = std::stoull(nenv);
            } catch (...) {
                node_limit = 0;
            }
        }
    }

    void record_probe(bool found_contradiction) {
        if (g_debug_stats) { ++g_stat_probe_pairs; g_stat_probe_hits += found_contradiction; }
        if (keep_probing || skip_probing || probing_pinned || g_no_skip) return;
        // As in picture.py: not before multiple solutions are found.
        if (solutions_found < probing_min_solutions) return;
        probe_outcomes.push_back(found_contradiction ? 1 : 0);
        probe_outcome_sum += found_contradiction ? 1 : 0;
        if (probe_outcomes.size() > g_probe_window) {
            probe_outcome_sum -= probe_outcomes.front();
            probe_outcomes.pop_front();
        }
        if (probe_outcomes.size() == g_probe_window) {
            double yield_rate = static_cast<double>(probe_outcome_sum) / static_cast<double>(g_probe_window);
            if (yield_rate < g_probe_thresh && !keep_probing) {
                skip_probing = true;
            }
        }
    }

    std::function<void()> begin_search;  // sets up what a search needs beyond propagation, once

    void solution_found() { solutions_found += 1; }
    void mark_contradiction() { used_contradiction = true; }
    void mark_backtrack() { used_backtrack = true; }
};


using OnSolution = std::function<bool(const Picture&)>;

bool solve_real(const std::vector<const LineSpec*>& mapped_rows,
                const std::vector<const LineSpec*>& mapped_cols,
                Picture& pic,
                SolveState& state,
                const OnSolution& on_solution,
                Trail& trail);

bool solve_backtrack(const std::vector<const LineSpec*>& mapped_rows,
                     const std::vector<const LineSpec*>& mapped_cols,
                     Picture& pic,
                     SolveState& state,
                     const OnSolution& on_solution,
                     Trail& trail);


// 16 bytes so it comes back in two registers. n8 >= 0: `ded` points at n8 bytes of
// pos | val << 7. n8 == kLegacy: `ded` is a const std::vector<int>* of packed
// (pos,val) ints, null when empty.
struct BatchResult {
    static constexpr int kLegacy = -1;
    const void* ded;
    int n8;
    bool success;
};

// Rows are contiguous in pic.pixels; a column is gathered into a thread_local
// buffer.
inline const std::int8_t* line_cells(int index, bool is_col, const Picture& pic, std::size_t& n) {
    const int W = pic.width();
    const std::int8_t* px = pic.pixels.data();
    if (is_col) {
        static thread_local std::vector<std::int8_t> col_buf;
        const int H = pic.height();
        col_buf.resize(static_cast<std::size_t>(H));
        // A local, as the compiler reloads the thread_local's data() on every
        // iteration.
        std::int8_t* cb = col_buf.data();
        const std::int8_t* src = px + index;
        for (int r = 0; r < H; ++r) {
            cb[r] = src[static_cast<std::size_t>(r) * W];
        }
        n = static_cast<std::size_t>(H);
        return cb;
    }
    n = static_cast<std::size_t>(W);
    return px + static_cast<std::size_t>(index) * W;
}

// The state cache's hash of one line is of its residual constraint, not its
// content: which fillings of its unknown cells the clue admits. That language is
// fixed by the clue DFA's state after the known prefix, the cells from the first to
// the last unknown and the states that accept the known suffix, and language_hash()
// keeps nothing else of them. Keyed on the two state sets and the digits between
// them instead, hard/30532 takes 89.5 million branch nodes against 53,601. This
// finds the states after the known cells [0, fu) and before the known cells [lu,
// n). Cell i is cells[i * stride]. Pinned inline: out of line, which the compiler
// picks after unrelated edits, easy_medium/12130 takes 1.6% more instructions.
template <int NW>
__attribute__((always_inline))
inline void residual_sweeps(const LineAutomaton& spec, const std::int8_t* cells, std::size_t stride, std::size_t n,
                            std::size_t fu, std::size_t lu,
                            std::uint64_t* fwd, std::uint64_t* bwd) {
    // Branch-free on the cell values by the spec's tables:
    //   forward:  next = (cur & stay[v]) | ((cur << 1) & step[v])
    //   backward: prev = (cur & stay[v]) | ((cur & step[v]) >> 1)
    // A clue that fits a line of kMaxFastCells has at most that many states
    // plus two, so three words are the widest here.
    static_assert(NW <= static_cast<int>(LineAutomaton::kTableWords), "the spec's tables cover the fast widths");
    const auto& stay = spec.stay;
    const auto& step = spec.step;
    if (NW == 1) {
        // Two cells a step by LineAutomaton::pair, the odd cell alone: every
        // cell swept is known, so a pair's index is two bits.
        const std::uint64_t* p0 = spec.pair[0];
        const std::uint64_t* p1 = spec.pair[1];
        const std::uint64_t* p2 = spec.pair[2];
        std::uint64_t c = 1;
        std::size_t i = 0;
        for (; i + 2 <= fu; i += 2) {
            const unsigned ix = 2u * static_cast<unsigned>(cells[i * stride]) + static_cast<unsigned>(cells[(i + 1) * stride]);
            c = (c & p0[ix]) | ((c << 1) & p1[ix]) | ((c << 2) & p2[ix]);
        }
        if (i < fu) {
            const int v = cells[i * stride];
            c = (c & stay[v][0]) | ((c << 1) & step[v][0]);
        }
        fwd[0] = c;
        std::uint64_t b = 1ULL << (spec.len_states - 1);
        if (spec.len_states >= 2) b |= 1ULL << (spec.len_states - 2);
        std::size_t j = n;
        for (; j >= lu + 2; j -= 2) {
            const unsigned ix = 2u * static_cast<unsigned>(cells[(j - 2) * stride]) + static_cast<unsigned>(cells[(j - 1) * stride]);
            b = (b & p0[ix]) | ((b & p1[ix]) >> 1) | ((b & p2[ix]) >> 2);
        }
        if (j > lu) {
            const int v = cells[(j - 1) * stride];
            b = (b & stay[v][0]) | ((b & step[v][0]) >> 1);
        }
        bwd[0] = b;
        return;
    }
    for (int w = 0; w < NW; ++w) fwd[w] = 0;
    fwd[0] = 1;
    for (std::size_t i = 0; i < fu; ++i) {
        const int v = cells[i * stride];
        std::uint64_t carry = 0;
        for (int w = 0; w < NW; ++w) {
            const std::uint64_t cur = fwd[w];
            const std::uint64_t sh = (cur << 1) | carry;
            carry = cur >> 63;
            fwd[w] = (cur & stay[v][w]) | (sh & step[v][w]);
        }
    }
    for (int w = 0; w < NW; ++w) bwd[w] = 0;
    bwd[(spec.len_states - 1) / 64] |= 1ULL << ((spec.len_states - 1) % 64);
    if (spec.len_states >= 2) bwd[(spec.len_states - 2) / 64] |= 1ULL << ((spec.len_states - 2) % 64);
    for (std::size_t i = n; i > lu; ) {
        const int v = cells[--i * stride];
        std::uint64_t carry = 0;
        for (int w = NW - 1; w >= 0; --w) {
            const std::uint64_t cur = bwd[w];
            const std::uint64_t masked = cur & step[v][w];
            const std::uint64_t sh = (masked >> 1) | carry;
            carry = masked << 63;
            bwd[w] = (cur & stay[v][w]) | sh;
        }
    }
}

// The hash of the language a line's unknown cells still admit: the fillings of the
// unknowns in [fu, lu] that take the clue DFA from the state fwd into bwd. It is
// the hash of the minimal layered automaton of that language: from lu back to fu
// each live state (reachable from fwd, able to reach bwd) gets the hash of its two
// successors, a known cell passes its successor's hash on, and a state's index
// never enters. So contents that leave the unknowns the same choices hash the same.
// BlockSpec::language() does the same by clue block.
template <int NW>
__attribute__((always_inline))
inline __m128i language_hash(const LineAutomaton& spec, const std::int8_t* cells, std::size_t stride,
                             std::size_t fu, std::size_t lu, const std::uint64_t* fwd, const std::uint64_t* bwd) {
    const __m128i kAccept = _mm_set_epi64x(0x243F6A8885A308D3LL, 0x13198A2E03707344LL);
    const __m128i kDead = _mm_set_epi64x(static_cast<long long>(0xA4093822299F31D0ULL), 0x082EFA98EC4E6C89LL);
    const __m128i kRound = _mm_set_epi64x(0x452821E638D01377LL, static_cast<long long>(0xBE5466CF34E90C6CULL));
    std::uint64_t f[kMaxFastCells + 1][NW];  // f[i - fu]: states reachable before cell i
    for (int w = 0; w < NW; ++w) f[0][w] = fwd[w];
    for (std::size_t i = fu; i <= lu; ++i) {
        const int v = cells[i * stride];
        std::uint64_t carry = 0;
        for (int w = 0; w < NW; ++w) {
            const std::uint64_t cur = f[i - fu][w];
            f[i - fu + 1][w] = (cur & spec.stay[v][w]) | (((cur << 1) | carry) & spec.step[v][w]);
            carry = cur >> 63;
        }
    }
    __m128i h[64 * NW + 1];  // by state, for the layer being left
    std::uint64_t b[NW];
    for (int w = 0; w < NW; ++w) {
        b[w] = bwd[w];
        for (std::uint64_t m = f[lu - fu + 1][w] & b[w]; m != 0; m &= m - 1) h[64 * w + __builtin_ctzll(m)] = kAccept;
    }
    for (std::size_t i = lu + 1; i-- > fu; ) {
        const int v = cells[i * stride];
        std::uint64_t prev[NW], carry = 0;
        for (int w = NW - 1; w >= 0; --w) {
            const std::uint64_t masked = b[w] & spec.step[v][w];
            prev[w] = (b[w] & spec.stay[v][w]) | (masked >> 1) | carry;
            carry = masked << 63;
        }
        for (int w = 0; w < NW; ++w) {
            // Ascending: a state's successors are itself and the next one, so
            // the layer is rewritten in place.
            const std::uint64_t em = spec.stay[EMPTY][w];
            std::uint64_t m = f[i - fu][w] & prev[w];
            if (v == EMPTY) m &= ~em;  // an empty state stays where it is
            for (; m != 0; m &= m - 1) {
                const int bit = __builtin_ctzll(m), s = 64 * w + bit;
                if (v != UNKNOWN) { h[s] = h[s + 1]; continue; }
                const bool next_live = (bit < 63 ? b[w] >> (bit + 1) : (w + 1 < NW ? b[w + 1] : 0)) & 1;
                const bool next_full = (bit < 63 ? spec.step[FULL][w] >> (bit + 1) : (w + 1 < NW ? spec.step[FULL][w + 1] : 0)) & 1;
                __m128i he = kDead, hf = kDead;
                if (next_live) (next_full ? hf : he) = h[s + 1];
                if (((em & b[w]) >> bit) & 1) he = h[s];
                h[s] = _mm_aesenc_si128(_mm_aesenc_si128(he, hf), kRound);
            }
        }
        for (int w = 0; w < NW; ++w) b[w] = prev[w];
    }
    for (int w = 0; w < NW; ++w) if (fwd[w]) return h[64 * w + __builtin_ctzll(fwd[w])];
    return kDead;
}

// A line's cells as sets, from its key.
template <int W>
struct LineCells { Cells<W> unknown, full; };
template <int W, int KW>
inline LineCells<W> line_cells(const std::uint64_t* words) {
    LineCells<W> c;
    for (int w = 0; w < std::min(KW, 2 * W); ++w) {
        c.unknown.w[w / 2] |= _pext_u64(words[w], kUnknownBits) << (32 * (w & 1));
        c.full.w[w / 2] |= _pext_u64(words[w], ~kUnknownBits) << (32 * (w & 1));
    }
    return c;
}
inline __m128i cells_hash(std::uint64_t lo, std::uint64_t hi) {
    const __m128i sd = _mm_set_epi64x(0x3F84D5B5B5470917LL, static_cast<long long>(0x9216D5D98979FB1BULL));
    const __m128i x = _mm_xor_si128(_mm_set_epi64x(static_cast<long long>(hi), static_cast<long long>(lo)), sd);
    return _mm_aesenc_si128(_mm_aesenc_si128(_mm_aesenc_si128(_mm_aesenc_si128(x, sd), sd), sd), sd);
}
// A language hash with the unknown cells it speaks of. Their cells_hash() can be
// taken off again, which leaves what the line's choices are wherever it lies.
template <int KW>
inline __m128i with_unknowns(__m128i x, const Cells<(KW + 1) / 2>& open) {
    const __m128i sd = _mm_set_epi64x(static_cast<long long>(0xD1310BA698DFB5ACULL), 0x2FFD72DBD01ADFB7LL);
    x = _mm_aesenc_si128(_mm_aesenc_si128(_mm_aesenc_si128(_mm_xor_si128(x, sd), sd), sd), sd);
    return _mm_xor_si128(x, cells_hash(open.w[0], KW > 2 ? open.w[(KW - 1) / 2] : 0));
}
template <int KW>
inline __m128i with_unknowns(__m128i x, const std::uint64_t* words) { return with_unknowns<KW>(x, line_cells<(KW + 1) / 2, KW>(words).unknown); }

// For a line that BlockSpec takes.
template <int W, int KW>
inline __m128i block_key(const BlockSpec& spec, int n, const std::uint64_t* words) {
    const LineCells<W> c = line_cells<W, KW>(words);
    BlockSpec::Left<W> left;
    BlockSpec::Later later;
    spec.solve<true>(n, c.unknown, c.full, left, &later);
    return with_unknowns<KW>(later.language(), words);
}

// Out of line: inlined into residual_key the instantiations cost easy_medium/12130
// 0.9% more instructions.
template <int KW>
__attribute__((noinline))
__m128i residual_key_miss(const LineSpec& spec, const std::int8_t* cells, std::size_t stride,
                                      std::size_t n, const std::uint64_t* words) {
    constexpr int kw = KW;
    if (const int len = static_cast<int>(n); spec.blocks.takes(len))
        return BlockSpec::words(len) == 1 ? block_key<1, KW>(spec.blocks, len, words) : block_key<2, KW>(spec.blocks, len, words);
    std::size_t fu = 0, lu = 0;
    for (int w = 0; w < kw; ++w) {
        const std::uint64_t m = words[w] & kUnknownBits;
        if (m) { fu = 32 * static_cast<std::size_t>(w) + (static_cast<std::size_t>(__builtin_ctzll(m)) >> 1); break; }
    }
    for (int w = kw - 1; w >= 0; --w) {
        const std::uint64_t m = words[w] & kUnknownBits;
        if (m) { lu = 32 * static_cast<std::size_t>(w) + (63 - static_cast<std::size_t>(__builtin_clzll(m))) / 2; break; }
    }
    const std::size_t lu1 = lu + 1;
    std::uint64_t fwd[4], bwd[4];
    const LineAutomaton& dfa = *spec.automaton;
    const int nw = static_cast<int>(dfa.n_words);
    if (nw == 1) residual_sweeps<1>(dfa, cells, stride, n, fu, lu1, fwd, bwd);
    else if (nw == 2) residual_sweeps<2>(dfa, cells, stride, n, fu, lu1, fwd, bwd);
    else residual_sweeps<3>(dfa, cells, stride, n, fu, lu1, fwd, bwd);
    if (nw == 1) return with_unknowns<KW>(language_hash<1>(dfa, cells, stride, fu, lu, fwd, bwd), words);
    if (nw == 2) return with_unknowns<KW>(language_hash<2>(dfa, cells, stride, fu, lu, fwd, bwd), words);
    return with_unknowns<KW>(language_hash<3>(dfa, cells, stride, fu, lu, fwd, bwd), words);
}

inline __m128i load128(const void* p) { return _mm_loadu_si128(static_cast<const __m128i*>(p)); }

inline __m128i line_share(__m128i seed, __m128i residual) {
    return _mm_aesenc_si128(_mm_aesenc_si128(_mm_xor_si128(residual, seed), seed), seed);
}

inline __m128i unshared(__m128i seed, __m128i share) {
    for (int round = 0; round < 2; ++round)
        share = _mm_aesdeclast_si128(_mm_aesimc_si128(_mm_xor_si128(share, seed)), _mm_setzero_si128());
    return _mm_xor_si128(share, seed);
}

// Memo of residual_key_miss by line and content, direct-mapped: building a key
// takes some 300 instructions (57% of medium/38332's without it). A slot is the
// line's KW key words, its seed's first word (0: empty) and the key.
constexpr int kKeyMemoBits = 10;
struct FreeDeleter { void operator()(std::uint64_t* p) const { std::free(p); } };
HugeArray<std::uint64_t> g_key_memo;
bool g_key_memo_ready = false;  // since the search began
std::uint64_t g_stat_key_memo_misses = 0;
inline void reset_key_memo(int kw) {
    g_key_memo.assign(static_cast<std::size_t>(kw + 3) << kKeyMemoBits, true);
    g_key_memo_ready = true;
}

template <int KW>
inline StateTable::Key residual_key_t(StateTable::Key seed, const LineSpec& spec, const std::int8_t* cells, std::size_t stride,
                                      std::size_t n, const std::uint64_t* words) {
    std::uint64_t h = seed.a;
    for (int w = 0; w < KW; ++w) h = _mm_crc32_u64(h, words[w]) ^ (h << 32);
    std::uint64_t* const slot = &g_key_memo[0] + ((h * 0x9E3779B97F4A7C15ULL) >> (64 - kKeyMemoBits)) * (KW + 3);
    std::uint64_t diff = slot[KW] ^ seed.a;
    for (int w = 0; w < KW; ++w) diff |= slot[w] ^ words[w];
    if (diff == 0) return StateTable::Key{slot[KW + 1], slot[KW + 2]};
    if (g_debug_stats) ++g_stat_key_memo_misses;
    StateTable::Key k;
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&k), line_share(load128(&seed), residual_key_miss<KW>(spec, cells, stride, n, words)));
    for (int w = 0; w < KW; ++w) slot[w] = words[w];
    slot[KW] = seed.a;
    slot[KW + 1] = k.a;
    slot[KW + 2] = k.b;
    return k;
}

inline StateTable::Key residual_key(StateTable::Key seed, const LineSpec& spec, const std::int8_t* cells, std::size_t stride,
                                    std::size_t n, const std::uint64_t* words, int kw) {
    switch (kw) {
        case 1: return residual_key_t<1>(seed, spec, cells, stride, n, words);
        case 2: return residual_key_t<2>(seed, spec, cells, stride, n, words);
        case 3: return residual_key_t<3>(seed, spec, cells, stride, n, words);
        default: return residual_key_t<4>(seed, spec, cells, stride, n, words);
    }
}

BatchResult solve_one_batch_legacy(const LineSpec& spec,
                                   int index,
                                   bool is_col,
                                   Picture& pic) {
    std::size_t line_n;
    const std::int8_t* line = line_cells(index, is_col, pic, line_n);

    std::string_view view_bytes(reinterpret_cast<const char*>(line), line_n);
    LineKeyView vkey{view_bytes, &spec};
    auto& cache = g_legacy_cache;
    const LineSolveResult* result_ptr = cache.find_and_promote(vkey);
    if (result_ptr == nullptr) {
        LineSolveResult res;
        solve_line_batch(line, line_n, *spec.automaton, res, true);
        LineKey okey{std::string(view_bytes), &spec};
        result_ptr = cache.insert(std::move(okey), std::move(res));
    }

    if (result_ptr->total == 0) {
        return BatchResult{nullptr, BatchResult::kLegacy, false};
    }

    if (result_ptr->deductions.empty()) {
        return BatchResult{nullptr, BatchResult::kLegacy, true};
    }

    return BatchResult{&result_ptr->deductions, BatchResult::kLegacy, true};
}

// Solves a line that BlockSpec takes into its slot. KEY: the words of a key of the
// puzzle, of which this line's cells take KW, or 0 to ask the table: a short line
// of a large board has more words than cells for them.
template <int W, int KW, int KEY = KW>
unsigned char* solve_blocks(const BlockSpec& spec, int n, const std::uint64_t* key, std::uint16_t tag) {
    const LineCells<W> c = line_cells<W, KW>(key);
    BlockSpec::Left<W> left;
    std::uint8_t* out;
    if (!spec.solve<false>(n, c.unknown, c.full, left)) return g_fast_cache.insert<KEY>(key, tag, false, 0, out);
    const Cells<W> settled = c.unknown ^ left.open;
    unsigned char* const s = g_fast_cache.insert<KEY>(key, tag, true, static_cast<std::size_t>(settled.count()), out);
    for (int w = 0; w < W; ++w)
        for (std::uint64_t m = settled.w[w]; m != 0; m &= m - 1) {
            const int p = __builtin_ctzll(m);
            *out++ = static_cast<std::uint8_t>((64 * w + p) | ((left.full.w[w] >> p) & 1) << 7);
        }
    return s;
}

// Out of line, so that the hit path stays small enough to inline into solve_lines'
// drain loop.
[[gnu::noinline]] unsigned char* solve_one_batch_miss(const LineSpec& spec,
                                                      int index,
                                                      bool is_col,
                                                      Picture& pic,
                                                      const std::uint64_t* key,
                                                      std::uint16_t tag) {
    if (g_debug_stats) ++g_stat_misses;
    const int len = is_col ? pic.height() : pic.width();
    if (spec.blocks.takes(len)) {
        const int kw = pic.key_words;
        if (BlockSpec::words(len) == 1) return kw == 1 ? solve_blocks<1, 1>(spec.blocks, len, key, tag) : kw == 2 ? solve_blocks<1, 2>(spec.blocks, len, key, tag) : solve_blocks<1, 2, 0>(spec.blocks, len, key, tag);
        return kw == 2 ? solve_blocks<2, 2>(spec.blocks, len, key, tag) : kw == 3 ? solve_blocks<2, 3>(spec.blocks, len, key, tag) : solve_blocks<2, 4>(spec.blocks, len, key, tag);
    }
    static thread_local LineSolveResult res;  // capacity reused across misses
    const std::size_t W = static_cast<std::size_t>(pic.width());
    const std::int8_t* px = pic.pixels.data();
    const std::int8_t* line = is_col ? px + static_cast<std::size_t>(index) : px + static_cast<std::size_t>(index) * W;
    const std::size_t stride = is_col ? W : 1;
    const std::size_t line_n = is_col ? static_cast<std::size_t>(pic.height()) : W;
    // A fully known line needs only the forward validity check.
    std::uint64_t any = 0;
    for (int w = 0; w < pic.key_words; ++w) any |= key[w];
    const bool has_unknown = (any & kUnknownBits) != 0;
    LineSweepMemo* const memo = &g_line_memo[is_col ? static_cast<std::size_t>(pic.height()) + static_cast<std::size_t>(index)
                                                    : static_cast<std::size_t>(index)];
    solve_line_batch(line, stride, line_n, key, *spec.automaton, res, has_unknown, memo);
    return g_fast_cache.insert(key, tag, res);
}

// KW: the puzzle's key word count when known at compile time (1..4), else 0. h: the
// hash of the line's key and tag.
template <bool FAST, int KW>
inline BatchResult solve_one_batch(const std::vector<const LineSpec*>& mapped,
                                   int index,
                                   bool is_col,
                                   Picture& pic,
                                   std::uint64_t h,
                                   FastLineCache::View& v,
                                   const std::uint64_t* keys,
                                   const std::uint64_t* tagrec) {
    if (!FAST) {
        return solve_one_batch_legacy(*mapped[index], index, is_col, pic);
    }

    const int kw = KW > 0 ? KW : pic.key_words;
    const std::uint64_t* key = keys + static_cast<std::size_t>(index) * kw;
    const std::uint16_t ntag = static_cast<std::uint16_t>(tagrec[static_cast<std::size_t>(index)]);

    if (g_debug_stats) ++g_stat_lookups;
    unsigned char* s = g_fast_cache.find<KW>(v, key, ntag, h);
    if (s == nullptr) {
        s = solve_one_batch_miss(*mapped[index], index, is_col, pic, key, static_cast<std::uint16_t>(~ntag & 0x3FF));
        v = g_fast_cache.view();  // the insert may have grown the table
    }

    const std::size_t hdr = KW > 0 ? 8 * static_cast<std::size_t>(KW) : v.hdr;
    const std::uint8_t flags = s[hdr + 3];
    if (g_debug_stats) ++g_stat_probe_cur;
    if (!(flags & kFlagSat)) {
        if (g_debug_stats) ++g_stat_unsat;
        return BatchResult{nullptr, 0, false};
    }
    const int n = s[hdr + 2];
    if (g_debug_stats) { if (n == 0) ++g_stat_noded; else ++g_stat_ded; }
    // Spilled deductions are rare: a branch, not a select that loads the
    // arena's base on every hit.
    const std::uint8_t* ded = s + hdr + 4;
    if (__builtin_expect(flags & kFlagSpilled, 0)) ded = g_fast_cache.arena() + load_u32(s + hdr + 4);
    return BatchResult{ded, n, true};
}


// Applies a line's deductions to pic and the trail and marks the crossing lines
// dirty. The pixel and dirty-flag byte stores alias every object, so all that the
// per-cell loop reads lives in locals. KW and IS_ROW are compile-time, as with a
// runtime key word count the compiler versions the loop and spills.
template <int KW, bool IS_ROW, typename Iter, typename Pos, typename Val>
__attribute__((noinline))
void write_intersection_many(Iter first, Iter last, Pos pos_of, Val val_of,
                             int line_index, Picture& pic, Trail& trail);

// No UNKNOWN re-check: the cache entry is for exactly the line's current content,
// and a deduction is for an UNKNOWN cell of it.
template <int KW, bool IS_ROW, typename Iter, typename Pos, typename Val>
inline void write_intersection_impl(Iter first, Iter last, Pos pos_of, Val val_of,
                                    int line_index, Picture& pic, Trail& trail) {
    if (last - first != 1) {
        write_intersection_many<KW, IS_ROW>(first, last, pos_of, val_of, line_index, pic, trail);
        return;
    }
    // One cell, the most common case, without the loop's frame and setup. Not
    // shipped: inlining it into the drain, which then spills (+0.6%
    // instructions on easy_medium/12130, +1.5% on hard/3867); two cells
    // likewise, 13 to 18% of the calls (written here +0.4% on 3867 and +2.1% on
    // 12130, as its own function -0.06% and +0.25%).
    const std::size_t kw = KW > 0 ? static_cast<std::size_t>(KW) : static_cast<std::size_t>(pic.key_words);
    const std::size_t li = static_cast<std::size_t>(line_index);
    const std::size_t W = static_cast<std::size_t>(pic.width());
    const int pos = pos_of(*first);
    const std::int8_t v = val_of(*first);
    const std::uint64_t x = static_cast<std::uint64_t>(static_cast<int>(UNKNOWN) ^ static_cast<int>(v));
    const std::size_t p = static_cast<std::size_t>(pos);
    pic.pixels.data()[IS_ROW ? li * W + p : p * W + li] = v;
    (IS_ROW ? pic.row_keys : pic.col_keys).data()[li * kw + (KW == 1 ? 0 : p >> 5)] ^= shl_mod64(x, 2 * p);
    (IS_ROW ? pic.col_keys : pic.row_keys).data()[p * kw + (KW == 1 ? 0 : li >> 5)] ^= shl_mod64(x, 2 * li);
    std::uint8_t* const dirty = (IS_ROW ? pic.col_dirty : pic.row_dirty).data();
    (IS_ROW ? pic.col_queue : pic.row_queue).push_back_if(pos, !dirty[pos]);
    dirty[pos] = 1;
    const int row = IS_ROW ? line_index : pos;
    const int col = IS_ROW ? pos : line_index;
    *trail.changed_cell_indices.append(1) = trail_pack(row, col);
    if (g_memo_enabled && trail.stamps) stamp_cell(row, col);
    --pic.unknown_count;
}

template <int KW, bool IS_ROW, typename Iter, typename Pos, typename Val>
void write_intersection_many(Iter first, Iter last, Pos pos_of, Val val_of,
                             int line_index, Picture& pic, Trail& trail) {
    const std::size_t n = static_cast<std::size_t>(last - first);
    const std::size_t kw = KW > 0 ? static_cast<std::size_t>(KW) : static_cast<std::size_t>(pic.key_words);
    int* tp = trail.changed_cell_indices.append(n);
    const bool stamp = g_memo_enabled && trail.stamps;
    const std::size_t li = static_cast<std::size_t>(line_index);
    const std::size_t lw = KW == 1 ? 0 : li >> 5;
    const std::size_t W = static_cast<std::size_t>(pic.width());
    std::int8_t* const px = pic.pixels.data() + (IS_ROW ? li * W : li);
    std::uint64_t* own = (IS_ROW ? pic.row_keys : pic.col_keys).data() + li * kw;
    std::uint64_t* cross = (IS_ROW ? pic.col_keys : pic.row_keys).data() + lw;
    // One register each: the compiler otherwise adds base and word offset per
    // cell.
    asm("" : "+r"(own), "+r"(cross));
    std::uint8_t* const dirty = (IS_ROW ? pic.col_dirty : pic.row_dirty).data();
    FifoQueue& queue = IS_ROW ? pic.col_queue : pic.row_queue;
    int* const qbuf = queue.data();
    int* qp = qbuf + queue.tail();  // one cursor, not a buffer and a tail
    const unsigned lpack = IS_ROW ? static_cast<unsigned>(line_index) << 16 : static_cast<unsigned>(line_index);
    // Copied to the stack, whose base is free to address: a pointer into the
    // global table costs a register and spills two values per cell.
    std::uint64_t xcross[2];
    std::memcpy(xcross, g_cross_xor.data() + 2 * li, sizeof xcross);
    // Not unrolled: most lines settle one or two cells, and the loop is
    // register-tight. All is unsigned so that no sign extension is emitted.
#pragma GCC unroll 1
    for (; first != last; ++first, ++tp) {
        const unsigned pos = static_cast<unsigned>(pos_of(*first));  // the cell's index along this line
        // A word, as the compiler computes a byte in 8 bits and widens it
        // before the shift.
        const unsigned v = static_cast<unsigned>(val_of(*first));
        const std::size_t p = pos;
        // UNKNOWN ^ v with v in {EMPTY, FULL} = {0, 1}: 2 | v.
        const std::uint64_t x = v | 2u;
        px[IS_ROW ? p : p * W] = static_cast<std::int8_t>(v);
        // 2 * (pos & 31) is 2 * pos mod 64, and 2 * pos is also the cross key's
        // word offset when KW == 2.
        std::size_t pos2 = 2 * p;
        // Opaque, so that the cross index below reuses the register.
        if (KW == 2) asm("" : "+r"(pos2));
        own[KW == 1 ? 0 : p >> 5] ^= shl_mod64(x, pos2);
        cross[KW == 2 ? pos2 : p * kw] ^= xcross[v];
        *qp = static_cast<int>(pos);
        // The flags are only ever 0 or 1, so 1 - dirty is d ^ 1.
        std::size_t d = dirty[p];
        asm("" : "+r"(d));  // as for v: the xor stays a word operation
        dirty[p] = 1;
        qp += d ^ 1;
        // A row entry is an add (one lea), a column entry a shift and an or.
        *tp = static_cast<int>(IS_ROW ? lpack + pos : (pos << 16) | lpack);
        if (stamp) stamp_cell(IS_ROW ? line_index : static_cast<int>(pos),
                              IS_ROW ? static_cast<int>(pos) : line_index);
    }
    queue.set_tail(static_cast<std::size_t>(qp - qbuf));
    pic.unknown_count -= static_cast<int>(n);
}

// FAST: the deductions are the fast cache's packed bytes, else the legacy cache's
// ints. Out of line, as the drain loop's locals otherwise spill around the write.
template <bool FAST, int KW, bool IS_ROW>
__attribute__((noinline))
void write_intersection(const BatchResult& r, int line_index, Picture& pic, Trail& trail) {
    if (FAST) {
        const std::uint8_t* d = static_cast<const std::uint8_t*>(r.ded);
        write_intersection_impl<KW, IS_ROW>(d, d + r.n8,
                                            [](std::uint8_t b) { return static_cast<int>(b & 0x7F); },
                                            [](std::uint8_t b) {
                                                // Opaque, as the compiler
                                                // otherwise shifts the byte in
                                                // 8 bits and widens the result
                                                // again.
                                                unsigned w = b;
                                                asm("" : "+r"(w));
                                                return w >> 7;
                                            },
                                            line_index, pic, trail);
    } else {
        const auto* v = static_cast<const std::vector<int>*>(r.ded);
        write_intersection_impl<KW, IS_ROW>(v->data(), v->data() + v->size(),
                                            [](int enc) { return deduce_pos(enc); },
                                            [](int enc) { return deduce_val(enc); },
                                            line_index, pic, trail);
    }
}


// Drains one direction's dirty queue; false on a contradiction. KW: the key word
// count when it is one of the fast cache's 1..4, else 0 (runtime).
template <bool FAST, int KW>
inline bool solve_lines(const std::vector<const LineSpec*>& mapped,
                        Picture& pic,
                        bool is_row,
                        Trail& trail) {
    auto& queue = is_row ? pic.row_queue : pic.col_queue;
    std::uint8_t* const dirty = (is_row ? pic.row_dirty : pic.col_dirty).data();
    // Draining rows changes only the current row's key and column keys (and
    // vice versa), so the next queued line's key is already final: it is hashed
    // one line ahead and its slot prefetched. Without that the slot load is the
    // drain's top stall.
    const int kw = KW > 0 ? KW : pic.key_words;
    const std::uint64_t* keys = is_row ? pic.row_keys.data() : pic.col_keys.data();
    const std::uint64_t* tagrec = (is_row ? g_row_tag : g_col_tag).data();
    // In locals, as the byte stores below alias every object in memory. The
    // queue never grows during its own drain. Not shipped: hashing and
    // prefetching two lines ahead (+0.5-0.9% instructions, cycles within noise;
    // drains average 2.6 lines).
    FastLineCache::View v = g_fast_cache.view();
    const int* qbuf = queue.data();
    std::size_t qh = queue.head();
    const std::size_t qt = queue.tail();
    std::uint64_t h = 0;
    if (FAST && qh < qt) h = g_fast_cache.hash_tm<KW>(keys + static_cast<std::size_t>(qbuf[qh]) * kw, tagrec[qbuf[qh]]);
    while (qh < qt) {
        const int index = qbuf[qh++];
        // Per pop: clearing the drained range after the loop took +3.2% to
        // +4.4% instructions on three puzzles.
        dirty[index] = 0;
        std::uint64_t next_h = 0;
        if (FAST && qh < qt) {
            const int nx = qbuf[qh];
            next_h = g_fast_cache.hash_tm<KW>(keys + static_cast<std::size_t>(nx) * kw, tagrec[nx]);
            FastLineCache::prefetch<KW>(v, next_h);
        } else if (FAST) {
            // The other direction's first line, on its current key. This line's
            // write may still change that (11 to 19% of the switches): then a
            // wrong slot is fetched, at no cost to the result.
            const FifoQueue& oq = is_row ? pic.col_queue : pic.row_queue;
            if (!oq.empty()) {
                const int ox = oq.front();
                const std::uint64_t* okeys = is_row ? pic.col_keys.data() : pic.row_keys.data();
                const std::uint64_t* otag = (is_row ? g_col_tag : g_row_tag).data();
                FastLineCache::prefetch<KW>(v, g_fast_cache.hash_tm<KW>(okeys + static_cast<std::size_t>(ox) * kw, otag[ox]));
            }
        }
        BatchResult r = solve_one_batch<FAST, KW>(mapped, index, !is_row, pic, h, v, keys, tagrec);
        h = next_h;
        if (!r.success) {
            queue.set_head(qh);  // the failed line is popped, as before
            return false;
        }
        if (r.n8 > 0 || (r.n8 == BatchResult::kLegacy && r.ded != nullptr)) {
            if (is_row) write_intersection<FAST, KW, true>(r, index, pic, trail);
            else write_intersection<FAST, KW, false>(r, index, pic, trail);
        }
    }
    queue.reset();
    return true;
}

// To a fixpoint. False on a contradiction, leaving the queues as they are for the
// caller's revert.
template <bool FAST, int KW>
bool propagate_t(const std::vector<const LineSpec*>& mapped_rows,
                 const std::vector<const LineSpec*>& mapped_cols,
                 Picture& pic,
                 Trail& trail) {
    while (pic.has_dirty()) {
        if (!pic.row_queue.empty() && !solve_lines<FAST, KW>(mapped_rows, pic, true, trail)) return false;
        if (!pic.col_queue.empty() && !solve_lines<FAST, KW>(mapped_cols, pic, false, trail)) return false;
    }
    return true;
}

// Dispatched once per propagation, not per line, so that hash and key compare are
// straight-line code (a 90 x 69 count run -10.7% instructions).
inline bool propagate(const std::vector<const LineSpec*>& mapped_rows,
                      const std::vector<const LineSpec*>& mapped_cols,
                      Picture& pic,
                      Trail& trail) {
    if (!g_fast_mode) return propagate_t<false, 0>(mapped_rows, mapped_cols, pic, trail);
    switch (pic.key_words) {
        case 1: return propagate_t<true, 1>(mapped_rows, mapped_cols, pic, trail);
        case 2: return propagate_t<true, 2>(mapped_rows, mapped_cols, pic, trail);
        case 3: return propagate_t<true, 3>(mapped_rows, mapped_cols, pic, trail);
        case 4: return propagate_t<true, 4>(mapped_rows, mapped_cols, pic, trail);
        default: return propagate_t<true, 0>(mapped_rows, mapped_cols, pic, trail);
    }
}

int count_solved_pixels(const Picture& pic) {
    return pic.height() * pic.width() - pic.unknown_count;
}

// Settles (row, col) to val with all that follows, then reverts it. Precondition:
// both queues empty, all dirty bits 0. pixels_filled is 0 on a contradiction.

struct ProbeResult {
    bool ok;
    int pixels_filled;
};

// What the probes of one pass at one node imply about each other. When probing A=v
// settled B=w without a contradiction, B=w alone reaches a subset of that fixpoint
// (line propagation is monotone), so it is consistent and settles at most as many
// cells. A later probe whose bound is below the best branch score so far can become
// neither the branch cell nor forced: it is skipped and the bound stands in for its
// fill, and the tree is the same. Only probes that fill less than note_below, the
// best score, are recorded: a higher bound matters only once the best grows past
// it, and those carry the long trails. Bounds hold for one board: a forced commit
// calls invalidate().
struct ProbeBounds {
    // Per (cell, value) the generation's complement in the high half and the
    // fill in the low half, so that the smallest fill of the current generation
    // is the minimum word. An empty word (all ones) never matches the
    // generation (never 0).
    std::vector<std::uint64_t> v;
    std::uint32_t cur = 0;
    int W = 0;
    int note_below = 0;
    void reset(int height, int width) {
        const std::size_t n = static_cast<std::size_t>(height) * static_cast<std::size_t>(width) * 2;
        if (v.size() != n || cur == 0xFFFFFFFFu) { v.assign(n, ~0ULL); cur = 0; }
        W = width;
        ++cur;
    }
    void invalidate() {
        if (cur == 0xFFFFFFFFu) { std::fill(v.begin(), v.end(), ~0ULL); cur = 0; }
        ++cur;
    }
    std::uint64_t stamp() const { return static_cast<std::uint64_t>(~cur) << 32; }
    std::size_t at(int row, int col, std::int8_t val) const {
        return (static_cast<std::size_t>(row) * static_cast<std::size_t>(W) + static_cast<std::size_t>(col)) * 2 + static_cast<std::size_t>(val);
    }
    void note(int row, int col, std::int8_t val, std::uint64_t stamped_fill) {
        std::uint64_t& w = v[at(row, col, val)];
        w = std::min(w, stamped_fill);
    }
    // INT_MAX when no probe of this pass settled the cell to val.
    int bound(int row, int col, std::int8_t val) const {
        const std::uint64_t w = v[at(row, col, val)];
        return (w >> 32) == (stamp() >> 32) ? static_cast<int>(w & 0xFFFFFFFFu) : INT_MAX;
    }
};
std::uint64_t g_stat_probe_skips = 0;  // probes the bounds made unnecessary

// Returns the cells of the trail entries [first, last) to UNKNOWN, newest first,
// with everything in locals, as the pixel stores alias it. KW: the key word count
// when it is 1..4, else 0 (runtime). Not shipped: the key xors as loads from
// g_cross_xor (+0.35% on hard/3867 and hard/30532, +0.9% on easy_large/7382). Not
// built: restoring the keys from a snapshot taken at the node, about 720
// instructions a node on hard/3867 against 350 for its 27 reverted cells.
template <int KW>
inline void unset_cells_t(Picture& pic, const int* first, const int* last) {
    const std::size_t W = static_cast<std::size_t>(pic.width());
    const std::size_t kw = KW > 0 ? static_cast<std::size_t>(KW) : static_cast<std::size_t>(pic.key_words);
    std::int8_t* const px = pic.pixels.data();
    std::uint64_t* const rk = pic.row_keys.data();
    std::uint64_t* const ck = pic.col_keys.data();
    while (last != first) {
        // Unsigned, for no sign extension; the shift counts go to shlx
        // unmasked.
        const std::uint32_t e = static_cast<std::uint32_t>(*--last);
        const std::size_t row = e >> 16;
        const std::size_t col = e & 0xFFFFu;
        std::int8_t& cell = px[row * W + col];
        const std::uint64_t x = static_cast<std::uint64_t>(static_cast<int>(UNKNOWN) ^ static_cast<int>(cell));
        rk[row * kw + (KW == 1 ? 0 : col >> 5)] ^= shl_mod64(x, 2 * col);
        ck[col * kw + (KW == 1 ? 0 : row >> 5)] ^= shl_mod64(x, 2 * row);
        cell = UNKNOWN;
    }
}

inline void unset_cells(Picture& pic, const int* first, const int* last) {
    switch (pic.key_words) {
        case 1: unset_cells_t<1>(pic, first, last); break;
        case 2: unset_cells_t<2>(pic, first, last); break;
        case 3: unset_cells_t<3>(pic, first, last); break;
        case 4: unset_cells_t<4>(pic, first, last); break;
        default: unset_cells_t<0>(pic, first, last); break;
    }
}

struct ProbeGuard {
    Picture& pic;
    Trail& trail;
    int saved_unknown_count;

    ProbeGuard(Picture& p, Trail& t)
        : pic(p),
          trail(t),
          saved_unknown_count(p.unknown_count) {
        assert(p.row_queue.empty() && p.col_queue.empty());
    }

    ~ProbeGuard() {
        // Not by Picture::set_pixel, which adjusts unknown_count only for the
        // UNKNOWN -> value direction.
        unset_cells(pic, trail.changed_cell_indices.begin(), trail.changed_cell_indices.end());
        pic.unknown_count = saved_unknown_count;

        // Anything in the queue has dirty[i] = 1, so clearing those restores
        // all flags.
        while (!pic.row_queue.empty()) {
            int i = pic.row_queue.front();
            pic.row_queue.pop_front();
            pic.row_dirty[i] = 0;
        }
        pic.row_queue.reset();
        while (!pic.col_queue.empty()) {
            int j = pic.col_queue.front();
            pic.col_queue.pop_front();
            pic.col_dirty[j] = 0;
        }
        pic.col_queue.reset();
    }
};

ProbeResult probe_cell(int row,
                       int col,
                       std::int8_t val,
                       const std::vector<const LineSpec*>& mapped_rows,
                       const std::vector<const LineSpec*>& mapped_cols,
                       Picture& pic,
                       ProbeBounds* bounds) {
    // Reused: probe_cell never nests, and the last ProbeGuard has reverted
    // every cell.
    static thread_local Trail trail;
    trail.changed_cell_indices.clear();
    // For CellTrail::append, which is unchecked.
    trail.changed_cell_indices.reserve(static_cast<std::size_t>(pic.height()) * static_cast<std::size_t>(pic.width()));
    ProbeMemo* memo = nullptr;
    if (g_memo_enabled) {
        memo = &g_memo[static_cast<std::size_t>(row) * pic.width() + col].v[val == FULL ? 1 : 0];
        if (memo->gen != 0) {
            bool valid = true;
            for (int w = 0; w < g_memo_words && valid; ++w) {
                std::uint64_t m = memo->touched[w];
                while (m != 0) {
                    const int b = 64 * w + __builtin_ctzll(m);
                    m &= m - 1;
                    if (g_line_stamp[static_cast<std::size_t>(b)] > memo->gen) { valid = false; break; }
                }
            }
            if (g_debug_stats) { ++g_stat_memo_checked; if (valid) ++g_stat_memo_valid; }
            if (valid) {
                if (g_debug_stats && memo->ok) ++g_stat_probe_ok;
                // The caller compares absolute known counts within one pass.
                return memo->ok ? ProbeResult{true, count_solved_pixels(pic) + static_cast<int>(memo->fill)} : ProbeResult{false, 0};
            }
        }
    }
    if (g_debug_stats) { ++g_stat_probes; g_stat_probe_cur = 0; }
    struct ProbeStat { ~ProbeStat() { if (g_debug_stats) ++g_stat_probe_lookups_hist[std::min<std::uint64_t>(g_stat_probe_cur, 63)]; } } probe_stat;

    ProbeGuard guard(pic, trail);

    pic.set_known(row, col, val);
    trail.changed_cell_indices.push_back(trail_pack(row, col));

    pic.mark_row_dirty(row);
    pic.mark_col_dirty(col);

    // Only the row and column just set can be inconsistent, and both are dirty.
    const bool consistent = propagate(mapped_rows, mapped_cols, pic, trail);
    if (memo != nullptr) {
        memo->gen = g_gen;
        memo->ok = consistent ? 1 : 0;
        memo->fill = static_cast<std::uint16_t>(trail.changed_cell_indices.size());
        std::uint64_t t[kMemoWords] = {0, 0, 0};
        const int H = g_memo_H;
        for (int e : trail.changed_cell_indices) {
            const int r = trail_row(e), b = H + trail_col(e);
            t[r >> 6] |= 1ULL << (r & 63);
            t[b >> 6] |= 1ULL << (b & 63);
        }
        for (int w = 0; w < kMemoWords; ++w) memo->touched[w] = t[w];
    }
    if (!consistent) {
        return ProbeResult{false, 0};
    }

    if (g_debug_stats) ++g_stat_probe_ok;
    const int filled = count_solved_pixels(pic);
    if (bounds != nullptr && filled < bounds->note_below) {
        const int W = pic.width();
        const std::int8_t* px = pic.pixels.data();
        const std::uint64_t stamped = bounds->stamp() | static_cast<std::uint32_t>(filled);
        for (int e : trail.changed_cell_indices) {
            const int r = trail_row(e), c = trail_col(e);
            bounds->note(r, c, px[r * W + c], stamped);
        }
    }
    if (g_debug_impl) {
        g_impl_off.push_back(static_cast<int>(g_impl_rec.size()));
        const int W = pic.width();
        for (int e : trail.changed_cell_indices) {
            const int v = pic.pixels[trail_row(e) * W + trail_col(e)] == FULL ? 1 : 0;
            g_impl_rec.push_back((e << 1) | v);
        }
    }
    return ProbeResult{true, filled};
}

// Implication graph of the node's probe record (see g_debug_impl). Fills `forced`
// with the (packed cell, value) pairs every solution below this node must take;
// false when the node is dead.
bool impl_analyze(const Picture& pic, const std::vector<std::pair<int, int>>& unknown_coords,
                  std::vector<std::pair<int, std::int8_t>>& forced) {
    forced.clear();
    const int H = pic.height(), W = pic.width();
    const int U = static_cast<int>(unknown_coords.size());
    const int V = 2 * U;
    std::vector<int> cell_idx(static_cast<std::size_t>(H) * W, -1);
    for (int k = 0; k < U; ++k) cell_idx[unknown_coords[k].first * W + unknown_coords[k].second] = k;
    auto lit = [&](int packed) -> int {
        const int e = packed >> 1;
        const int k = cell_idx[trail_row(e) * W + trail_col(e)];
        return k < 0 ? -1 : 2 * k + (packed & 1);
    };
    std::vector<int> deg(V + 1, 0);
    std::vector<std::pair<int, int>> edges;
    g_impl_off.push_back(static_cast<int>(g_impl_rec.size()));
    for (std::size_t i = 0; i + 1 < g_impl_off.size(); ++i) {
        const int a = lit(g_impl_rec[g_impl_off[i]]);
        if (a < 0) continue;
        for (int j = g_impl_off[i] + 1; j < g_impl_off[i + 1]; ++j) {
            const int b = lit(g_impl_rec[j]);
            if (b < 0) continue;
            edges.emplace_back(a, b);
            edges.emplace_back(b ^ 1, a ^ 1);
        }
    }
    g_impl_off.pop_back();
    g_stat_impl_edges += edges.size();
    for (auto& e : edges) ++deg[e.first + 1];
    for (int v = 0; v < V; ++v) deg[v + 1] += deg[v];
    std::vector<int> adj(edges.size());
    {
        std::vector<int> pos(deg.begin(), deg.end() - 1);
        for (auto& e : edges) adj[pos[e.first]++] = e.second;
    }
    std::vector<int> index(V, -1), low(V, 0), comp(V, -1), stk;
    std::vector<char> on(V, 0);
    int idx = 0, ncomp = 0;
    std::vector<int> comp_order;  // components in order of completion = reverse topological
    for (int s = 0; s < V; ++s) {
        if (index[s] >= 0) continue;
        std::vector<std::pair<int, int>> call;  // (vertex, next edge position)
        call.emplace_back(s, deg[s]);
        index[s] = low[s] = idx++; stk.push_back(s); on[s] = 1;
        while (!call.empty()) {
            int v = call.back().first;
            int& p = call.back().second;
            if (p < deg[v + 1]) {
                int w = adj[p++];
                if (index[w] < 0) {
                    index[w] = low[w] = idx++; stk.push_back(w); on[w] = 1;
                    call.emplace_back(w, deg[w]);
                } else if (on[w]) {
                    low[v] = std::min(low[v], index[w]);
                }
            } else {
                if (low[v] == index[v]) {
                    while (true) {
                        int w = stk.back(); stk.pop_back(); on[w] = 0; comp[w] = ncomp;
                        if (w == v) break;
                    }
                    ++ncomp;
                }
                call.pop_back();
                if (!call.empty()) {
                    int u = call.back().first;
                    low[u] = std::min(low[u], low[v]);
                }
            }
        }
    }
    // Tarjan numbers components in reverse topological order, so reach sets can
    // be built in component order.
    const int words = (V + 63) / 64;
    std::vector<std::uint64_t> reach(static_cast<std::size_t>(ncomp) * words, 0);
    std::vector<std::vector<int>> members(ncomp);
    for (int v = 0; v < V; ++v) members[comp[v]].push_back(v);
    for (int c = 0; c < ncomp; ++c) {
        std::uint64_t* rc = &reach[static_cast<std::size_t>(c) * words];
        for (int v : members[c]) {
            rc[v >> 6] |= 1ULL << (v & 63);
            for (int p = deg[v]; p < deg[v + 1]; ++p) {
                const int w = adj[p];
                const int cw = comp[w];
                if (cw == c) continue;
                const std::uint64_t* rw = &reach[static_cast<std::size_t>(cw) * words];
                for (int i = 0; i < words; ++i) rc[i] |= rw[i];
            }
        }
    }
    for (int k = 0; k < U; ++k) {
        const int l0 = 2 * k, l1 = 2 * k + 1;
        const bool f0 = (reach[static_cast<std::size_t>(comp[l0]) * words + (l1 >> 6)] >> (l1 & 63)) & 1;  // l0 -> l1: l0 false
        const bool f1 = (reach[static_cast<std::size_t>(comp[l1]) * words + (l0 >> 6)] >> (l0 & 63)) & 1;  // l1 -> l0: l1 false
        if (f0 && f1) return false;
        if (f0) forced.emplace_back(trail_pack(unknown_coords[k].first, unknown_coords[k].second), FULL);
        else if (f1) forced.emplace_back(trail_pack(unknown_coords[k].first, unknown_coords[k].second), EMPTY);
    }
    return true;
}


// Reverts pic to the branch entry at `mark`, with queues empty and dirty bits 0.
void revert_branch(Picture& pic,
                   Trail& trail,
                   std::size_t mark,
                   int saved_unknown_count) {
    // Entries below `counted` were subtracted from the per-line counts at a
    // branch node, those above it never were.
    const int* tr = trail.changed_cell_indices.data();
    const std::size_t n = trail.changed_cell_indices.size();
    const std::size_t split = std::max(mark, std::min(n, trail.counted));
    if (g_memo_enabled && n > mark) memo_next_gen();  // a revert changes its lines too
    // The stamps and the counts do not depend on the pixels, so each range is
    // unset in one pass.
    if (g_memo_enabled) {
        for (std::size_t i = n; i > mark; ) {
            const int e = tr[--i];
            stamp_cell(trail_row(e), trail_col(e));
        }
    }
    unset_cells(pic, tr + split, tr + n);
    for (std::size_t i = split; i > mark; ) {
        const int e = tr[--i];
        trail.unsettle(trail_row(e), trail_col(e));
    }
    unset_cells(pic, tr + mark, tr + split);
    if (n > mark) trail.changed_cell_indices.resize(mark);
    if (trail.counted > mark) trail.counted = mark;
    pic.unknown_count = saved_unknown_count;
    while (!pic.row_queue.empty()) {
        int i = pic.row_queue.front();
        pic.row_queue.pop_front();
        pic.row_dirty[i] = 0;
    }
    pic.row_queue.reset();
    while (!pic.col_queue.empty()) {
        int j = pic.col_queue.front();
        pic.col_queue.pop_front();
        pic.col_dirty[j] = 0;
    }
    pic.col_queue.reset();
}

#include "odds.hpp"
#include "layers.hpp"
#include "sweep.hpp"

void make_sweeper(SolveState& state, int key_words, const std::vector<const LineSpec*>& rows, const std::vector<const LineSpec*>& cols) {
    const std::size_t budget = g_line_cache_budget / 2;
    switch (key_words) {
        case 1: state.sweeper = std::make_shared<Sweeper<1>>(state, rows, cols, budget); break;
        case 2: state.sweeper = std::make_shared<Sweeper<2>>(state, rows, cols, budget); break;
        case 3: state.sweeper = std::make_shared<Sweeper<3>>(state, rows, cols, budget); break;
        default: state.sweeper = std::make_shared<Sweeper<4>>(state, rows, cols, budget); break;
    }
}

#include "crew.hpp"

// Counts the region that the sweeper has loaded line by line (see LayerCount), when
// that is thought to pay against a sweep of so many nodes. Not shipped: the direction
// that a sample of the keys thinks best, as it misses most of their meetings (100 to
// 1000 times too many keys); first looking whether each line ahead still has a filling
// (easy_medium/8424 1.6M keys instead of 3.5M, but its sweep has 64k nodes), or whether
// those ahead can go on from each few neighbouring states, the others left free (up to
// 40% fewer fillings, for more than they cost).
// `begun`: a count that took too many fillings, to go on with after the estimates.
bool count_layers(SolveState& state, double nodes, std::unique_ptr<LayerCount>& begun) {
    const auto stopped = [] {
        static unsigned asked = 0;
        if ((++asked & 15) == 0 && g_progress_interval > 0.0) maybe_print_progress();
        return g_stop_requested != 0;
    };
    // What the lists of one region took is kept for those of the next: a page that is
    // given back and asked for again costs some 8000 cycles.
    [[maybe_unused]] static const bool kept = mallopt(M_MMAP_THRESHOLD, 1 << 30) != 0 && mallopt(M_TRIM_THRESHOLD, INT_MAX) != 0;
    const std::unique_ptr<LayerCount> before = std::move(begun);
    const double most = nodes == 0 ? kMostKeys : std::min(kMostKeysEver, std::pow(nodes * kNodeFillings / kBoundFillings, 1 / kBoundPower));
    if (most < kMostKeys) return false;
    const std::vector<LayerCount::Line> rows = state.sweeper->lines(0), cols = state.sweeper->lines(1);
    if (rows.empty() || cols.empty()) return false;
    LayerCount by_rows(rows, cols, most), by_cols(cols, rows, std::min(most, by_rows.bound()));
    LayerCount& layers = before ? *before : by_rows.bound() <= by_cols.bound() ? by_rows : by_cols;
    if (layers.bound() > most) return false;
    // A region that differs from an earlier one only in cells that are known, as the
    // halves of easy_large/36950 do, has its count. Its key takes some 100,000
    // instructions, so there is none before one has been worth keeping. No other of
    // the 184 puzzles that branch has such a pair, or one with rows and columns swapped.
    const auto shape = [&] {
        std::uint64_t a = 0x9E3779B97F4A7C15ULL, b = 0;
        const auto add = [&](std::uint64_t v) {
            const u128 p = static_cast<u128>(a ^ v) * 0xD6E8FEB86659FD93ULL;
            a = static_cast<std::uint64_t>(p) ^ b;
            b = (b << 23 | b >> 41) * 0xA0761D6478BD642FULL + (static_cast<std::uint64_t>(p >> 64) ^ v);
        };
        by_rows.shape(add);
        add(~0ULL);
        by_cols.shape(add);
        add(0);
        return StateTable::normalize(a, b);
    };
    if (state.shapes_kept) {
        if (const StateTable::Slot* const hit = state.state_cache.find_any(shape())) {
            state.state_cache.used(hit);
            state.result = state.state_cache.count(hit);
            state.sweeper->counted(state.result, StateTable::decode_work(StateTable::work(hit)));
            return true;
        }
    }
    u128 count = 0;
    std::uint64_t limit = std::max(kMostFillings, static_cast<std::uint64_t>(std::min(nodes * kLayersNode, 1e18)));
    if (state.node_limit) limit = std::min(limit, (state.node_limit - std::min(state.node_limit, state.nodes)) * kLayersNode);
    const std::uint64_t had = layers.fillings() / kLayersNode;
    const bool done = layers.run(limit, stopped) && layers.count(count);
    state.branch_nodes += layers.fillings() / kLayersNode - had;
    state.nodes += layers.fillings() / kLayersNode - had;
    if (!done) {
        if (!before && layers.goes_on()) begun = std::make_unique<LayerCount>(std::move(layers));
        return false;
    }
    state.result = count;
    if (layers.fillings() >= kShapeFillings) {
        state.state_evictions += state.state_cache.insert_any(shape(), count, layers.fillings() / kLayersNode);
        state.shapes_kept = true;
    }
    state.sweeper->counted(count, layers.fillings() / kLayersNode);
    return true;
}

// Whether the region is its own mirror image, on a board whose clues are.
bool mirrored(SolveState& state, const Picture& pic, const std::vector<const LineSpec*>& rows, const std::vector<const LineSpec*>& cols) {
    const auto alike = [](const std::vector<const LineSpec*>& specs) { return std::equal(specs.begin(), specs.end(), specs.rbegin()); };
    if (!alike(rows) && !alike(cols)) return false;
    state.sweeper->load(pic);
    const std::vector<LayerCount::Line> lines[2] = {state.sweeper->lines(0), state.sweeper->lines(1)};
    return !lines[0].empty() && !lines[1].empty() && (LayerCount::mirrored(lines[0], lines[1]) || LayerCount::mirrored(lines[1], lines[0]));
}

// Counts the current region by a sweep: first in the direction that won last (see
// kSweepAgain), then by estimates of all four, which take turns (see kSweepLoyal).
// With `trial` the sweep itself is on trial (see kTrialBelow): given up, it sets
// given_up and leaves the node as it found it.
bool race_sweeps(const std::vector<const LineSpec*>& mapped_rows,
                 const std::vector<const LineSpec*>& mapped_cols,
                 Picture& pic,
                 SolveState& state,
                 const OnSolution& on_solution,
                 Trail& trail,
                 bool trial,
                 bool& given_up) {
    const std::size_t mark = trail.changed_cell_indices.size();
    const int saved_unknown_count = pic.unknown_count;
    const std::size_t key_mark = state.key_undo.size();
    const StateTable::Key gk = state.grid_key, rgk = state.region_key;
    const std::vector<char> region_row = state.region_row, region_col = state.region_col;
    const std::vector<std::uint64_t> region_bits = state.region_bits;
    const std::vector<int> dirty_rows = trail.dirty_rows, dirty_cols = trail.dirty_cols;  // a gated node leaves some
    const std::size_t path_len = state.path_len;
    const int depth = state.branch_depth;
    const double mass = g_explored_mass, scale = g_mass_scale;
    const u128 counted = g_counted_so_far;
    const int H = pic.height();
    const std::uint64_t first_node = state.branch_nodes;
    const int solutions = state.solutions_found;
    const bool latched = state.skip_probing;
    std::uint64_t stop_at = trial ? first_node + static_cast<std::uint64_t>(kTrialCap * static_cast<double>(state.useful_work())) : ~0ULL;
    state.on_trial = trial;
    state.trials += trial;
    ++g_stat_race_roots;
    if (state.use_state_cache && g_fast_mode && !state.sweeper) make_sweeper(state, pic.key_words, mapped_rows, mapped_cols);
    SweeperBase* const sweeper = state.use_state_cache ? state.sweeper.get() : nullptr;  // probing makes one without the state cache too
    if (sweeper) sweeper->load(pic);
    // Sweeps `way` for at most `budget` nodes. True when the race
    // ends there: finished, stopped or not wanted any more.
    bool result = true;
    double gain = 0;  // the share of the region it explored
    double straight = HUGE_VAL;  // the nodes that the best of the four directions is thought to take
    const auto ends = [&](const SweepWay& way, double budget) {
        const int dir = way.dir;
        const std::uint64_t left = stop_at - std::min(stop_at, state.branch_nodes);
        state.race_limit = budget < static_cast<double>(left) ? state.branch_nodes + static_cast<std::uint64_t>(budget) : stop_at;
        state.sweep_dir = dir;
        state.sweep_way = g_sweep_way.value_or(way);
        const bool done = sweeper ? (state.crew ? state.crew->run(*sweeper, pic) : sweeper->run()) : solve_backtrack(mapped_rows, mapped_cols, pic, state, on_solution, trail);
        state.sweep_dir = -1;
        state.race_limit = ~0ULL;
        if (done) {
            const double took = static_cast<double>(state.branch_nodes - first_node);
            if (way.across == 0) {
                state.last_sweep = took;
                if (took >= g_sweep_race) {
                    state.long_wins = dir == state.long_pref ? state.long_wins + 1 : 1;
                    state.long_pref = dir;
                }
                state.sweep_pref = dir;
            } else if (took >= kAcrossLearnt) {
                const double gain = straight / took;
                state.crossed_trust = std::clamp(state.crossed_way.across > 0 ? std::sqrt(gain * state.crossed_trust) : gain, 1.0, kAcrossTrust);
                state.crossed_way = way;
            }
            state.trials_won += trial;
            if (trial) state.trial_nodes[state.result != 0] += state.branch_nodes - first_node;
            return true;
        }
        result = state.race_abort;
        if (!result) return true;
        state.race_abort = false;
        given_up = latched && !state.skip_probing;
        gain = (g_explored_mass - mass) / (scale * half_pow(static_cast<std::uint64_t>(depth)));
        revert_branch(pic, trail, mark, saved_unknown_count);
        for (std::size_t j = state.key_undo.size(); j > key_mark; --j) {
            const SolveState::KeyUndo& u = state.key_undo[j - 1];
            if (u.line < H) state.row_hash[static_cast<std::size_t>(u.line)] = u.old;
            else state.col_hash[static_cast<std::size_t>(u.line - H)] = u.old;
        }
        state.key_undo.resize(key_mark);
        state.grid_key = gk;
        state.region_key = rgk;
        for (int r : trail.dirty_rows) trail.row_hash_dirty[static_cast<std::size_t>(r)] = 0;
        trail.dirty_rows.clear();
        for (int c : trail.dirty_cols) trail.col_hash_dirty[static_cast<std::size_t>(c)] = 0;
        trail.dirty_cols.clear();
        for (int r : dirty_rows) { trail.row_hash_dirty[static_cast<std::size_t>(r)] = 1; trail.dirty_rows.push_back(r); }
        for (int c : dirty_cols) { trail.col_hash_dirty[static_cast<std::size_t>(c)] = 1; trail.dirty_cols.push_back(c); }
        state.region_row = region_row;
        state.region_col = region_col;
        state.region_bits = region_bits;
        state.path_len = path_len;
        state.branch_depth = depth;
        g_explored_mass = mass;
        g_mass_scale = scale;
        g_counted_so_far = counted;
        return given_up;
    };
    const auto rare = [&] { return static_cast<double>(state.state_hits) * kTuneRare < static_cast<double>(state.state_lookups); };
    bool over = !trial && sweeper && ends(SweepWay{state.sweep_pref}, kSweepTried);
    std::unique_ptr<LayerCount> begun;
    const auto counts = [&](double nodes) {
        if (over || trial || !sweeper || !count_layers(state, nodes, begun)) return;
        over = true;
        g_explored_mass = mass + half_pow(static_cast<std::uint64_t>(depth)) * scale;
        if (region_row.empty()) state.solutions_found += static_cast<int>(std::min<u128>(state.result, 2));
    };
    counts(0);
    if (!over) over = ends(SweepWay{state.sweep_pref}, std::max<double>(g_sweep_race, rare() ? 0 : std::min(kSweepAgain * state.last_sweep, kSweepAgainMost)));
    double cost[4] = {};  // the nodes each direction is thought to take
    double spent = 0;  // those the last estimates took
    // age: the nodes it has run since the last estimates. lean: what its estimates are
    // divided by. all: the nodes it has run.
    struct Run { SweepWay way; double cost = 0, age = 0, lean = 1, all = 0; };
    std::vector<Run> runs;  // the four directions, then ways that begin across
    bool crossed = false;   // whether those have been looked for
    // Of `ways` those thought to take the fewest nodes, and after one estimate at most
    // `limit`, the best first. `enough`: what a sweep takes without them.
    const auto likely = [&](const std::vector<SweepWay>& ways, double enough, double limit) {
        std::vector<Run> kept;
        for (const SweepWay& way : ways) kept.push_back(Run{way});
        const auto estimates = [&](std::size_t sampled, int round) {
            std::vector<SweepWay> asked;
            for (const Run& r : kept) asked.push_back(r.way);
            std::vector<double> e(asked.size());
            const double most = kSweepFar * kSweepHopeless * enough;
            if (state.crew && !asked.empty()) state.crew->estimate(*sweeper, pic, asked, most, sampled, e.data(), round);
            for (std::size_t i = 0; i < asked.size() && !state.crew; ++i) e[i] = sweeper->estimate(asked[i], most, sampled, round);
            return e;
        };
        const auto keep = [&](std::size_t most, double limit) {
            std::sort(kept.begin(), kept.end(), [](const Run& a, const Run& b) { return a.cost < b.cost; });
            while (!kept.empty() && (kept.size() > most || kept.back().cost > limit)) kept.pop_back();
        };
        for (int round = 0; round <= kRounds; ++round) {
            const std::vector<double> e = estimates(SweeperBase::kSampled, round);
            for (std::size_t i = 0; i < kept.size(); ++i) kept[i].cost += (e[i] - kept[i].cost) / (round + 1);
            if (round == 0) keep(kAcrossKept, limit);
        }
        keep(kAcrossFiner, HUGE_VAL);
        if (enough >= kAcrossFrom) {
            std::vector<double> e = estimates(SweeperBase::kSampled * kFiner, 0);
            const std::vector<double> more = estimates(SweeperBase::kSampled * kFiner, 1);
            for (std::size_t i = 0; i < kept.size(); ++i) kept[i].cost = std::sqrt(kept[i].cost * std::sqrt(e[i] * more[i]));
            keep(kAcrossFiner, HUGE_VAL);
        }
        return kept;
    };
    if (!over) {
        ++g_stat_race_ran;
        double least = trial ? static_cast<double>(stop_at - std::min(stop_at, state.branch_nodes)) / kSweepHopeless : HUGE_VAL;
        double best = HUGE_VAL;
        const std::uint64_t before = state.branch_nodes;
        if (state.crew) {
            state.crew->estimate(*sweeper, pic, {SweepWay{0}, SweepWay{1}, SweepWay{2}, SweepWay{3}}, kSweepHopeless * least, SweeperBase::kSampled, cost);
            best = *std::min_element(cost, cost + 4);
        }
        bool sure = false;
        for (int i = 0; i < 4 && !over && !state.crew; ++i) {
            const int dir = state.sweep_pref ^ i;
            if (sweeper) {
                // The estimates left would take more nodes than the best sweep
                // so far.
                if (i > 0 && (sure || best * i < static_cast<double>((4 - i) * (state.branch_nodes - before)))) {
                    cost[dir] = kSweepHopeless * best;
                    continue;
                }
                cost[dir] = sweeper->estimate(SweepWay{dir}, kSweepHopeless * least);
                sure = i == 0 && state.long_wins >= 2 && state.last_sweep >= g_sweep_race && cost[dir] < kSweepSure * static_cast<double>(state.branch_nodes - before);
            } else {
                if (i > 0) over = ends(SweepWay{dir}, g_sweep_race);
                cost[dir] = g_sweep_race / std::max(gain, 1e-300);
            }
            least = std::min(least, cost[dir]);
            best = std::min(best, cost[dir]);
        }
        if (sweeper && !over && !latched && !rare()) {
            std::vector<SweepWay> near;
            for (int d = 0; d < 4; ++d) if (cost[d] <= kSweepFar * best) near.push_back(SweepWay{d});
            for (int round = 1; round <= kRounds && best > kRoundPays * static_cast<double>(state.branch_nodes - before); ++round) {
                double more[4];
                const double enough = kSweepFar * kSweepHopeless * best;
                if (state.crew) state.crew->estimate(*sweeper, pic, near, enough, SweeperBase::kSampled, more, round);
                for (std::size_t i = 0; i < near.size(); ++i) {
                    if (!state.crew) more[i] = sweeper->estimate(near[i], enough, SweeperBase::kSampled, round);
                    cost[near[i].dir] += (more[i] - cost[near[i].dir]) / (round + 1);
                }
                best = *std::min_element(cost, cost + 4);
            }
        }
        if (sweeper && !over && best < HUGE_VAL) {
            if (!rare() && state.tuned > 0) {
                sweeper->untune();
                state.tuned = 0;
            }
            if (rare() && state.state_lookups >= (latched ? kTuneLatched : kTuneAfter) && best >= kTuneFrom && state.tuned * kTuneShare <= state.branch_nodes) {
                const std::uint64_t untuned = state.branch_nodes;
                const int dir = static_cast<int>(std::min_element(cost, cost + 4) - cost);
                const bool tuned = sweeper->tune(dir, kTuneSampled);
                state.tuned += state.branch_nodes - untuned;
                if (tuned) cost[dir] = std::min(cost[dir], sweeper->estimate(SweepWay{dir}, HUGE_VAL));
            }
        }
        spent = static_cast<double>(state.branch_nodes - before);
        for (int d = 0; d < 4; ++d) runs.push_back(Run{SweepWay{d}, cost[d]});
        straight = best;
        const SweepWay known = state.crossed_way;
        if (sweeper && !over && known.across > 0 && best >= kAcrossKnown && best < HUGE_VAL && known.across + 2 <= sweeper->crossed(known.dir)) {
            crossed = true;
            std::vector<SweepWay> akin{known};
            for (std::size_t i = 1; i < std::size(kAcross) && best >= kAcrossFrom; ++i) {
                const int less = kAcross[i - 1], more = kAcross[i];
                if (more == known.across) akin.push_back(SweepWay{known.dir, less, known.last});
                if (less == known.across && more + 2 <= sweeper->crossed(known.dir)) akin.push_back(SweepWay{known.dir, more, known.last});
            }
            const std::vector<Run> found = likely(akin, best, HUGE_VAL);
            if (!found.empty()) {
                Run r = found[0];
                r.lean = state.crossed_trust;
                r.cost /= r.lean;
                best = std::min(best, r.cost);
                runs.push_back(r);
            }
        }
        if (best < HUGE_VAL) counts(best);
    }
    static std::optional<SweepOdds> odds[std::size(kSpread)];  // each made when a race first asks for it: most small puzzles never do
    const int won = state.sweep_pref;
    if (!runs.empty()) runs[static_cast<std::size_t>(won)].cost /= kSweepLoyal;
    double ran = 0;  // the nodes all have run since the last estimates
    std::size_t finer = 0;
    bool extended = false;
    while (!over) {
        if (g_stop_requested) {  // the estimates are then none
            g_stop_path = state.path_string();
            result = false;
            break;
        }
        if (!odds[finer]) odds[finer].emplace(kSpread[finer]);
        const auto due = [&](const Run& r) { return (*odds[finer])(r.age, r.cost); };
        Run* run = &runs[0];
        for (Run& r : runs) if (due(r) < due(*run)) run = &r;
        double next = HUGE_VAL;
        for (const Run& r : runs) if (&r != run) next = std::min(next, due(r));
        const double least = due(*run);
        const double left = trial ? static_cast<double>(stop_at - std::min(stop_at, state.branch_nodes)) : HUGE_VAL;
        const bool looks = sweeper && !crossed && finer == 0 && std::min(least, left) >= kAcrossFrom && state.crossed_lost * kAcrossShare <= static_cast<double>(state.branch_nodes);
        if (looks && (least > left || ran >= kAcrossAfter * spent)) {
            crossed = true;
            const std::uint64_t before = state.branch_nodes;
            const double enough = std::min(least, left);
            std::vector<SweepWay> ways;
            for (const int across : kAcross)
                for (int dir = 0; dir < 4; ++dir)
                    for (const bool last : {false, true})
                        if (across + 2 <= sweeper->crossed(dir)) ways.push_back(SweepWay{dir, across, last});
            std::vector<Run> found = likely(ways, enough, kSweepFar * enough);
            while (!found.empty() && found.back().cost * kAcrossGain > enough) found.pop_back();
            if (found.empty()) state.crossed_lost += static_cast<double>(state.branch_nodes - before);
            runs.insert(runs.end(), found.begin(), found.end());
            continue;
        }
        const bool unsure = least > left && sweeper && finer + 1 < std::size(odds) && kFinerWorth * kFiner * spent < left;
        if (least > left && !unsure && sweeper && !std::exchange(extended, true)) {
            Run& most = *std::max_element(runs.begin(), runs.end(), [](const Run& a, const Run& b) { return a.all < b.all; });
            const double took = static_cast<double>(state.branch_nodes - first_node), more = kTrialMore * took;
            if (most.all > took / 2 && took > kTrialLook * (finer == 0 ? kFiner : 1) * spent) {
                const double e = sweeper->estimate(most.way, more, SweeperBase::kSampled * kFiner);
                if (e < more / 2) {
                    stop_at = state.branch_nodes + static_cast<std::uint64_t>(more);
                    most.cost = e;
                    most.age = 0;
                    continue;
                }
            }
        }
        if (least > left && !unsure) {
            given_up = true;
            break;
        }
        const auto loyal = [&](const Run& r) { return r.way.across == 0 && r.way.dir == won ? kSweepLoyal : 1; };
        const auto outrun = [&](const Run& r) { return kSweepOutran * r.cost * loyal(r); };
        const bool proven = run->way.across == 0 && run->way.dir == won && least < kSweepProven * state.last_sweep;
        const bool refines = sweeper && finer + 1 < std::size(odds) && !proven;
        const double pays = kFinerPays * kFiner * spent;
        const bool worth = least > kFinerWorth * kFiner * spent;
        if (unsure || (refines && ran >= pays && (worth || std::any_of(runs.begin(), runs.end(), [&](const Run& r) { return r.age >= outrun(r); })))) {
            const std::uint64_t before = state.branch_nodes;
            const std::size_t sampled = SweeperBase::kSampled * (finer == 0 ? kFiner : kFiner * kFiner);
            double best = left / kSweepHopeless;
            std::vector<std::pair<double, std::size_t>> was;
            for (std::size_t i = 0; i < runs.size(); ++i) was.emplace_back(due(runs[i]), i);
            std::sort(was.begin(), was.end());
            while (was.back().first > kSweepFar * least) was.pop_back();
            std::vector<SweepWay> near;
            for (const auto& w : was) near.push_back(runs[w.second].way);
            std::vector<double> cost(near.size());
            if (state.crew) state.crew->estimate(*sweeper, pic, near, kSweepHopeless * best, sampled, cost.data());
            for (std::size_t i = 0; i < near.size(); ++i) {
                if (!state.crew) cost[i] = sweeper->estimate(near[i], kSweepHopeless * best, sampled);
                Run& r = runs[was[i].second];
                // Ways are told apart best by all sizes of sample (see kAcross).
                const bool averaged = runs.size() > 4 && r.age < r.cost;
                if (!averaged || finer > 0) cost[i] /= std::sqrt(r.lean);
                if (averaged) cost[i] = std::sqrt(cost[i] * (r.cost - r.age) * loyal(r));
                if (cost[i] > left) cost[i] *= kTrialHopeless;
                best = std::min(best, cost[i]);
                r.age = 0;
                r.cost = cost[i] / loyal(r);
            }
            ++finer;
            ran = 0;
            spent = static_cast<double>(state.branch_nodes - before);
            continue;
        }
        double until = std::max(run->age * kSweepStep, run->cost * kSweepFirst);
        while ((*odds[finer])(until, run->cost) < kSweepHold * next) until *= kSweepStep;
        if (refines) until = std::min(until, std::max(run->age + std::max(pays - ran, 1000.0), worth ? 0 : outrun(*run)));
        if (looks) until = std::min(until, run->age + std::max(kAcrossAfter * spent - ran, 1000.0));
        // Without a table a sweep starts over.
        over = ends(run->way, sweeper ? until - run->age : until);
        ran += until - run->age;
        run->all += until - run->age;
        run->age = until;
    }
    state.on_trial = false;
    if (trial && given_up) {
        state.trial_spent += state.branch_nodes - first_node;
        state.solutions_found = solutions;
    }
    return result;
}

// Probes the cells until those left settle no more, on lines the engine takes. The
// order does not change that board, so the cells likely to settle next come first
// (see ProbeOrder). kQuiet: the board is as it was, and SweeperBase::probed() has
// the fills of every cell.
enum class Pass { kDead, kSettled, kQuiet };
Pass probe_board(const std::vector<const LineSpec*>& mapped_rows, const std::vector<const LineSpec*>& mapped_cols, Picture& pic, SolveState& state,
                 Trail& trail, const std::vector<std::pair<int, int>>& cells, const std::vector<int>& order, bool bounded) {
    ProbeOrder& next = state.probe_order;
    SweeperBase& sweeper = *state.sweeper;
    const int W = pic.width();
    next.start(cells, order, W, pic.height());
    next.aim(state.settled_row, state.settled_col);
    const auto take = [&] {
        int i = next.next();
        while (i >= 0 && pic.pixels[static_cast<std::size_t>(next.row(i) * W + next.col(i))] != UNKNOWN) i = next.next();
        return i;
    };
    const bool by_larger = state.keep_probing || g_branch_max;  // as the branch cell is chosen
    const bool dead = state.proves_dead() && !by_larger;
    int best = -1, best_row = 0, best_col = 0;                  // the highest score of a cell still unknown
    Pass pass = Pass::kQuiet;
    for (int i = take(); i >= 0;) {
        const int after = take(), row = next.row(i), col = next.col(i);
        const int ahead = after < 0 ? i : after;
        const SweeperBase::Fills f = sweeper.probe(row, col, next.row(ahead), next.col(ahead), bounded ? best : INT_MIN);
        const bool full = f.full >= 0, empty = f.empty >= 0;
        state.record_probe(!full || !empty);
        if (!full && !empty) return Pass::kDead;
        // Past the first branch only, where the strategy label no longer
        // depends on it. Instructions over eight sampling seeds: medium/18297
        // -4.4%, hard/23210 level.
        const bool agree = f.agree && state.count_mode && state.used_backtrack;
        if (full && empty && !agree) {
            int score = by_larger ? std::max(f.full, f.empty) : std::min(f.full, f.empty);
            if (dead && score > best) score = static_cast<int>(dead_score(f.full, f.empty));
            if (score > best) { best = score; best_row = row; best_col = col; }
            i = after;
            continue;
        }
        if (agree) {
            sweeper.settle_agreed(pic, trail);
        } else {
            next.settled(i, W);
            state.mark_contradiction();
            pic.set_known(row, col, full ? FULL : EMPTY);
            trail.changed_cell_indices.push_back(trail_pack(row, col));
            stamp_cell(row, col);
            pic.mark_row_dirty(row);
            pic.mark_col_dirty(col);
        }
        if (!propagate(mapped_rows, mapped_cols, pic, trail)) return Pass::kDead;
        pass = Pass::kSettled;
        if (pic.is_solved()) return pass;
        sweeper.load_probes(pic, state.branch_depth, true);
        // The fills only grow with the board, so the best cell stays as good.
        if (pic.pixels[static_cast<std::size_t>(best_row * W + best_col)] != UNKNOWN) best = -1;
        next.aim(state.settled_row = row, state.settled_col = col);
        i = take();
    }
    return pass;
}

// The picture's row keys with only the part's unknown cells left unknown.
std::vector<std::uint64_t> rows_of(const RegionPart& part, const Picture& pic) {
    std::vector<std::uint64_t> keys(pic.row_keys);
    const std::size_t kw = static_cast<std::size_t>(pic.key_words);
    for (std::size_t i = 0; i < keys.size(); ++i) keys[i] &= ~kUnknownBits | _pdep_u64(part.cells[0][i / kw].w[i % kw / 2] >> (32 * (i % kw & 1)), kUnknownBits);
    return keys;
}

bool solve_backtrack(const std::vector<const LineSpec*>& mapped_rows,
                     const std::vector<const LineSpec*>& mapped_cols,
                     Picture& pic,
                     SolveState& state,
                     const OnSolution& on_solution,
                     Trail& trail) {
    // false propagates as a stop signal, like the --max callback.
    if (state.node_limit && ++state.nodes > state.node_limit) {
        return false;
    }
    if (g_stop_requested) {
        g_stop_path = state.path_string();
        return false;
    }
    if (state.branch_nodes > state.race_limit) {
        state.race_abort = true;
        return false;
    }

    const int H = pic.height();
    const int W = pic.width();
    const std::int8_t* px = pic.pixels.data();

    // Brought up to date from the trail entries since the previous branch node
    // (see Trail): recounting every line was 27% of the latched node on
    // hard/6689.
    const int kw = pic.key_words;
    const std::uint64_t* rk = pic.row_keys.data();
    std::vector<std::uint64_t> part_keys;
    if (state.part) {
        part_keys = rows_of(*state.part, pic);
        rk = part_keys.data();
    }
    {
        const int* tr = trail.changed_cell_indices.data();
        const std::size_t n = trail.changed_cell_indices.size();
        for (std::size_t i = trail.counted; i < n; ++i) trail.settle(trail_row(tr[i]), trail_col(tr[i]));
        trail.counted = n;
    }
    const int* uir = trail.row_unknown.data();
    const int* uic = trail.col_unknown.data();

    const bool grown = std::exchange(state.grown, false);
    state.result = 0;  // every early return below is a dead branch
    const char* region = state.region_row.empty() ? nullptr : state.region_row.data();
    int n_unknown = pic.unknown_count;
    if (region) {
        // Only rows that still have unknowns: bucket 0 is those without.
        n_unknown = 0;
        const std::uint64_t* zero_rows = trail.row_bucket.data();
        for (int wd = 0; wd < trail.row_words; ++wd) {
            std::uint64_t m = state.region_bits[static_cast<std::size_t>(wd)] & ~zero_rows[wd];
            while (m != 0) {
                const int r = 64 * wd + __builtin_ctzll(m);
                m &= m - 1;
                if (state.part) for (int w = 0; w < kw; ++w) n_unknown += __builtin_popcountll(rk[r * kw + w] & kUnknownBits);
                else n_unknown += uir[r];
            }
        }
    }
    if (n_unknown == 0) {
        state.result = 1;
        return true;
    }

    StateTable::Key state_key{0, 0};
    const bool use_state_cache = state.use_state_cache;
    // Not in a part of a region: another part of it can have the same lines.
    // Its sweeps' states go by its own cells.
    bool cache_this_node = use_state_cache && state.part == nullptr;
    SmallTimer small_timer(n_unknown);
    int nb = 0;  // node-size bucket: log2 of the unknown cells
    nb = std::min(63 - __builtin_clzll(static_cast<std::uint64_t>(n_unknown)), SolveState::kScBuckets - 1);
    if (cache_this_node && state.sc_off[nb]) {
        // The trail's dirty lists go on and are applied at the next node that
        // needs the key.
        cache_this_node = false;
        if (++state.sc_skipped[nb] >= SolveState::kScResample) {
            state.sc_off[nb] = false;
            state.sc_skipped[nb] = 0;
        }
    }
    // The entry's work is in branch nodes, not cycles, so that what a full
    // table evicts, and so the tree, is the same on every run.
    const std::uint64_t nodes_at_entry = state.branch_nodes;
    // No node comes to the root's state again, and nine in ten of the puzzles
    // that propagation leaves open are solved there, by probes, without a key.
    const bool at_root = cache_this_node && state.branch_depth == 0 && region == nullptr;
    const auto take_key = [&] {
        if (!g_key_memo_ready) reset_key_memo(kw);
        // A sum of one 128-bit hash per line with unknowns, kept in SolveState
        // and updated for the lines the trail flagged since the last node.
        StateTable::Key* rh = state.row_hash.data();
        StateTable::Key* ch = state.col_hash.data();
        const std::uint64_t* ck = pic.col_keys.data();
        StateTable::Key& gk = state.grid_key;
        StateTable::Key& rgk = state.region_key;
        const char* const rcol = state.region_col.data();
        for (int r : trail.dirty_rows) {
            const StateTable::Key old = rh[r];
            state.key_undo.push_back(SolveState::KeyUndo{r, old});
            rh[r] = uir[r] > 0 ? residual_key(state.row_seed[static_cast<std::size_t>(r)], *mapped_rows[static_cast<std::size_t>(r)],
                                              px + static_cast<std::size_t>(r) * W, 1, static_cast<std::size_t>(W),
                                              rk + static_cast<std::size_t>(r) * kw, kw)
                               : StateTable::Key{0, 0};
            const std::uint64_t da = rh[r].a - old.a, db = rh[r].b - old.b;
            gk.a += da; gk.b += db;
            if (region && region[r]) { rgk.a += da; rgk.b += db; }
            trail.row_hash_dirty[static_cast<std::size_t>(r)] = 0;
        }
        trail.dirty_rows.clear();
        for (int c : trail.dirty_cols) {
            const StateTable::Key old = ch[c];
            state.key_undo.push_back(SolveState::KeyUndo{H + c, old});
            if (uic[c] > 0) {
                ch[c] = residual_key(state.col_seed[static_cast<std::size_t>(c)], *mapped_cols[static_cast<std::size_t>(c)],
                                     px + static_cast<std::size_t>(c), static_cast<std::size_t>(W), static_cast<std::size_t>(H),
                                     ck + static_cast<std::size_t>(c) * kw, kw);
            } else {
                ch[c] = StateTable::Key{0, 0};
            }
            const std::uint64_t da = ch[c].a - old.a, db = ch[c].b - old.b;
            gk.a += da; gk.b += db;
            if (region && rcol[c]) { rgk.a += da; rgk.b += db; }
            trail.col_hash_dirty[static_cast<std::size_t>(c)] = 0;
        }
        trail.dirty_cols.clear();
        state_key = region ? StateTable::normalize(rgk.a, rgk.b) : StateTable::normalize(gk.a, gk.b);
        // The lookup follows the split detection below, which hides the table's
        // latency. The lookup first, so that a hit skips the scan, was -1.1%
        // and -3.3% instructions but +1.4% and +1.2% cycles on hard/3867 and
        // hard/30532.
        state.state_cache.prefetch(state_key);
    };
    if (cache_this_node && !at_root) take_key();
    // Undone once the child's cells are reverted (see SolveState::key_undo). If
    // the node's lines are all up to date here, that leaves nothing dirty; a
    // node gated off the cache leaves its dirty lines dirty, and a restored
    // value is flagged again since it may predate them.
    std::size_t key_mark = state.key_undo.size();
    bool keys_clean = cache_this_node;
    StateTable::Key gk_at_mark = state.grid_key;
    StateTable::Key rgk_at_mark = state.region_key;
    auto restore_keys = [&]() {
        StateTable::Key* rh = state.row_hash.data();
        StateTable::Key* ch = state.col_hash.data();
        StateTable::Key& gk = state.grid_key;
        StateTable::Key& rgk = state.region_key;
        const char* const rcol = state.region_col.data();
        if (keys_clean) {
            // Every restored line returns to its value at the mark, so the grid
            // key does too.
            std::vector<SolveState::KeyUndo>& undo = state.key_undo;
            for (std::size_t i = undo.size(); i > key_mark; --i) {
                const SolveState::KeyUndo& u = undo[i - 1];
                if (u.line < H) rh[u.line] = u.old; else ch[u.line - H] = u.old;
            }
            undo.resize(key_mark);
            gk = gk_at_mark;
            rgk = rgk_at_mark;
            for (int r : trail.dirty_rows) trail.row_hash_dirty[static_cast<std::size_t>(r)] = 0;
            trail.dirty_rows.clear();
            for (int c : trail.dirty_cols) trail.col_hash_dirty[static_cast<std::size_t>(c)] = 0;
            trail.dirty_cols.clear();
            return;
        }
        while (state.key_undo.size() > key_mark) {
            const SolveState::KeyUndo u = state.key_undo.back();
            state.key_undo.pop_back();
            if (u.line < H) {
                const int r = u.line;
                const std::uint64_t da = u.old.a - rh[r].a, db = u.old.b - rh[r].b;
                gk.a += da; gk.b += db;
                if (region && region[r]) { rgk.a += da; rgk.b += db; }
                rh[r] = u.old;
                if (!trail.row_hash_dirty[static_cast<std::size_t>(r)]) {
                    trail.row_hash_dirty[static_cast<std::size_t>(r)] = 1;
                    trail.dirty_rows.push_back(r);
                }
            } else {
                const int c = u.line - H;
                const std::uint64_t da = u.old.a - ch[c].a, db = u.old.b - ch[c].b;
                gk.a += da; gk.b += db;
                if (region && rcol[c]) { rgk.a += da; rgk.b += db; }
                ch[c] = u.old;
                if (!trail.col_hash_dirty[static_cast<std::size_t>(c)]) {
                    trail.col_hash_dirty[static_cast<std::size_t>(c)] = 1;
                    trail.dirty_cols.push_back(c);
                }
            }
        }
    };

    int best_row = -1;
    int best_col = -1;
    std::int8_t best_first_val = FULL;
    bool sweeping = false;
    bool on_trial = false;
    const bool splits_lines = state.count_mode && use_state_cache && g_fast_mode;
    if (state.count_mode) {
        // Splits the region's unknown cells into regions joined by an unknown
        // cell: the count is the product of theirs. A component grows from its
        // lowest row by OR-ing the unknown bits of every row it reaches into a
        // column mask and sweeping the remaining rows for one that shares a
        // column with the mask, until a sweep adds nothing. A union-find over
        // the cells was 30% of the branch node on easy_small/4774. Not shipped:
        // growing by steps over rows and columns in turn, so that each key is
        // read once (hard/30532 -4.0% instructions, hard/3867 +1.0%,
        // easy_medium/12130 +2.2%).
        const std::uint64_t* zero_rows = trail.row_bucket.data();  // bucket 0: rows without unknowns
        const int row_words = trail.row_words;
        std::uint64_t rows_left[kMaxFastCells / 64 + 1];  // H <= kMaxFastCells in fast mode; wider grids fall back below
        static thread_local std::vector<std::uint64_t> rows_left_v;
        std::uint64_t* left = rows_left;
        if (row_words > static_cast<int>(sizeof rows_left / sizeof rows_left[0])) {
            rows_left_v.resize(static_cast<std::size_t>(row_words));
            left = rows_left_v.data();
        }
        for (int wd = 0; wd < row_words; ++wd) {
            const int lo = 64 * wd;
            std::uint64_t valid = (H - lo >= 64) ? ~0ULL : ((1ULL << (H - lo)) - 1);
            left[wd] = valid & ~zero_rows[wd];
        }
        if (region) {
            for (int wd = 0; wd < row_words; ++wd) left[wd] &= state.region_bits[static_cast<std::size_t>(wd)];
        }
        if (state.part) {
            for (int r = 0; r < H; ++r) {
                std::uint64_t open = 0;
                for (int w = 0; w < kw; ++w) open |= rk[r * kw + w] & kUnknownBits;
                if (open == 0) left[r >> 6] &= ~(1ULL << (r & 63));
            }
        }
        // Component i's rows as a bitset at comp_rows[i * row_words ..].
        int roots = 0;
        static thread_local std::vector<std::uint64_t> comp_rows;
        comp_rows.clear();
        std::uint64_t col_mask[kMaxFastCells / 32];
        static thread_local std::vector<std::uint64_t> col_mask_v;
        std::uint64_t* cm = col_mask;
        if (kw > static_cast<int>(sizeof col_mask / sizeof col_mask[0])) {
            col_mask_v.resize(static_cast<std::size_t>(kw));
            cm = col_mask_v.data();
        }
        for (;;) {
            int wd0 = 0;
            while (wd0 < row_words && left[wd0] == 0) ++wd0;
            if (wd0 == row_words) break;
            const int r0 = 64 * wd0 + __builtin_ctzll(left[wd0]);
            left[wd0] &= left[wd0] - 1;
            // Word by word: a resize clears them through memset, whose masked
            // store the first read here waited on (14% of medium/38332's
            // cycles).
            for (int wd = 0; wd < row_words; ++wd) comp_rows.push_back(wd == wd0 ? 1ULL << (r0 & 63) : 0);
            std::uint64_t* comp = comp_rows.data() + static_cast<std::size_t>(roots) * row_words;
            ++roots;
            bool grew = true;
            if (kw == 1) {
                // Unrolled by key word count, as the masks then stay in
                // registers: the loops below cost easy_medium/12130 a third of
                // the closure and hard/30532 8% of its instructions.
                std::uint64_t cm0 = rk[r0] & kUnknownBits;
                while (grew) {
                    grew = false;
                    for (int wd = wd0; wd < row_words; ++wd) {
                        std::uint64_t m = left[wd];
                        while (m != 0) {
                            const int r = 64 * wd + __builtin_ctzll(m);
                            m &= m - 1;
                            const std::uint64_t k0 = rk[r];
                            if ((k0 & cm0) == 0) continue;
                            cm0 |= k0 & kUnknownBits;
                            left[wd] &= ~(1ULL << (r & 63));
                            comp[wd] |= 1ULL << (r & 63);
                            grew = true;
                        }
                    }
                }
                cm[0] = cm0;
            } else if (kw == 2) {
                std::uint64_t cm0 = rk[r0 * 2] & kUnknownBits;
                std::uint64_t cm1 = rk[r0 * 2 + 1] & kUnknownBits;
                while (grew) {
                    grew = false;
                    for (int wd = wd0; wd < row_words; ++wd) {
                        std::uint64_t m = left[wd];
                        while (m != 0) {
                            const int r = 64 * wd + __builtin_ctzll(m);
                            m &= m - 1;
                            const std::uint64_t k0 = rk[r * 2];
                            const std::uint64_t k1 = rk[r * 2 + 1];
                            if (((k0 & cm0) | (k1 & cm1)) == 0) continue;
                            cm0 |= k0 & kUnknownBits;
                            cm1 |= k1 & kUnknownBits;
                            left[wd] &= ~(1ULL << (r & 63));
                            comp[wd] |= 1ULL << (r & 63);
                            grew = true;
                        }
                    }
                }
                cm[0] = cm0; cm[1] = cm1;
            } else if (kw == 3) {
                std::uint64_t cm0 = rk[r0 * 3] & kUnknownBits;
                std::uint64_t cm1 = rk[r0 * 3 + 1] & kUnknownBits;
                std::uint64_t cm2 = rk[r0 * 3 + 2] & kUnknownBits;
                while (grew) {
                    grew = false;
                    for (int wd = wd0; wd < row_words; ++wd) {
                        std::uint64_t m = left[wd];
                        while (m != 0) {
                            const int r = 64 * wd + __builtin_ctzll(m);
                            m &= m - 1;
                            const std::uint64_t k0 = rk[r * 3];
                            const std::uint64_t k1 = rk[r * 3 + 1];
                            const std::uint64_t k2 = rk[r * 3 + 2];
                            if (((k0 & cm0) | (k1 & cm1) | (k2 & cm2)) == 0) continue;
                            cm0 |= k0 & kUnknownBits;
                            cm1 |= k1 & kUnknownBits;
                            cm2 |= k2 & kUnknownBits;
                            left[wd] &= ~(1ULL << (r & 63));
                            comp[wd] |= 1ULL << (r & 63);
                            grew = true;
                        }
                    }
                }
                cm[0] = cm0; cm[1] = cm1; cm[2] = cm2;
            } else {
            for (int w = 0; w < kw; ++w) cm[w] = rk[r0 * kw + w] & kUnknownBits;
            while (grew) {
                grew = false;
                for (int wd = wd0; wd < row_words; ++wd) {
                    std::uint64_t m = left[wd];
                    while (m != 0) {
                        const int r = 64 * wd + __builtin_ctzll(m);
                        m &= m - 1;
                        const std::uint64_t* k = rk + static_cast<std::size_t>(r) * kw;
                        std::uint64_t hit = 0;
                        for (int w = 0; w < kw; ++w) hit |= k[w] & cm[w];
                        if (hit == 0) continue;
                        for (int w = 0; w < kw; ++w) cm[w] |= k[w] & kUnknownBits;
                        left[wd] &= ~(1ULL << (r & 63));
                        comp[wd] |= 1ULL << (r & 63);
                        grew = true;
                    }
                }
            }
            }
        }
        // Nor do parts of it that only share lines need each other.
        // Instructions over eight sampling seeds: hard/3867 11.5G to 7.2G,
        // easy_large/29433 24G to 1.0G (the smallest part first: 7.8G and
        // 1.2G). In regions down to 60 cells five more puzzles have parts, all
        // of few nodes. Looked for once probes settle nothing more, as most
        // boards are solved by them, which restart the node with each pass.
        std::vector<RegionPart> parts = std::exchange(state.parts, {});
        on_trial = !state.skip_probing && state.sweep_dir < 0 && state.branch_depth > 0 && n_unknown > g_sweep_below && n_unknown <= g_trial_below
            && state.useful_work() >= std::max(kTrialStart, state.trial_spent);
        if (!parts.empty()) {
            roots = static_cast<int>(parts.size());
            comp_rows.assign(static_cast<std::size_t>(roots) * row_words, 0);
            for (int i = 0; i < roots; ++i)
                for (int r = 0; r < H; ++r)
                    if (parts[static_cast<std::size_t>(i)].cells[0][r].any()) comp_rows[static_cast<std::size_t>(i * row_words + (r >> 6))] |= 1ULL << (r & 63);
        }
        if (g_debug_stats && !state.used_backtrack && !region) {
            std::fprintf(stderr, "cache-stats: regions at first branch=%d, unknown cells per region:", roots);
            for (int i = 0; i < roots; ++i) {
                int cells = 0;
                const std::uint64_t* comp = comp_rows.data() + static_cast<std::size_t>(i) * row_words;
                for (int r = 0; r < H; ++r) if ((comp[r >> 6] >> (r & 63)) & 1) cells += uir[r];
                std::fprintf(stderr, " %d", cells);
            }
            std::fprintf(stderr, "\n");
        }
        if (at_root) {
            // Its regions take their keys from its lines.
            if (roots > 1) take_key();
            keys_clean = roots > 1;
            cache_this_node = false;
            key_mark = state.key_undo.size();
            gk_at_mark = state.grid_key;
            rgk_at_mark = state.region_key;
        }
        if (cache_this_node) {
            ++state.state_lookups;
            if (g_debug_stats) ++g_stat_sc_lookups[nb];
            const StateTable::Slot* const hit = state.state_cache.find_any(state_key);
            if (hit) {
                ++state.state_hits;
                const std::uint64_t saved = StateTable::decode_work(StateTable::work(hit));
                state.state_cache.used(hit);
                state.sc_saved[nb] += saved;
                if (g_debug_stats) { ++g_stat_sc_hits[nb]; g_stat_sc_saved[nb] += saved; }
            }
            if (++state.sc_lookups[nb] == SolveState::kScWindow) {
                if (static_cast<double>(state.sc_saved[nb]) < state.sc_yield * static_cast<double>(SolveState::kScWindow)) {
                    state.sc_off[nb] = true;
                    if (g_debug_stats) ++g_stat_sc_gated[nb];
                }
                state.sc_lookups[nb] = 0;
                state.sc_saved[nb] = 0;
            }
            if (hit && !g_state_cache_probe_only) {
                state.result = state.state_cache.count(hit);
                return true;
            }
        }
        if (roots > 1) {
            ++state.regions_split;
            // Each region's search sums its leaves to this node's whole share
            // of the search space, so the share is restored once when the split
            // completes.
            const double mass_at_split = g_explored_mass;
            std::vector<char> saved_region = state.region_row;
            std::vector<std::uint64_t> saved_region_bits = state.region_bits;
            const std::vector<char> saved_region_col = state.region_col;
            const StateTable::Key saved_region_key = state.region_key;
            const RegionPart* const saved_part = state.part;
            const std::vector<std::uint64_t> comps(comp_rows.begin(), comp_rows.end());
            const double scale_at_split = g_mass_scale;
            g_mass_scale = scale_at_split / static_cast<double>(roots);
            u128 total = 1;
            for (int region_index = 0; region_index < roots; ++region_index) {
                const char region_char = static_cast<char>('a' + (region_index & 15));
                // A region seen before (it is the same under both branch
                // values) is a state-cache hit at its search's first node.
                const std::uint64_t* comp = comps.data() + static_cast<std::size_t>(region_index) * row_words;
                state.region_row.assign(static_cast<std::size_t>(H), 0);
                for (int r = 0; r < H; ++r) state.region_row[static_cast<std::size_t>(r)] = static_cast<char>((comp[r >> 6] >> (r & 63)) & 1);
                state.region_bits.assign(comp, comp + row_words);
                // The region's key and columns (SolveState::region_key), from
                // the lines' current values, which the search's first node
                // starts its deltas from.
                {
                    const StateTable::Key* rh = state.row_hash.data();
                    const StateTable::Key* ch = state.col_hash.data();
                    std::vector<std::uint64_t> own;
                    if (!parts.empty()) {
                        state.part = &parts[static_cast<std::size_t>(region_index)];
                        own = rows_of(*state.part, pic);
                    }
                    const std::uint64_t* rkw = parts.empty() ? rk : own.data();
                    static thread_local std::vector<std::uint64_t> col_mask;
                    col_mask.assign(static_cast<std::size_t>(kw), 0);
                    std::uint64_t ka = 0, kb = 0;
                    for (int wd = 0; wd < row_words; ++wd) {
                        std::uint64_t m = comp[wd];
                        while (m != 0) {
                            const int r = 64 * wd + __builtin_ctzll(m);
                            m &= m - 1;
                            ka += rh[r].a; kb += rh[r].b;
                            for (int w = 0; w < kw; ++w) col_mask[static_cast<std::size_t>(w)] |= rkw[static_cast<std::size_t>(r) * kw + w] & kUnknownBits;
                        }
                    }
                    state.region_col.assign(static_cast<std::size_t>(W), 0);
                    for (int w = 0; w < kw; ++w) {
                        std::uint64_t m = col_mask[static_cast<std::size_t>(w)];
                        while (m != 0) {
                            const int c = 32 * w + (__builtin_ctzll(m) >> 1);
                            m &= m - 1;
                            ka += ch[c].a; kb += ch[c].b;
                            state.region_col[static_cast<std::size_t>(c)] = 1;
                        }
                    }
                    state.region_key = StateTable::Key{ka, kb};
                }
                ++state.region_calls;
                const std::size_t mark = trail.changed_cell_indices.size();
                const int saved_unknown_count = pic.unknown_count;
                state.path_push(region_char);
                if (!solve_backtrack(mapped_rows, mapped_cols, pic, state, on_solution, trail)) return false;
                state.path_pop();
                total *= state.result;
                revert_branch(pic, trail, mark, saved_unknown_count);
                restore_keys();
                if (total == 0) break;
            }
            state.region_row = saved_region;
            state.region_bits = saved_region_bits;
            state.region_col = saved_region_col;
            state.region_key = saved_region_key;
            state.part = saved_part;
            state.result = total;
            g_mass_scale = scale_at_split;
            g_explored_mass = mass_at_split + half_pow(static_cast<std::uint64_t>(state.branch_depth)) * scale_at_split;
            if (cache_this_node) {
                if (state.state_cache.insert_any(state_key, total, state.branch_nodes - nodes_at_entry)) ++state.state_evictions;
            }
            return true;
        }
        if (state.skip_probing || state.on_trial || (n_unknown <= g_sweep_below && state.branch_depth > 0)) {
            bool given_up = false;
            if (state.sweep_dir < 0) {
                const bool go_on = race_sweeps(mapped_rows, mapped_cols, pic, state, on_solution, trail, false, given_up);
                if (!given_up) return go_on;
                state.result = 0;
            }
            if (!given_up) {
            // cm holds the columns of the one component.
            if (state.sweep_dir < 2) {
                const std::uint64_t* zr = trail.row_bucket.data();
                auto rows_at = [&](int wd) {
                    std::uint64_t m = ~zr[wd];
                    if (region) m &= state.region_bits[static_cast<std::size_t>(wd)];
                    else if (64 * wd + 64 > H) m &= (1ULL << (H - 64 * wd)) - 1;
                    return m;
                };
                if (state.sweep_dir == 0) {
                    int wd = 0;
                    while (rows_at(wd) == 0) ++wd;
                    best_row = 64 * wd + __builtin_ctzll(rows_at(wd));
                } else {
                    int wd = row_words - 1;
                    while (rows_at(wd) == 0) --wd;
                    best_row = 64 * wd + 63 - __builtin_clzll(rows_at(wd));
                }
                const std::uint64_t* k = rk + static_cast<std::size_t>(best_row) * kw;
                int w = 0;
                while ((k[w] & kUnknownBits) == 0) ++w;
                best_col = 32 * w + (__builtin_ctzll(k[w] & kUnknownBits) >> 1);
            } else {
                if (state.sweep_dir == 2) {
                    int w = 0;
                    while (cm[w] == 0) ++w;
                    best_col = 32 * w + (__builtin_ctzll(cm[w]) >> 1);
                } else {
                    int w = kw - 1;
                    while (cm[w] == 0) --w;
                    best_col = 32 * w + ((63 - __builtin_clzll(cm[w])) >> 1);
                }
                const std::uint64_t* k = pic.col_keys.data() + static_cast<std::size_t>(best_col) * kw;
                int w = 0;
                while ((k[w] & kUnknownBits) == 0) ++w;
                best_row = 32 * w + (__builtin_ctzll(k[w] & kUnknownBits) >> 1);
            }
            sweeping = true;
            }
        }
    }


    // Neighbour score: the known orthogonal neighbours, those out of bounds
    // included. From the packed row keys: for the unknown cell at odd bit `bit`
    // of row r's word w, up and down are the same bit of the rows above and
    // below, left and right the bits two below and above, carried in at the
    // word edges.
    struct NeighborMasks { std::uint64_t up, dn, lf, rt; };
    auto neighbor_masks = [&](int r, int w) -> NeighborMasks {
        const std::uint64_t* row = rk + static_cast<std::size_t>(r) * kw;
        const std::uint64_t m = row[w] & kUnknownBits;
        const std::uint64_t prev = w > 0 ? row[w - 1] & kUnknownBits : 0;
        const std::uint64_t next = w + 1 < kw ? row[w + 1] & kUnknownBits : 0;
        NeighborMasks nm;
        nm.up = r > 0 ? rk[static_cast<std::size_t>(r - 1) * kw + w] & kUnknownBits : 0;
        nm.dn = r + 1 < H ? rk[static_cast<std::size_t>(r + 1) * kw + w] & kUnknownBits : 0;
        nm.lf = (m << 2) | (prev >> 62);
        nm.rt = (m >> 2) | (next << 62);
        return nm;
    };
    auto neighbor_score = [](const NeighborMasks& nm, int bit) -> int {
        return 4 - static_cast<int>(((nm.up >> bit) & 1) + ((nm.dn >> bit) & 1) +
                                    ((nm.lf >> bit) & 1) + ((nm.rt >> bit) & 1));
    };


    if (sweeping) {
        // The sweep chose the cell above.
    } else if (state.skip_probing || (g_small_noprobe > 0 && n_unknown <= g_small_noprobe && state.branch_depth > 0)) {
        // The row-major-first cell with the smallest (line constraint uir[r] +
        // uic[c], -neighbour score). A cell in a row with k unknowns has a
        // constraint >= k + min_uic, so rows are visited by increasing k from
        // the trail's buckets until that bound exceeds the best key.
        std::pair<int, int> best_key;
        bool have = false;
        int min_uic = 1;
        while (trail.col_hist[static_cast<std::size_t>(min_uic)] == 0) ++min_uic;
        const int words = trail.row_words;
        // cum[t] marks the columns with 1..t unknowns, in the row keys' layout:
        // a row with k unknowns can tie the best key only in a column with at
        // most best - k. For a large node alone, as a small one walks fewer
        // cells than the masks cost. Not shipped, +0.1 to +0.3% instructions:
        // accumulating the levels on demand; the maximum taken in the fill
        // pass; a word's neighbour masks built at the first cell that needs
        // them.
        static thread_local std::vector<std::uint64_t> cum;
        int max_uic = 0;
        if (n_unknown > 128) {
            for (int c = 0; c < W; ++c) if (uic[c] > max_uic) max_uic = uic[c];
            cum.assign(static_cast<std::size_t>(max_uic + 1) * kw, 0);
            for (int c = 0; c < W; ++c) {
                const int u = uic[c];
                if (u > 0) cum[static_cast<std::size_t>(u) * kw + (c >> 5)] |= 1ULL << (2 * (c & 31) + 1);
            }
            for (int t = 2; t <= max_uic; ++t)
                for (int w = 0; w < kw; ++w) cum[static_cast<std::size_t>(t) * kw + w] |= cum[static_cast<std::size_t>(t - 1) * kw + w];
        }
        for (int k = 1; k <= W; ++k) {
            if (have && k + min_uic > best_key.first) break;
            const std::uint64_t* bucket = trail.row_bucket.data() + static_cast<std::size_t>(k) * words;
            for (int wd = 0; wd < words; ++wd) {
                std::uint64_t rows = bucket[wd];
                while (rows != 0) {
                    const int r = 64 * wd + __builtin_ctzll(rows);
                    rows &= rows - 1;
                    // Per row: masking the bucket words by the region's bitset
                    // was +0.2% on hard/3867.
                    if (region && !region[r]) continue;
                    const int uir_r = uir[r];
                    const std::uint64_t* cmask = nullptr;
                    if (have && max_uic > 0) {
                        int t = best_key.first - uir_r;
                        if (t < 1) continue;  // no column can tie the best from this row
                        if (t > max_uic) t = max_uic;
                        cmask = cum.data() + static_cast<std::size_t>(t) * kw;
                    }
                    for (int w = 0; w < kw; ++w) {
                        std::uint64_t m = rk[r * kw + w] & kUnknownBits;
                        if (cmask) m &= cmask[w];
                        if (m == 0) continue;
                        const NeighborMasks nm = neighbor_masks(r, w);
                        while (m != 0) {
                            const int bit = __builtin_ctzll(m);
                            const int c = 32 * w + (bit >> 1);
                            m &= m - 1;
                            const int lc = uir_r + uic[c];
                            if (have && lc > best_key.first) continue;
                            const std::pair<int, int> key(lc, -neighbor_score(nm, bit));
                            if (!have || key < best_key || (key == best_key && r < best_row)) {
                                best_key = key;
                                best_row = r;
                                best_col = c;
                                have = true;
                            }
                        }
                    }
                }
            }
        }
        best_first_val = FULL;
    } else {
        // The same order as an int, enc = lc*5 + (4-nb), by a stable counting
        // sort; the cells in row-major order, as np.argwhere has them.
        static thread_local std::vector<std::pair<int, int>> unknown_coords;
        static thread_local std::vector<int> enc;
        unknown_coords.clear();
        enc.clear();
        unknown_coords.reserve(static_cast<std::size_t>(n_unknown));
        enc.reserve(static_cast<std::size_t>(n_unknown));
        int max_enc = 0;
        const std::uint64_t* enum_zero = trail.row_bucket.data();
        for (int wd = 0; wd < trail.row_words; ++wd) {
            std::uint64_t rows = (region ? state.region_bits[static_cast<std::size_t>(wd)] : ~0ULL) & ~enum_zero[wd];
            if (64 * wd + 64 > H) rows &= (1ULL << (H - 64 * wd)) - 1;
            while (rows != 0) {
            const int r = 64 * wd + __builtin_ctzll(rows);
            rows &= rows - 1;
            for (int w = 0; w < kw; ++w) {
                std::uint64_t m = rk[r * kw + w] & kUnknownBits;
                if (m == 0) continue;
                const NeighborMasks nm = neighbor_masks(r, w);
                while (m != 0) {
                    const int bit = __builtin_ctzll(m);
                    const int c = 32 * w + (bit >> 1);
                    m &= m - 1;
                    unknown_coords.emplace_back(r, c);
                    int lc = uir[r] + uic[c];
                    int e = lc * 5 + (4 - neighbor_score(nm, bit));
                    enc.push_back(e);
                    if (e > max_enc) max_enc = e;
                }
            }
            }
        }

        const std::size_t nu = static_cast<std::size_t>(n_unknown);
        static thread_local std::vector<int> order;
        static thread_local std::vector<int> bucket;
        order.resize(nu);
        bucket.assign(static_cast<std::size_t>(max_enc) + 2, 0);
        for (std::size_t i = 0; i < nu; ++i) bucket[enc[i] + 1]++;
        for (int k = 1; k <= max_enc + 1; ++k) bucket[k] += bucket[k - 1];
        for (std::size_t i = 0; i < nu; ++i) order[bucket[enc[i]]++] = static_cast<int>(i);

        int best_pixels = -1;
        int best_other = INT_MAX;          // the larger probe fill of the best cell
        int best_lo = -1;                  // the smaller one (NONOGRAM_ANYTIME_TB experiment)
        double best_score = -HUGE_VAL;     // with balance_k or proves_dead() only
        const bool proves_dead = state.proves_dead();
        bool have_best = false;
        // Forced cells are committed in place; the node restarts once, at the
        // end of a pass that committed any.
        bool committed = false;
        const std::int8_t* pxs = pic.pixels.data();
        if (g_debug_impl) { g_impl_rec.clear(); g_impl_off.clear(); }

        // See ProbeBounds. NONOGRAM_BRANCH_K's score needs both real fills and
        // NONOGRAM_ANYTIME_TB reads the loser's fill on a tie.
        static thread_local ProbeBounds bounds;
        const bool skip_ok = !g_no_probe_skip && state.balance_k <= 0.0 && g_anytime_tb == 0;
        // probe_cell serves the lines the engine does not take and the stats
        // build's experiments that read its trail.
        const bool engine = g_fast_mode && !g_memo_enabled && !g_debug_impl;
        if (engine) {
            if (!state.sweeper) make_sweeper(state, pic.key_words, mapped_rows, mapped_cols);
            state.probe_work += 2 * order.size();
            if (state.sweeper->load_probes(pic, state.branch_depth, grown)) {
                const Pass pass = probe_board(mapped_rows, mapped_cols, pic, state, trail, unknown_coords, order, skip_ok);
                if (pass == Pass::kDead) return true;
                if (pass == Pass::kSettled) {
                    state.grown = !pic.is_solved();
                    return solve_real(mapped_rows, mapped_cols, pic, state, on_solution, trail);
                }
            }
        } else {
            bounds.reset(H, W);
        }

        for (std::size_t oi = 0; oi < order.size(); ++oi) {
            const int idx = order[oi];
            int row = unknown_coords[idx].first;
            int col = unknown_coords[idx].second;
            if (g_memo_enabled && oi + 4 < order.size()) {
                const auto& nx = unknown_coords[static_cast<std::size_t>(order[oi + 4])];
                __builtin_prefetch(&g_memo[static_cast<std::size_t>(nx.first) * W + nx.second]);
            }
            if (pxs[row * W + col] != UNKNOWN) continue;  // settled by an earlier commit this pass
            // A value is skipped only when a bound proves it consistent, so the
            // tests below see what full probes would show. A contradicting FULL
            // never lets EMPTY be assumed consistent: that would mark a
            // contradiction on a node that is merely dead.
            ProbeResult full_res, empty_res;
            if (engine) {
                const SweeperBase::Fills fills = state.sweeper->probed(row, col);
                full_res = ProbeResult{fills.full >= 0, fills.full};
                empty_res = ProbeResult{fills.empty >= 0, fills.empty};
            } else {
            bounds.note_below = skip_ok ? best_pixels : INT_MIN;
            const int bound_full = skip_ok ? bounds.bound(row, col, FULL) : INT_MAX;
            if (bound_full < best_pixels) {
                if (g_debug_stats) ++g_stat_probe_skips;
                full_res = ProbeResult{true, bound_full};
            } else {
                full_res = probe_cell(row, col, FULL, mapped_rows, mapped_cols, pic, &bounds);
            }
            const int bound_empty = skip_ok ? bounds.bound(row, col, EMPTY) : INT_MAX;
            if (bound_empty < best_pixels) {
                if (g_debug_stats) ++g_stat_probe_skips;
                empty_res = ProbeResult{true, bound_empty};
            } else {
                empty_res = probe_cell(row, col, EMPTY, mapped_rows, mapped_cols, pic, &bounds);
            }
            }

            if (!engine) state.record_probe((!full_res.ok) || (!empty_res.ok));

            if (!full_res.ok && !empty_res.ok) {
                return true; // dead branch
            }

            if (full_res.ok != empty_res.ok) {
                state.mark_contradiction();
                const std::int8_t forced = full_res.ok ? FULL : EMPTY;
                // On the trail, so that a parent can revert it.
                if (g_memo_enabled) memo_next_gen();
                pic.set_known(row, col, forced);
                trail.changed_cell_indices.push_back(trail_pack(row, col));
                stamp_cell(row, col);
                pic.mark_row_dirty(row);
                pic.mark_col_dirty(col);
                if (!propagate(mapped_rows, mapped_cols, pic, trail)) return true;  // dead branch
                if (pic.is_solved()) {
                    return solve_real(mapped_rows, mapped_cols, pic, state, on_solution, trail);
                }
                // The board grew: earlier bounds no longer hold.
                bounds.invalidate();
                committed = true;
                continue;
            }

            // The search is exhaustive, so what matters is the size of BOTH
            // subtrees: a cell scores by the smaller of its two propagations.
            // Against the larger one: 9-Dom (webpbn 8098) 116k -> 5.3k nodes,
            // extreme/6574 102k -> 2.5k, the corpus -63%. Sum, product and Wu
            // et al.'s Min-logd were all worse. Ties go to the cell whose OTHER
            // probe fills the least: 9-Dom 5,340 -> 3,232 nodes, 6574 2,508 ->
            // 154, easy_large/5281 6,776 -> 1,375, no corpus puzzle worse by
            // more than 7; to the most, 8,114 and 10,305. Not shipped: a score
            // that falls with the distance from the cell settled last
            // (easy_large/27174 -19% instructions at best, medium/18297 ten
            // times as many); the best of the cells probed when half or a third
            // of them in ProbeOrder settled nothing, or of those and the 8 or
            // 32 best of the parent (instructions from half to five times, no
            // setting better overall). Anytime mode wants solutions per second,
            // and the greedy max (deepest dive first) delivers them 11% faster
            // on pikachu.
            const int f = full_res.pixels_filled, e = empty_res.pixels_filled;
            const int lo = std::min(f, e), hi = std::max(f, e);
            bool better;
            const bool max_order = state.keep_probing || g_branch_max;
            if (max_order) {
                better = hi > best_pixels;
                if (g_anytime_tb == 1) better = better || (hi == best_pixels && lo > best_lo);
                if (g_anytime_tb == 2) better = better || (hi == best_pixels && lo < best_lo);
            } else if (state.balance_k > 0.0 || proves_dead) {
                const double sc = state.balance_k > 0.0 ? state.balance_k * lo - hi : lo > best_score ? dead_score(lo, hi) : lo;
                better = sc > best_score;
                if (better) best_score = sc;
            } else {
                better = lo > best_pixels || (lo == best_pixels && hi < best_other);
            }
            if (better) {
                best_pixels = max_order ? hi : lo;
                best_other = hi;
                best_lo = lo;
                best_row = row;
                best_col = col;
                best_first_val = ((f >= e) != g_first_val_low) ? FULL : EMPTY;
                have_best = true;
                if (g_early_solve && state.keep_probing && hi == H * W) break;
            }
        }

        if (committed) {
            // Forcedness is monotone in the board, so this reaches the closure
            // that a restart per forced cell would, and the final pass commits
            // nothing: every score the branch choice sees is fresh (9-Dom: 4.0M
            // probes instead of 6.0M for the same nodes).
            state.grown = true;
            return solve_real(mapped_rows, mapped_cols, pic, state, on_solution, trail);
        }
        if (!have_best) {
            return true;
        }
        if (splits_lines && engine && n_unknown > g_sweep_below) {
            state.parts = state.sweeper->parts(pic);
            if (!state.parts.empty()) return solve_backtrack(mapped_rows, mapped_cols, pic, state, on_solution, trail);
        }
        // A branch would leave two regions that are no longer their own mirror image, and
        // LayerCount takes half the fillings for one that is. Instructions: medium/38309
        // 84G to 39G, easy_medium/12130 and trivial/35648 half, easy_medium/8424 -9%.
        if (splits_lines && engine && state.branch_depth == 0 && n_unknown <= g_sweep_below && mirrored(state, pic, mapped_rows, mapped_cols)) {
            state.mark_backtrack();
            bool given_up = false;
            const bool go_on = race_sweeps(mapped_rows, mapped_cols, pic, state, on_solution, trail, false, given_up);
            if (!given_up) return go_on;
            state.result = 0;
        }
        if (on_trial) {
            const double known = H * W - pic.unknown_count;
            const bool dead = state.trial_nodes[0] > state.trial_nodes[1];
            if (!dead || std::exp2((known - best_pixels) / kTrialHalves) + std::exp2((known - best_other) / kTrialHalves) >= 1) {
                bool given_up = false;
                const bool go_on = race_sweeps(mapped_rows, mapped_cols, pic, state, on_solution, trail, true, given_up);
                if (!given_up) return go_on;
                state.result = 0;
            }
        }
        if (g_debug_impl) {
            static thread_local std::vector<std::pair<int, std::int8_t>> forced;
            ++g_stat_impl_nodes;
            const bool alive = impl_analyze(pic, unknown_coords, forced);
            if (!alive) ++g_stat_impl_dead;
            if (!forced.empty()) { ++g_stat_impl_nodes_forced; g_stat_impl_forced += forced.size(); }
            if (g_debug_impl >= 2) {
                if (!alive) return true;
                if (!forced.empty()) {
                    state.mark_contradiction();
                    for (auto& fc : forced) {
                        const int r = trail_row(fc.first), c = trail_col(fc.first);
                        if (pxs[r * W + c] != UNKNOWN) {
                            if (pxs[r * W + c] != fc.second) return true;  // dead
                            continue;
                        }
                        if (g_memo_enabled) memo_next_gen();
                        pic.set_known(r, c, fc.second);
                        trail.changed_cell_indices.push_back(fc.first);
                        stamp_cell(r, c);
                        pic.mark_row_dirty(r);
                        pic.mark_col_dirty(c);
                        if (!propagate(mapped_rows, mapped_cols, pic, trail)) return true;
                    }
                    return solve_real(mapped_rows, mapped_cols, pic, state, on_solution, trail);
                }
            }
        }
    }

    if (g_debug_stats && !state.used_backtrack) {
        // Search area at the first branch: unknown cells, and log2 of the
        // product of the placements consistent with each line, over rows and
        // over columns; the smaller bounds the grids the search can visit.
        double lr = 0.0, lc = 0.0;
        for (int r = 0; r < H; ++r) lr += std::log2(count_line_completions(pic.pixels.data() + static_cast<std::size_t>(r) * W, 1, W, (*g_row_clues)[r]));
        std::vector<std::int8_t> col(static_cast<std::size_t>(H));
        for (int c = 0; c < W; ++c) {
            for (int r = 0; r < H; ++r) col[r] = pic.pixels[static_cast<std::size_t>(r) * W + c];
            lc += std::log2(count_line_completions(col.data(), 1, H, (*g_col_clues)[c]));
        }
        std::fprintf(stderr, "cache-stats: search-area=%d of %d cells; log2 placements rows=%.1f cols=%.1f min=%.1f\n",
                     pic.unknown_count, H * W, lr, lc, std::min(lr, lc));
    }
    state.mark_backtrack();
    if (g_debug_stats) ++g_stat_nodes;
    const std::uint64_t nodes_before = g_stat_all_nodes;
    if ((++state.branch_nodes & 0xFFFF) == 0 && g_progress_interval > 0.0) maybe_print_progress();
    const int sols_before = state.solutions_found;
    const bool latched_here = state.skip_probing;
    if (g_debug_stats) ++g_stat_all_nodes;

    const int row = best_row;
    const int col = best_col;
    const std::int8_t first_val = best_first_val;
    const std::int8_t second_val = (first_val == FULL) ? EMPTY : FULL;

    // On a stop signal nothing is reverted: the caller is aborting and pic is
    // no longer read.
    u128 subtree_total = 0;
    for (int branch = 0; branch < 2; ++branch) {
        const std::int8_t val = (branch == 0) ? first_val : second_val;

        const std::size_t mark = trail.changed_cell_indices.size();
        const int saved_unknown_count = pic.unknown_count;

        if (g_memo_enabled) memo_next_gen();
        pic.set_known(row, col, val);
        trail.changed_cell_indices.push_back(trail_pack(row, col));
        stamp_cell(row, col);
        pic.mark_row_dirty(row);
        pic.mark_col_dirty(col);
        state.settled_row = row;
        state.settled_col = col;

        const double mass_before = g_explored_mass;
        ++state.branch_depth;
        state.path_push(branch == 0 ? '0' : '1');
        const bool go_on = solve_real(mapped_rows, mapped_cols, pic, state, on_solution, trail);
        state.path_pop();
        --state.branch_depth;
        if (!go_on) {
            return false;
        }
        subtree_total += state.result;
        if (state.count_mode) ++state.children[state.result != 0];
        g_counted_so_far += state.result;  // a finished child; taken back when this node returns its own total
        // A child that branched has accounted for its own subtree; only a leaf
        // child is added here.
        if (g_explored_mass == mass_before) g_explored_mass += half_pow(static_cast<std::uint64_t>(state.branch_depth) + 1) * g_mass_scale;
        // The insert below touches the key's two windows, evicted from the
        // caches by the subtree.
        if (branch == 1 && cache_this_node) state.state_cache.prefetch(state_key);
        revert_branch(pic, trail, mark, saved_unknown_count);
        restore_keys();
    }
    state.result = subtree_total;
    g_counted_so_far -= subtree_total;  // the parent adds it back as one finished child
    if (cache_this_node) {
        if (state.state_cache.insert_any(state_key, subtree_total, state.branch_nodes - nodes_at_entry)) ++state.state_evictions;
    }

    if (latched_here) {
        // In count mode by the subtree's count: the solution counter misses
        // region leaves and state-cache hits.
        const bool dead = state.count_mode ? subtree_total == 0 : state.solutions_found == sols_before;
        state.note_latched_subtree(dead);
        if (g_debug_stats) {
            const std::uint64_t n = g_stat_all_nodes - nodes_before;
            int b = 0; while ((n >> (b + 1)) != 0 && b < 39) ++b;
            if (dead) ++g_stat_dead_hist[b]; else ++g_stat_live_hist[b];
        }
    }
    return true;
}


bool solve_real(const std::vector<const LineSpec*>& mapped_rows,
                const std::vector<const LineSpec*>& mapped_cols,
                Picture& pic,
                SolveState& state,
                const OnSolution& on_solution,
                Trail& trail) {
    // Before is_solved(), so that an invalid completing assignment is rejected.
    if (!propagate(mapped_rows, mapped_cols, pic, trail)) {
        state.result = 0;
        return true;
    }

    if (pic.is_solved()) {
        state.solution_found();
        state.result = 1;
        if (state.count_mode) {
            if (!g_first_solution_printed && g_progress_interval > 0.0) {
                g_first_solution_printed = true;
                std::printf("first solution after %.1fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - g_progress_start).count());
                std::fflush(stdout);
            }
            return true;
        }
        return on_solution(pic);
    }

    if (state.begin_search) std::exchange(state.begin_search, nullptr)();
    return solve_backtrack(mapped_rows, mapped_cols, pic, state, on_solution, trail);
}

// One Knuth dive: a random root-to-leaf path. Returns the product of its
// viable-branch counts if it reaches a full solution, 0.0 if it dead-ends. Mutates
// pic.
double estimate_dive(const std::vector<const LineSpec*>& mapped_rows,
                     const std::vector<const LineSpec*>& mapped_cols,
                     Picture& pic, Trail& trail, std::mt19937_64& rng) {
    const int H = pic.height();
    const int W = pic.width();
    double weight = 1.0;
    std::vector<int> ur(static_cast<std::size_t>(H)), uc(static_cast<std::size_t>(W));
    while (true) {
        if (!propagate(mapped_rows, mapped_cols, pic, trail)) return 0.0;
        if (pic.is_solved()) return weight;

        // The most constrained unknown cell (fewest unknowns in row+col).
        std::fill(ur.begin(), ur.end(), 0);
        std::fill(uc.begin(), uc.end(), 0);
        const std::int8_t* px = pic.pixels.data();
        for (int r = 0; r < H; ++r) {
            const std::int8_t* row = px + static_cast<std::size_t>(r) * W;
            for (int c = 0; c < W; ++c) if (row[c] == UNKNOWN) { ++ur[r]; ++uc[c]; }
        }
        int br = -1, bc = -1, bk = INT_MAX;
        for (int r = 0; r < H; ++r) {
            const std::int8_t* row = px + static_cast<std::size_t>(r) * W;
            for (int c = 0; c < W; ++c) {
                if (row[c] != UNKNOWN) continue;
                int k = ur[r] + uc[c];
                if (k < bk) { bk = k; br = r; bc = c; }
            }
        }
        if (br < 0) return weight;  // no unknowns (already solved-equivalent)

        ProbeResult pf = probe_cell(br, bc, FULL, mapped_rows, mapped_cols, pic, nullptr);
        ProbeResult pe = probe_cell(br, bc, EMPTY, mapped_rows, mapped_cols, pic, nullptr);
        const int nv = (pf.ok ? 1 : 0) + (pe.ok ? 1 : 0);
        if (nv == 0) return 0.0;
        std::int8_t val;
        if (nv == 2) { val = (rng() & 1ULL) ? FULL : EMPTY; weight *= 2.0; }
        else         { val = pf.ok ? FULL : EMPTY; }
        pic.set_pixel(br, bc, val);
        pic.mark_row_dirty(br);
        pic.mark_col_dirty(bc);
    }
}

} // anonymous namespace


namespace {
// One LineSpec per clue, as same-clue lines then share line-cache entries. Reserved
// to its upper bound, so that the addresses, which the cache keys hold, never move.
class SpecPool {
public:
    using Clues = std::vector<std::vector<int>>;
    SpecPool(const Clues& rows, const Clues& cols)
        : longest_(g_fast_mode ? static_cast<int>(std::max(rows.size(), cols.size())) : INT_MAX) {
        specs_.reserve(rows.size() + cols.size());
        seen_.reserve(rows.size() + cols.size());
        std::size_t room = 0;
        for (const Clues* clues : {&rows, &cols})
            for (const std::vector<int>& clue : *clues) room += BlockSpec::room(clue);
        room_.reset(new unsigned char[room]());
    }
    std::vector<const LineSpec*> map(const Clues& lines) {
        std::vector<const LineSpec*> specs;
        specs.reserve(lines.size());
        for (const std::vector<int>& clue : lines) specs.push_back(get(clue));
        return specs;
    }

private:
    // A scan over some hundred hashes costs less than a map's nodes.
    const LineSpec* get(const std::vector<int>& clue) {
        std::uint64_t h = clue.size();
        for (const int c : clue) h = (h ^ static_cast<std::uint64_t>(c)) * 0x9E3779B97F4A7C15ULL;
        for (std::size_t i = 0; i < seen_.size(); ++i)
            if (seen_[i].hash == h && *seen_[i].clue == clue) return &specs_[i];
        seen_.push_back(Seen{h, &clue});
        specs_.push_back(make_line_spec(clue, longest_, &room_[used_]));
        used_ += BlockSpec::room(clue);
        specs_.back().id = static_cast<int>(specs_.size()) - 1;
        return &specs_.back();
    }
    struct Seen { std::uint64_t hash; const std::vector<int>* clue; };
    int longest_;
    std::vector<LineSpec> specs_;
    std::vector<Seen> seen_;
    std::unique_ptr<unsigned char[]> room_;  // BlockSpec::room() of all clues, as an allocation for each takes longer than the rest of its spec
    std::size_t used_ = 0;
};
}  // namespace

bool solve(const std::vector<std::vector<int>>& rows,
           const std::vector<std::vector<int>>& cols,
           std::function<bool(const Picture&)> on_solution,
           Strategy* out_strategy,
           bool keep_probing,
           double balance_k,
           bool count_mode,
           std::string* out_count,
           int threads) {
    std::size_t budget = 1024ULL * 1024ULL * 1024ULL;  // 1 GB default
    const char* env = env_knob("LINE_CACHE_BUDGET_MB");
    if (env != nullptr) {
        try {
            budget = static_cast<std::size_t>(std::stoull(env)) * 1024ULL * 1024ULL;
        } catch (...) {}
    }
    const bool anytime = keep_probing || (env_knob("ANYTIME") != nullptr);
    reset_line_cache(static_cast<int>(rows.size()), static_cast<int>(cols.size()), budget, anytime);

    const int H = static_cast<int>(rows.size());
    const int W = static_cast<int>(cols.size());

    Picture pic(H, W);

    SpecPool spec_pool(rows, cols);
    const std::vector<const LineSpec*> mapped_rows = spec_pool.map(rows), mapped_cols = spec_pool.map(cols);
    set_line_tags(mapped_rows, mapped_cols);

    SolveState state;
    std::unique_ptr<Crew> crew;
    state.keep_probing = anytime;
    g_explored_mass = 0.0;
    g_row_clues = &rows;
    g_col_clues = &cols;
    // The stats build's NONOGRAM_BRANCH_K is the same switch, for
    // bench/nodes.py.
    state.balance_k = g_branch_k_set ? g_branch_k : balance_k;
    Trail trail;
    // For write_intersection, which appends unchecked (see CellTrail::append).
    trail.changed_cell_indices.reserve(static_cast<std::size_t>(H) * static_cast<std::size_t>(W));
    state.count_mode = count_mode;
    state.use_state_cache = count_mode && !g_no_state_cache && std::max(H, W) <= kMaxFastCells;
    // Nine in ten puzzles need no more than propagation, and take 5% fewer
    // cycles from start to end of the process without this, and 16% without the
    // line table. Not shipped: the heap's first pages faulted in at once
    // (level), and the program's code (+2%).
    state.begin_search = [&] {
        if (g_fast_mode) g_fast_cache.open();
        trail.row_unknown.assign(static_cast<std::size_t>(H), W);
        trail.col_unknown.assign(static_cast<std::size_t>(W), H);
        trail.counted = 0;
        trail.row_words = (H + 63) / 64;
        trail.row_bucket.assign(static_cast<std::size_t>(W + 1) * trail.row_words, 0);
        for (int r = 0; r < H; ++r)
            trail.row_bucket[static_cast<std::size_t>(W) * trail.row_words + (r >> 6)] |= 1ULL << (r & 63);
        trail.col_hist.assign(static_cast<std::size_t>(H + 1), 0);
        trail.col_hist[static_cast<std::size_t>(H)] = W;
        trail.buckets = !count_mode || g_sweep_below < g_small_noprobe;
        // Every branch settles a cell and every region split nests inside a
        // branch with fewer cells, so the path holds at most one character per
        // cell of each kind.
        state.path_buf.reset(new char[2 * static_cast<std::size_t>(H) * static_cast<std::size_t>(W) + 4]);
        state.path_len = 0;
        state.row_hash.assign(static_cast<std::size_t>(H), StateTable::Key{0, 0});  // read at every region split
        state.col_hash.assign(static_cast<std::size_t>(W), StateTable::Key{0, 0});
        if (state.use_state_cache) {
            std::size_t state_budget = 512ULL * 1024ULL * 1024ULL;
            if (const char* env = env_knob("STATE_CACHE_MB")) {
                try { state_budget = static_cast<std::size_t>(std::stoull(env)) * 1024ULL * 1024ULL; } catch (...) {}
            }
            if (threads > 1 && !g_debug_stats) crew = std::make_unique<Crew>(threads - 1, state, state_budget, mapped_rows, mapped_cols, pic.key_words);
            else state.state_cache.init(state_budget);
            state.row_seed.resize(static_cast<std::size_t>(H));
            state.col_seed.resize(static_cast<std::size_t>(W));
            g_key_memo_ready = false;
            for (int r = 0; r < H; ++r) state.row_seed[static_cast<std::size_t>(r)] = line_seed(static_cast<std::uint64_t>(r) | (1ULL << 40));
            for (int c = 0; c < W; ++c) state.col_seed[static_cast<std::size_t>(c)] = line_seed(static_cast<std::uint64_t>(c) | (1ULL << 41));
            state.grid_key = StateTable::Key{0, 0};
            state.key_undo.clear();
            state.sc_yield = g_state_cache_yield;
            // Every line starts flagged, so the first node computes them all.
            trail.track_hash = true;
            trail.row_hash_dirty.assign(static_cast<std::size_t>(H), 1);
            trail.col_hash_dirty.assign(static_cast<std::size_t>(W), 1);
            trail.dirty_rows.resize(static_cast<std::size_t>(H));
            trail.dirty_cols.resize(static_cast<std::size_t>(W));
            for (int r = 0; r < H; ++r) trail.dirty_rows[static_cast<std::size_t>(r)] = r;
            for (int c = 0; c < W; ++c) trail.dirty_cols[static_cast<std::size_t>(c)] = c;
        }
    };
#ifdef NONOGRAM_STATS
    g_memo_enabled = g_probe_memo && g_fast_mode && H + W <= 64 * kMemoWords;
#endif
    if (g_memo_enabled) {
        g_memo_H = H;
        g_memo_words = (H + W + 63) / 64;
        g_memo.assign(static_cast<std::size_t>(H) * W, ProbeMemoPair{});
        g_line_stamp.assign(static_cast<std::size_t>(H + W), 0u);
        g_gen = 1;
        trail.stamps = true;
    }
    const std::uint64_t solve_tsc0 = g_debug_stats ? __rdtsc() : 0;
    const bool whole = solve_real(mapped_rows, mapped_cols, pic, state, on_solution, trail);
    if (g_debug_stats && count_mode) {
        const double total = static_cast<double>(__rdtsc() - solve_tsc0);
        std::fprintf(stderr, "cache-stats: small-region subtrees: <=31 cells %.1f%% of cycles (%llu roots), <=15 cells %.1f%% (%llu roots)\n",
                     100.0 * static_cast<double>(g_stat_small31_cycles) / total, static_cast<unsigned long long>(g_stat_small31_roots),
                     100.0 * static_cast<double>(g_stat_small15_cycles) / total, static_cast<unsigned long long>(g_stat_small15_roots));
    }
    if (out_count != nullptr) {
        u128 v = state.result;
        std::string s;
        do { s.insert(s.begin(), static_cast<char>('0' + static_cast<int>(v % 10))); v /= 10; } while (v != 0);
        *out_count = s;
    }
    if (g_debug_stats && count_mode)
        std::fprintf(stderr, "cache-stats: trials=%llu won=%llu spent=%llu key-memo misses=%llu sweep roots=%llu raced=%llu region splits=%llu region searches=%llu\n",
                     static_cast<unsigned long long>(state.trials), static_cast<unsigned long long>(state.trials_won), static_cast<unsigned long long>(state.trial_spent),
                     static_cast<unsigned long long>(g_stat_key_memo_misses),
                     static_cast<unsigned long long>(g_stat_race_roots), static_cast<unsigned long long>(g_stat_race_ran), static_cast<unsigned long long>(state.regions_split), static_cast<unsigned long long>(state.region_calls));
    if (g_debug_stats && state.use_state_cache)
    {
        std::fprintf(stderr, "cache-stats: state lookups=%llu hits=%llu evictions=%llu entries=%zu of %zu slots\n",
                     static_cast<unsigned long long>(state.state_lookups), static_cast<unsigned long long>(state.state_hits),
                     static_cast<unsigned long long>(state.state_evictions), state.state_cache.size(), state.state_cache.slots());
        std::fprintf(stderr, "cache-stats: state cache by unknown cells (2^k..): lookups/hits/nodes-saved/times-gated");
        for (int k = 0; k < 24; ++k) {
            if (g_stat_sc_lookups[k] == 0) continue;
            std::fprintf(stderr, " %d:%llu/%llu/%llu/%llu", k, static_cast<unsigned long long>(g_stat_sc_lookups[k]),
                         static_cast<unsigned long long>(g_stat_sc_hits[k]), static_cast<unsigned long long>(g_stat_sc_saved[k]),
                         static_cast<unsigned long long>(g_stat_sc_gated[k]));
        }
        std::fprintf(stderr, "\n");
    }

    if (g_debug_stats) {
        std::fprintf(stderr, "cache-stats: lookups=%llu misses=%llu slot-steps=%llu probes=%llu\ncache-stats: deductions-per-entry histogram:",
                     static_cast<unsigned long long>(g_stat_lookups),
                     static_cast<unsigned long long>(g_stat_misses),
                     static_cast<unsigned long long>(g_stat_probe_steps),
                     static_cast<unsigned long long>(g_stat_probes));
        for (int i = 0; i <= kMaxFastCells; ++i) {
            if (g_stat_ded_hist[i]) std::fprintf(stderr, " %d:%llu", i, static_cast<unsigned long long>(g_stat_ded_hist[i]));
        }
        std::fprintf(stderr, "\ncache-stats: lookup outcomes unsat=%llu no-deductions=%llu deductions=%llu; probes ok=%llu; branch-nodes=%llu\ncache-stats: lookups-per-probe histogram:",
                     static_cast<unsigned long long>(g_stat_unsat), static_cast<unsigned long long>(g_stat_noded),
                     static_cast<unsigned long long>(g_stat_ded), static_cast<unsigned long long>(g_stat_probe_ok),
                     static_cast<unsigned long long>(g_stat_nodes));
        for (int i = 0; i < 64; ++i) {
            if (g_stat_probe_lookups_hist[i]) std::fprintf(stderr, " %d:%llu", i, static_cast<unsigned long long>(g_stat_probe_lookups_hist[i]));
        }
        std::fprintf(stderr, "\ncache-stats: probe-pairs=%llu with-contradiction=%llu probes-skipped=%llu\n",
                     static_cast<unsigned long long>(g_stat_probe_pairs), static_cast<unsigned long long>(g_stat_probe_hits),
                     static_cast<unsigned long long>(g_stat_probe_skips));
        std::fprintf(stderr, "cache-stats: solutions_found=%d skip_probing=%d\n", state.solutions_found, static_cast<int>(state.skip_probing));
        std::fprintf(stderr, "cache-stats: probe memo checked=%llu answered=%llu (NONOGRAM_PROBE_MEMO=1)\n",
                     static_cast<unsigned long long>(g_stat_memo_checked), static_cast<unsigned long long>(g_stat_memo_valid));
        std::fprintf(stderr, "cache-stats: latched subtrees dead[log2 size:count]:");
        for (int i = 0; i < 40; ++i) if (g_stat_dead_hist[i]) std::fprintf(stderr, " %d:%llu", i, static_cast<unsigned long long>(g_stat_dead_hist[i]));
        std::fprintf(stderr, "\ncache-stats: latched subtrees live[log2 size:count]:");
        for (int i = 0; i < 40; ++i) if (g_stat_live_hist[i]) std::fprintf(stderr, " %d:%llu", i, static_cast<unsigned long long>(g_stat_live_hist[i]));
        std::fprintf(stderr, "\n");
        if (g_debug_impl) std::fprintf(stderr, "impl-stats: nodes=%llu nodes-with-forced=%llu forced-cells=%llu dead=%llu edges=%llu\n",
            static_cast<unsigned long long>(g_stat_impl_nodes), static_cast<unsigned long long>(g_stat_impl_nodes_forced),
            static_cast<unsigned long long>(g_stat_impl_forced), static_cast<unsigned long long>(g_stat_impl_dead),
            static_cast<unsigned long long>(g_stat_impl_edges));
    }

    if (out_strategy != nullptr) {
        // As SolveState.get_strategy() in picture.py.
        if (state.used_backtrack) {
            *out_strategy = Strategy::BACKTRACK;
        } else if (state.used_contradiction) {
            *out_strategy = Strategy::CONTRA;
        } else {
            *out_strategy = Strategy::BASIC;
        }
    }
    return whole;
}

double explored_fraction() { return g_explored_mass; }
void set_progress_interval(double seconds) {
    g_progress_interval = seconds;
    g_progress_start = std::chrono::steady_clock::now();
    g_progress_next = g_progress_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds));
}
void request_stop() { g_stop_requested = 1; }
bool stop_requested() { return g_stop_requested != 0; }
const std::string& stop_position() { return g_stop_path; }
void print_count_progress(double elapsed) { print_progress_line(elapsed); }

double estimate_solutions(const std::vector<std::vector<int>>& rows,
                          const std::vector<std::vector<int>>& cols,
                          long n_dives,
                          unsigned long seed) {
    std::size_t budget = 1024ULL * 1024ULL * 1024ULL;
    const char* env = env_knob("LINE_CACHE_BUDGET_MB");
    if (env != nullptr) {
        try { budget = static_cast<std::size_t>(std::stoull(env)) * 1024ULL * 1024ULL; }
        catch (...) {}
    }
    reset_line_cache(static_cast<int>(rows.size()), static_cast<int>(cols.size()), budget, false);
    if (g_fast_mode) g_fast_cache.open();

    const int H = static_cast<int>(rows.size());
    const int W = static_cast<int>(cols.size());

    SpecPool spec_pool(rows, cols);
    const std::vector<const LineSpec*> mapped_rows = spec_pool.map(rows), mapped_cols = spec_pool.map(cols);
    set_line_tags(mapped_rows, mapped_cols);

    std::mt19937_64 rng(seed);
    double sum = 0.0;
    long hits = 0;
    double maxw = 0.0;
    const long asked = std::exchange(n_dives, 0);  // n_dives: made before a stop
    for (; n_dives < asked && !g_stop_requested; ++n_dives) {
        Picture pic(H, W);
        Trail trail;
        // For write_intersection, which appends unchecked (see
        // CellTrail::append).
        trail.changed_cell_indices.reserve(static_cast<std::size_t>(H) * static_cast<std::size_t>(W));
        double est = estimate_dive(mapped_rows, mapped_cols, pic, trail, rng);
        sum += est;
        if (est > 0.0) { ++hits; if (est > maxw) maxw = est; }
    }
    double mean = (n_dives > 0) ? sum / static_cast<double>(n_dives) : 0.0;
    std::fprintf(stderr,
                 "estimate: dives=%ld solution-hits=%ld (%.3f%%) max-dive-weight=%.3e\n",
                 n_dives, hits,
                 n_dives ? 100.0 * static_cast<double>(hits) / static_cast<double>(n_dives) : 0.0,
                 maxw);
    return mean;
}
