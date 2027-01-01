#include "search.hpp"

#include "env.hpp"
#include "lines.hpp"
#include "picture.hpp"
#include "probe_order.hpp"
#include "types.hpp"

// Vendored third-party hash map: ankerl::unordered_dense (MIT, v4.8.1).
// See cpp/external/ankerl/unordered_dense.h for license/copyright header.
// Used for the line-batch memoization cache in this file.
#include "external/ankerl/unordered_dense.h"

#include <fcntl.h>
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
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Memoization cache for solve_line_batch.
// Key = (line bytes, pointer to states vector). Pointer plays the role of
// Python's `id(clue)`: states vectors live in mapped_rows/mapped_cols owned by
// solve() for the lifetime of a single puzzle, so addresses are stable.
// Cleared at the entry of solve().
// ---------------------------------------------------------------------------

// Owning key, stored in the cache. line_bytes holds the line's cell bytes.
struct LineKey {
    std::string line_bytes;
    const LineSpec* states_ptr;

    bool operator==(const LineKey& o) const noexcept {
        return states_ptr == o.states_ptr && line_bytes == o.line_bytes;
    }
};

// Borrowed lookup key: a view over the current line buffer, so cache HITS need
// no std::string allocation. Heterogeneous (transparent) lookup matches it
// against stored owning LineKeys.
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

// Plain memoization map. The line cache only ever evicts on puzzles whose
// distinct-line working set exceeds the budget cap (rare, huge puzzles); the
// common case never fills it. So instead of an LRU (which stored every key
// twice and added a list-node indirection per hit), use a flat map directly:
// one key copy per miss, one fewer pointer chase per hit, smaller entries.
// Eviction for the OOM-safety case is a generational full clear at capacity.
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
        // Lazy reserve-ahead: only once a workload proves large (so small/medium
        // puzzles never pay the upfront allocation) reserve well ahead of need,
        // eliminating the repeated ankerl rehash-moves that dominate the insert
        // path on big enumerations. Enabled only in anytime mode so the default
        // path's timings (and over-reserve on medium enumerations) are untouched.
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

// Namespace-scope instance (not a function-local static): the hot path calls
// into it on every line solve and a function-local static costs an init-guard
// check per call.
LineCache g_legacy_cache;

// ---------------------------------------------------------------------------
// Fast line cache: lines of at most kMaxFastCells cells.
//
// Keyed on Picture's incrementally-maintained 2-bit packed line keys plus a
// 16-bit tag (spec id, row/col), so a lookup hashes key_words machine words
// instead of the line's bytes and never gathers a column. Open addressing
// with linear probing over fixed-size slots that hold the key, the tag and the
// deductions INLINE (one byte each: pos | val << 7), so a hit touches exactly
// one cache line. The previous map paid three to four dependent misses per
// lookup (bucket, value entry, heap key string, deductions vector).
//
// Slots are 32 bytes for keys of up to 2 words (lines <= 64 cells), 64 bytes
// beyond. On a deep enumeration the hot table is far larger than L3, so the
// slot size sets the working set: with 32-byte slots pikachu's ~1.8M-entry
// table is ~58 MB instead of ~115 MB. Measured on pikachu, 97% of entries
// carry <= 12 deductions, the inline room a 32-byte slot leaves for a 2-word
// key; the rest spill to an arena and pay one extra miss on a hit.
// The table is mapped with MADV_HUGEPAGE so lookups do not also miss the TLB.
//
// Slot layout (byte offsets, kw = key words, S = slot bytes):
//   [0, 8kw)        key words
//   [8kw, 8kw+2)    tag: bits 0-9 spec id * 2 + orientation, bits 10-15 a
//                   hash fingerprint, stored complemented so that a zero
//                   word marks a free slot and a fresh zero-filled table
//                   needs no clearing pass (a tag of 0xFFFF, id 511 with
//                   fingerprint 63, is indistinguishable from free: its
//                   entry is simply lost, as it was with 0xFFFF as the
//                   free marker). Many entries share a spec, so the id
//                   alone let most same-spec probe neighbours through to the
//                   key compare; the fingerprint rejects 63/64 of them.
//   [8kw+2]         deduction count
//   [8kw+3]         flags: bit0 = line satisfiable, bit1 = deductions spilled
//   [8kw+4, S)      deductions inline, or (spilled) uint32 offset into arena_
// ---------------------------------------------------------------------------

// Solution counts: products of region counts pass 2^64 on real puzzles.
__extension__ typedef unsigned __int128 u128;

constexpr int kMaxFastCells = 128;   // 7-bit positions in the deduction bytes
constexpr std::uint16_t kEmptyStored = 0;  // complemented tag of a free slot
constexpr std::uint8_t kFlagSat = 1;
constexpr std::uint8_t kFlagSpilled = 2;
constexpr std::size_t kHugePage = 2u << 20;

// Where the kernel gives huge pages unasked it is not asked: by its default
// settings it then takes what it has at once, but for advised memory it first
// moves pages about until one is free. With memory in fragments that took 12%
// of hard/3867's cycles and 29% of medium/38332's.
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

// Zero-filled buffer for a hash table. Below one huge page it is ordinary
// aligned heap memory cleared here. From one huge page up it is a fresh
// anonymous mapping trimmed to a 2 MB boundary for transparent huge pages
// and prefaulted (MADV_POPULATE_WRITE): the kernel zeroes the
// pages once as it faults them in, and the table needs no clearing pass
// of its own -- the second zeroing of every grown table was 4% of a 90 x
// 69 count run and 1.8% of easy_medium/108. Prefaulting keeps the faults
// out of the random-access lookups (page-by-page faulting on a mapping
// touched at random got 4 KB pages and 4.6x the kernel time).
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
            // A 2 MB alignment on a small table faults in a whole zeroed
            // hugepage, ~0.3 ms of startup on puzzles that solve in 0.1 ms.
            // Mapped pages are zero without being touched: a small puzzle
            // uses few of the 64 its two tables start with.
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

// NONOGRAM_DEBUG_CACHE_STATS=1: count line-cache lookups / misses and histogram
// the deduction count of inserted entries, printed to stderr when solve()
// returns. Inert when unset. (Needs a `make stats` build, -DNONOGRAM_STATS. In
// the default build the flag is a constexpr false so every counter folds away:
// the run-time checks alone measured 3% of instructions on the anytime hot
// path.)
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
// State cache by the node's unknown-cell count (bucket = log2): lookups,
// hits, and the branch nodes the hits saved (sum of 2^work).
std::uint64_t g_stat_sc_lookups[24] = {}, g_stat_sc_hits[24] = {}, g_stat_sc_saved[24] = {}, g_stat_sc_gated[24] = {};
// Cycles spent in subtrees rooted at the topmost node with <= 31 / <= 15
// unknown cells (what a direct small-region counter could replace), and
// in the whole solve.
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

// Below this many unknown cells a node (other than the root, which keeps
// probing so the strategy label of a puzzle solved there is unchanged)
// branches by the cheap latched scan instead of probing every cell: a
// node with 31 cells pays 62 probes, each a line solve plus propagation,
// to pick one of them, and on the partially solved puzzles the subtrees
// under such nodes were 40-63% of the run. Measured (count mode, state
// cache on), at 31: 3867 reaches in 60 s what took 300 s (its 812-cell
// region 12.5% -> 49.9% explored), 7290 0.14% -> 0.79%, 10810 unchanged;
// corpus branch nodes +9.3% for probes -27% (7382 532k -> 635k nodes),
// counts and labels unchanged. 47 against 31, 60 s: 7785 +21%, 9798
// +19%, 2712 / 7290 / 10810 / 5903 level, corpus nodes +1.7%, 7382 12.7
// -> 10.8 s, 12130 2.8 -> 1.9 s. 63 grows the corpus 37% and loses 7290
// 4.4x; 16 is half the gain.
constexpr int kSmallNoProbe = 47;

// Count mode: a region of at most kSweepBelow unknown cells (any region once
// probing is latched off) is counted by a sweep, which branches on the first
// unknown cell row by row or column by column. The state cache keys on what
// the lines still admit, so a sweep is a DP over the states of the lines it
// cuts, where the most-constrained-first order scattered the cut over the
// region. Which of the four directions is short differs by puzzle by 5-100x,
// so a region that kSweepRace branch nodes do not finish is estimated in each
// (Sweeper::estimate). The share of the region explored in a few thousand
// nodes, which decided before, ranked hard/3867's best direction last: 33.7G
// instructions against 16-25G by the sampling's luck, 13.7G at best.
// Two rounds of sampling before the first sweep and a correction learned from
// finished sweeps gained nothing.
// Not built: sweeping from both ends to a line where the states of the two
// sides are joined. By estimates from 2048 samples of each large region, with
// the best line to meet at, it would save nothing on extreme/2712,
// medium/18297 and hard/23210, 7% of hard/3867's nodes, a fifth to a quarter
// of extreme/30254's and insane/7785's and half of medium/38332's, before the
// cost of the join and of the splits it rules out.
// kSweepBelow (branch nodes, probes): at 130 hard/23210 goes from 501k and
// 74k to 4.4M and 1.5M, hard/30532 from 0.5 s to 6.6 s; at 600 easy_large/7382
// and medium/18297 no longer finish in 20 s (2.3 s and 15 s). Measured and
// not shipped (2026-12-30): taking the border line with the fewest unknowns
// next instead of holding one direction, up to 9x the nodes of the best
// direction; keying and looking up only the nodes where a sweep enters a new
// line, 1.1x (easy_large/12534) to 2.3x (medium/38332) the nodes.
constexpr int kSweepBelow = 250;
constexpr int kSweepRace = 2000;
// Where states are met again (see kTuneRare), it runs for kSweepAgain times
// what the last sweep took, up to kSweepAgainMost, as the regions of a search
// are much alike and an estimate of each direction costs as much. Over twenty
// sampling seeds, instructions: hard/3867 -9%, hard/23210 -3%, medium/38332
// -7%, easy_large/40244 -7%; easy_medium/38583 -5%, easy_large/36950 -1%,
// easy_medium/12130 +5%, easy_large/7382 +7% (16); extreme/30254 level (6),
// extreme/2712 -3% (11), insane/7785 +5% (4). Not shipped: without a limit (hard/3867 -12%, but
// extreme/30254 +24%); at 1 times (hard/23210 +3%); where few states are met
// again (medium/18297 +11%, its lines are tuned from the estimates).
constexpr double kSweepAgain = 0.5, kSweepAgainMost = 100000;
// The race runs the direction whose sweep is thought to take the fewest nodes
// for the chance to finish (SweepOdds), until that figure is kSweepHold times
// the next direction's. A search's regions are much alike, so the estimate of
// the direction that won last counts 1 / kSweepLoyal. Against running the
// least estimate for three times that, over sampling seeds, the mean and the
// most instructions: medium/18297 19.4G and 43G to 19.0G and 24G (22 seeds),
// extreme/30254 120G and 223G to 100G and 115G (9), hard/3867 18.2G and 33G to
// 18.4G and 25G (10); hard/23210, easy_large/7382 and medium/38332 within 10%
// on the mean (10), extreme/2712 level and insane/7785 7% more (3). Not
// shipped: loyalty of 2 (hard/3867 20.6G) and of 1 (20.1G), a hold of 2
// (hard/23210 3.8G against 3.4G); loyalty times 1.4 for each win in a row, up
// to 2.8 (hard/3867 twice the instructions over 6 seeds, hard/23210 -4% over 20,
// medium/18297 -1% over 24).
constexpr double kSweepLoyal = 1.4, kSweepHold = 4.0;
constexpr double kSweepStep = 1.2;  // a direction's next run takes it to this many times the nodes it had, at least
constexpr double kSweepFirst = 0.25;  // and its first to this share of its estimate
// An estimate stops at this many times the least so far. Instructions over four
// sampling seeds of seven puzzles: 8 takes 2.8% more on average, 1.3 on
// hard/23210 1.6 times as many.
constexpr double kSweepHopeless = 2.0;
// The directions within kSweepFar of the least are estimated again from kFiner
// times the samples once the runs since the last estimates took kFinerPays
// times the nodes that costs, and either a direction ran kSweepOutran times
// its estimate or what is left is thought to take kFinerWorth times that cost.
// The state table holds what the runs finished, so these estimates are of
// what is left. Regions of some 750 cells were estimated over 100 times too
// short from 32 samples. Not shipped: more samples before any run
// (hard/30532 eight times the instructions); only once one outran its estimate
// (extreme/30254 193G instructions against 102G, medium/18297 20.7G against
// 19.3G, but hard/3867 16.7G against 18.4G and extreme/2712 553G against 705G);
// the coarser estimate averaged into the finer one (hard/3867 +4%, four others
// level, 8 seeds); more samples before a trial is given up (five corpus
// puzzles level over 8 seeds, extreme/2712 and extreme/30254 over 4).
constexpr std::size_t kFiner = 8;
constexpr double kFinerPays = 3.0, kFinerWorth = 10.0, kSweepOutran = 1.5, kSweepFar = 8.0;
// The deviation of log2(nodes / estimate) at 32, 256 and 2048 samples.
constexpr double kSpread[] = {2.0, 1.4, 0.9};
// Which of two neighbouring lines a sweep takes first changes the states
// between them alone, so both ways are compared from the same samples and the
// order of the lines is tuned pair by pair (SweeperBase::tune), once the first
// estimates think a sweep of kTuneFrom nodes is ahead. The samples count the
// paths to a state, not the states, so this holds only where few states are
// met again: with fewer than one lookup in kTuneRare a hit. Instructions over
// eight sampling seeds: medium/18297 -24%, easy_large/40244 -4%. Not shipped:
// tuning whatever the hits (hard/3867 2.4 times the nodes, medium/38332 1.8
// times: there a line taken early leaves the crossing lines more states than
// the samples show); the line with the fewest open cells or fillings among the
// next two to six (medium/18297 down to -21%, but hard/23210 2.4 to 6.6 times);
// trying pairs both ways while a sweep runs, whatever the hits, in place of
// this: five corpus puzzles -4% and extreme/30254 -14% (8 seeds), but
// extreme/2712 +10% (11) and insane/7785 +6% (4), and that only with a swap
// for no less than half the cost and the estimates made on the lines as they
// lie, else extreme/2712 +41%.
constexpr double kTuneRare = 24, kTuneFrom = 50000;
constexpr std::uint64_t kTuneAfter = 1000;  // lookups
constexpr std::uint64_t kTuneShare = 4;     // tuning takes one node in so many
constexpr std::size_t kTuneSampled = 64;
// Past kSweepBelow a sweep is a trial. Whether it beats probing varies by
// orders of magnitude between regions of one size, so a region of up to
// kTrialBelow cells is given back to probing when the estimate or the trial
// comes to kTrialCap times the search's work so far (probes and branch nodes,
// less the trials given up): at 2 easy_medium/8098 takes twice the
// instructions, and no other constant wins everywhere (at 6, 2 to 8 sampling seeds:
// insane/7785 -15% instructions, extreme/30254 -14%, medium/18297 +4%, extreme/2712
// +12%, hard/23210 +18%, hard/3867 +23%). None starts before kTrialStart of that work, nor while
// the trials given up outweigh it, so they cost a bounded factor at worst.
// Measured on the corpus: racing two directions to the end instead of one,
// hard/3867 slower and medium/18297 1.5x the nodes; no size limit,
// easy_large/27174 -33% instructions but medium/18297 2.5x, easy_large/32291 7x
// and hard/30532 60x. Sweeping the root in its best direction would save
// hard/3867 a third of its instructions and insane/7785 a fifth, but from 2048
// samples hard/3867's second best, four times as long, is thought the best.
constexpr int kTrialBelow = 800;
constexpr double kTrialCap = 3.0;
constexpr std::uint64_t kTrialStart = 10000;
std::uint64_t g_stat_race_roots = 0, g_stat_race_ran = 0;

// NONOGRAM_BRANCH_K=<k> (stats build only): score branch cells by k*min - max
// instead of the shipped (min, then smaller max) order, for exploring the
// balance penalty. Values of 4-8 halve 9-Dom's tree again and cut webpbn 12548
// 13x, but 18297 grows 7-18x and k=3 grows medium/3929 by 50%, so it is not
// shipped. Unset = the shipped order.
#ifdef NONOGRAM_STATS
const bool g_branch_k_set = env_knob("BRANCH_K") != nullptr;
const double g_branch_k = g_branch_k_set ? std::atof(env_knob("BRANCH_K")) : 0.0;
#else
constexpr bool g_branch_k_set = false;
constexpr double g_branch_k = 0.0;
#endif

// NONOGRAM_DEBUG_IMPL=<n> (stats build only): implication-graph experiment.
// Every successful probe (p=c) that settles q=v yields the implication p_c ->
// q_v and its contrapositive q_!v -> p_!c (Wu et al. 2013's FP2 insight; direct
// implications are already transitively closed by propagation, so only paths
// that use a contrapositive edge can add anything). A literal that reaches its
// own negation is false. n=1 counts what that would force at each branch node;
// n=2 commits those cells and restarts the node. Measured (with the balanced
// tie-break): 9-Dom 10 forced cells over 3,232 nodes (tree 3,232 -> 3,231),
// extreme/6574 none over 154 nodes, easy_large/5281 3 cells and a slightly
// larger tree, so it is not shipped.
#ifdef NONOGRAM_STATS
const int g_debug_impl = env_knob("DEBUG_IMPL") ? std::atoi(env_knob("DEBUG_IMPL")) : 0;
// NONOGRAM_ANYTIME_TB=1 breaks anytime-mode ties on the max toward the larger
// min, =2 toward the smaller min (the shipped order is first-found).
const int g_anytime_tb = env_knob("ANYTIME_TB") ? std::atoi(env_knob("ANYTIME_TB")) : 0;
// NONOGRAM_BRANCH_MAX=1 scores branch cells by the larger probe fill (the
// anytime order) in every mode. Count mode then clears dead and sparse subtrees
// far faster (300 s: pikachu 47% of the space against 10%, 7785 50% against 8%,
// 13480 50% against 11% with zero solutions in that half) but exhaustive trees
// grow: corpus +24% branch nodes and 9x probes, 9-Dom 3,232 -> 114,021 nodes,
// 6574 154 -> 102,529. Not shipped.
const bool g_branch_max = env_knob("BRANCH_MAX") != nullptr;
// NONOGRAM_FIRST_VAL=1 explores the branch value whose probe settled FEWER
// cells first (the shipped order explores the one that settled more).
const bool g_first_val_low = env_knob("FIRST_VAL") != nullptr;
// NONOGRAM_NO_SKIP=1 never latches the adaptive probing shut-off in default
// mode.
const bool g_no_skip = env_knob("NO_SKIP") != nullptr;
// NONOGRAM_SMALL_NOPROBE=<n> overrides the small-node probing cut-off (see
// kSmallNoProbe; 0 disables it).
const int g_small_noprobe = env_knob("SMALL_NOPROBE") ? std::atoi(env_knob("SMALL_NOPROBE")) : kSmallNoProbe;
// NONOGRAM_EARLY_SOLVE=1 (anytime mode): stop the probe pass at the first probe
// that completes the grid and branch on that cell. Measured on pikachu
// --anytime --max 300000: probes 23.1M -> 21.7M, wall within noise
// (7.10/7.54/7.01s vs 7.11/6.75/6.85s), so not shipped.
const bool g_early_solve = env_knob("EARLY_SOLVE") != nullptr;
// NONOGRAM_PROBE_WINDOW / NONOGRAM_PROBE_THRESH override the shut-off window
// and yield threshold.
// NONOGRAM_SWEEP_BELOW / NONOGRAM_SWEEP_RACE / NONOGRAM_TRIAL_BELOW override
// kSweepBelow, kSweepRace and kTrialBelow (0: no trials).
const int g_trial_below = env_knob("TRIAL_BELOW") ? std::atoi(env_knob("TRIAL_BELOW")) : kTrialBelow;
const int g_sweep_below = env_knob("SWEEP_BELOW") ? std::atoi(env_knob("SWEEP_BELOW")) : kSweepBelow;
const int g_sweep_race = env_knob("SWEEP_RACE") ? std::atoi(env_knob("SWEEP_RACE")) : kSweepRace;
const std::size_t g_probe_window = env_knob("PROBE_WINDOW") ? std::strtoull(env_knob("PROBE_WINDOW"), nullptr, 10) : 100;
const double g_probe_thresh = env_knob("PROBE_THRESH") ? std::atof(env_knob("PROBE_THRESH")) : 0.01;
// NONOGRAM_DEAD_WINDOW / NONOGRAM_DEAD_FRAC override the dead-work watchdog's
// window and fraction.
const std::uint64_t g_dead_window = env_knob("DEAD_WINDOW") ? std::strtoull(env_knob("DEAD_WINDOW"), nullptr, 10) : 4096;
const double g_dead_frac = env_knob("DEAD_FRAC") ? std::atof(env_knob("DEAD_FRAC")) : 0.9;
// NONOGRAM_NO_STATE_CACHE=1 (count mode) turns the region state cache off, for
// measuring what it saves (see SolveState::state_cache).
const bool g_no_state_cache = env_knob("NO_STATE_CACHE") != nullptr;
// NONOGRAM_STATE_CACHE_PROBE_ONLY=1 keys and looks up every node but never
// takes a hit, so the tree is the no-cache tree and the instruction delta
// against NONOGRAM_NO_STATE_CACHE=1 is the cache's own cost.
const bool g_state_cache_probe_only = env_knob("STATE_CACHE_PROBE_ONLY") != nullptr;
// NONOGRAM_NO_PROBE_SKIP=1 probes every cell both ways even when an earlier
// probe of the pass bounds the result (see ProbeBounds), for measuring the
// skip.
const bool g_no_probe_skip = env_knob("NO_PROBE_SKIP") != nullptr;
#else
constexpr bool g_no_state_cache = false;
constexpr bool g_state_cache_probe_only = false;
constexpr bool g_no_probe_skip = false;
constexpr std::uint64_t g_dead_window = 4096;
constexpr double g_dead_frac = 0.9;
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
// NONOGRAM_STATE_CACHE_YIELD=<x> overrides the state cache's per-bucket gate
// threshold (branch nodes saved per lookup below which a node-size bucket
// stops using the cache; 0 never gates). Read in every build, not only the
// stats one. The gate decided on measured cycles until 2026-09-26, so a
// release binary's tree, and with it an instruction count, moved with
// anything that moved the cycles (on easy_medium/12130 by 1.2% with the
// stack's placement alone), and the override was what made a count
// reproducible; the node measure is deterministic, and `nodes.py` still
// sets 0. The default of one node saved per ten lookups is the old
// break-even (half a lookup's cycles per lookup) at the cost of a small
// branch node against a lookup.
const double g_state_cache_yield = env_knob("STATE_CACHE_YIELD") ? std::atof(env_knob("STATE_CACHE_YIELD")) : 0.1;
std::uint64_t g_stat_probe_pairs = 0, g_stat_probe_hits = 0;  // probe pairs, and those with a contradiction

// Probe memo. A probe (cell, value) at one node solved a set of lines --
// the rows and columns of the cells it settled, the probe cell included,
// since a line is solved exactly when a cell of it changed. If none of
// those lines has had a committed change since (a set or a revert on the
// solve() trail; a probe's own reverted changes do not count), replaying
// the probe now solves the same contents in the same order, reaches the
// same fixpoint with the same settled cells (all still unknown), and meets
// the same contradiction if it met one. So the memo answers the probe:
// same outcome, same fill, hence the same branch choice, forced cells and
// tree, bit for bit. Each line carries the generation of its last
// committed change; a memo carries the generation it was taken at and is
// valid while no line it touched has a later stamp.
// Measured (count mode, corpus gate 0 mismatches, nodes identical): it
// answers 25-29% of the probes on hard/3867, easy_large/7382 and
// hard/23210 and cuts the corpus's probes 19.9%, instructions 3867 (150k
// nodes) -5.3%, 7382 -3.8%, 12130 -0.4% -- but the probes it answers are
// the short, cache-hot ones, and the memo line and stamp loads plus a
// 32-byte store per probe cost more cycles than those saved: quiet core,
// medians of 7, 3867 +0.3%, 7382 +3.6%, 12130 +3.0%. Storing memos only
// for probes of <= 12 cells is no better. Deeper in the tree it does
// not even save instructions: compiled into a release build (2026-09-26)
// it was -3.3% at 150k nodes of hard/3867 and +1.7% at 1.5M, where the
// probes are short and the stamps and memo stores outweigh the answers.
// Not shipped: NONOGRAM_PROBE_MEMO=1 in the stats build.
// A cell's two memos are one 64-byte line: 32-byte entries, three words of
// lines (H + W <= 192), a 32-bit generation. The generation wraps after
// 4 billion committed changes; then every memo is dropped and the stamps
// restart, so a stale memo can never read as valid (a wrong answer would
// force a cell wrongly and lose solutions).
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
// Fraction of the search space completed so far; see SolveState::branch_depth.
thread_local double g_explored_mass = 0.0;  // a helper's (see crew.hpp) is of no use
std::atomic<int> g_stop_requested{0};
std::string g_stop_path;  // SolveState::path_string() when the stop was taken
// Periodic progress line (see set_progress_interval).
double g_progress_interval = 0.0;
std::chrono::steady_clock::time_point g_progress_start, g_progress_next;

// Solutions in the finished subtrees so far: every open node's finished
// children summed (a node adds each child's count as it returns and takes
// its own total back when it returns to its parent, so nothing is counted
// twice; a region split's product joins only once the split is complete).
thread_local u128 g_counted_so_far = 0;
bool g_first_solution_printed = false;

std::string u128_str(u128 v) {
    std::string s;
    do { s.insert(s.begin(), static_cast<char>('0' + static_cast<int>(v % 10))); v /= 10; } while (v != 0);
    for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<std::size_t>(i), ",");
    return s;
}

std::string eta_str(double seconds) {
    // A fraction below the print precision extrapolates to 1e60 seconds
    // and more; past a million years the number carries no information
    // (and "%.1fd" of it overflowed the buffer, dropping the unit), so
    // print "inf". The comparison chain also sends NaN there.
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

// "progress: explored X% after Ys, counted N so far, est~E total, eta~T":
// the same extrapolation the enumerating mode prints (count over the
// explored fraction, time over the fraction), with the same caveat that
// the fraction moves in jumps.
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
// Leaf mass is scaled by 1/k inside a k-region split (each region search
// sums to the split node's whole share on its own), so the fraction reads
// right mid-search too.
thread_local double g_mass_scale = 1.0;

// Clues of the puzzle being solved (stats build: search-area report).
const std::vector<std::vector<int>>* g_row_clues = nullptr;
const std::vector<std::vector<int>>* g_col_clues = nullptr;

// Number of placements of `clue` on a line of n cells read at stride
// `step` from `cells`, consistent with its known cells. Plain DP over
// (position, next block); double because the count can exceed 2^63.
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
// Dead-subtree histogram for latched (no-probing) branch nodes: bucket i
// holds subtrees of 2^i .. 2^(i+1)-1 nodes that found no solution.
std::uint64_t g_stat_dead_hist[40] = {};
std::uint64_t g_stat_live_hist[40] = {};
std::uint64_t g_stat_all_nodes = 0;
std::uint64_t g_stat_impl_nodes = 0, g_stat_impl_nodes_forced = 0, g_stat_impl_forced = 0, g_stat_impl_dead = 0;
std::uint64_t g_stat_impl_edges = 0;
// Per-node probe record: for each successful probe, a header (packed cell,
// value) followed by its settled cells (packed cell, value), all as
// (trail_pack << 1) | (val == FULL).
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
    // Until then nothing is kept: propagation alone meets few lines again (one
    // lookup in 13 over 39 small puzzles), and nine in ten puzzles need no more.
    void open() { alloc(kMinSlots); }

    int key_words() const { return kw_; }
    std::size_t header_offset() const { return hdr_; }
    const std::uint8_t* arena() const { return arena_.data(); }

    // The complemented tag word a slot stores for (tag, hash h).
    static std::uint16_t full_tag(std::uint16_t tag, std::uint64_t h) {
        return static_cast<std::uint16_t>(~(tag | (((h >> 26) & 63) << 10)));
    }
    // The same from the tag's complement: the tag is below 1024, so bits
    // 10-15 of ~tag are set and the or-and-complement is one xor.
    static std::uint16_t full_tag_n(std::uint16_t ntag, std::uint64_t h) {
        return static_cast<std::uint16_t>(ntag ^ (((h >> 26) & 63) << 10));
    }

    // On a miss, remembers the empty slot it stopped at so the insert that
    // follows need not hash and walk the probe sequence a second time.
    // KW is the key's word count when the caller knows it at compile time
    // (propagate() dispatches on it once per propagation), 0 for the runtime kw_:
    // with a runtime count the hash and the compare were loops, or a call
    // when moved out of line, on every lookup.
    template <int KW>
    unsigned char* find(const std::uint64_t* key, std::uint16_t tag) {
        return find<KW>(key, tag, hash<KW>(key, tag));
    }
    // With the key's hash already computed (solve_lines hashes the next
    // queued line ahead of time to prefetch its slot).
    void prefetch(std::uint64_t h) const { __builtin_prefetch(slot(h & mask_)); }
    template <int KW>
    unsigned char* find(const std::uint64_t* key, std::uint16_t tag, std::uint64_t h) {
        return find<KW>(view(), key, static_cast<std::uint16_t>(~tag), h);
    }

    // The table's geometry, copied into a drain's locals: the drain stores
    // bytes (dirty flags, pixels) through char pointers, which alias every
    // member, so read through `this` the base, mask and shift are reloaded
    // after every store. A View changes only when insert() grows the table;
    // the drain refreshes it after every miss.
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
    // ntag: the line's complemented tag (the low 16 bits of g_row_tag / g_col_tag).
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

    // Inserts a fresh entry (precondition: find() returned nullptr) and returns
    // its slot. May grow or generationally clear the table.
    unsigned char* insert(const std::uint64_t* key, std::uint16_t tag, const LineSolveResult& res) {
        std::uint8_t* out;
        unsigned char* const s = insert<0>(key, tag, res.total != 0, res.deductions.size(), out);
        for (const int enc : res.deductions) *out++ = static_cast<std::uint8_t>(deduce_pos(enc) | (deduce_val(enc) << 7));
        return s;
    }
    // The same for n deductions that the caller writes to `out`.
    template <int KW>
    __attribute__((always_inline)) unsigned char* insert(const std::uint64_t* key, std::uint16_t tag, bool sat, std::size_t n, std::uint8_t*& out) {
        const std::size_t hdr = KW > 0 ? 8 * static_cast<std::size_t>(KW) : hdr_;
        unsigned char* s;
        std::uint16_t ftag;
        // Load factor 1/8: a collision's extra probe step is the next slot,
        // a line no prefetch fetched, so mostly a memory access. At 1/3
        // hard/3867 at 1.5M nodes took 0.21 extra steps per lookup, at 1/8
        // 0.07, and its cycles fell 8% (1/6: -5%, 1/4: -2%, paired rounds
        // on the shielded core; hard/30532 within noise). The budget's
        // capacity falls with it: with the budget cut to 128 MB so that
        // the clears fall inside those 1.5M nodes, 1/8 had 23% more misses
        // and was still -4.5% (1/6 -5.8%); growing at 1/8 but filling to
        // 1/3 at the budget, to keep the capacity, measured -2% there.
        // Prefetching the next slot with the line's own instead, at 1/3,
        // was -3% for +1% instructions.
        // A table that a nearer cache holds has cheap extra steps, and one
        // that starts small spares a small puzzle most of its page faults.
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

    // KW = 0 reads the word count from kw_ (insert and grow, off the hot
    // path); a positive KW is a compile-time count and the same value.
    // The tag's contribution to the hash: a multiply that perturbs every
    // bit. Kept per line (g_row_tag / g_col_tag) so the drain's
    // hash-ahead loads it instead of loading the tag, materialising the
    // constant and multiplying, under its register pressure.
    // The low 16 bits are the tag's complement (see g_row_tag), the upper
    // 48 the multiply's; the crc32 chain seeds from the low 32.
    static std::uint64_t tag_mul(std::uint16_t tag) {
        return ((static_cast<std::uint64_t>(tag) * 0x9E3779B97F4A7C15ULL) & ~0xFFFFULL) | static_cast<std::uint16_t>(~tag);
    }
    template <int KW = 0>
    std::uint64_t hash(const std::uint64_t* key, std::uint16_t tag) const {
        return hash_tm<KW>(key, tag_mul(tag));
    }
    // With the tag's multiply already done (t = tag_mul(tag)).
    template <int KW = 0>
    std::uint64_t hash_tm(const std::uint64_t* key, std::uint64_t t) const {
        const int kw = KW > 0 ? KW : kw_;
        // CRC32C over the words, seeded by the tag word: one 3-cycle
        // instruction per word on a dependent chain, no constants to hold.
        // The 32-bit result indexes tables up to 2^26 slots with the tag's
        // six hash bits (26-31) above the index.
        std::uint64_t h = _mm_crc32_u64(t, key[0]);
        if (kw >= 2) h = _mm_crc32_u64(h, key[1]);
        if (kw >= 3) h = _mm_crc32_u64(h, key[2]);
        if (kw >= 4) h = _mm_crc32_u64(h, key[3]);
        return h;
    }

    template <int KW = 0>
    bool keys_equal(const unsigned char* s, const std::uint64_t* key) const {
        // Two words at a time in a vector register: a 16-byte load, an
        // xor and a zero test where the scalar loop had two loads, two
        // xors and an or (the 3-word compare was 6.8 instructions per
        // lookup on hard/3867). Three words as one 32-byte compare (a
        // vptest with a mask operand, or a lane compare and its sign
        // mask) was measured 2026-09-26: 3 instructions per lookup
        // instead of 7, but a 256-bit value in the drain makes the
        // compiler realign the drain's frame to 32 bytes and add a
        // vzeroupper at every call and return -- -0.15% and +0.5%
        // instructions on hard/3867 for the two forms.
        if (KW == 2 || KW == 3 || KW == 4) {
            __m128i d = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(key)));
            if (KW == 4) {
                d = _mm_or_si128(d, _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16)),
                                                  _mm_loadu_si128(reinterpret_cast<const __m128i*>(key + 2))));
            } else if (KW == 3) {
                // Words 1 and 2 as a second, overlapping 16-byte compare:
                // two loads and a xor where the word alone was a load, a
                // xor and a move into the vector.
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

    // Everything goes. Keeping half of the entries through a clear (by a
    // hash bit alternating with the clear, copied out and re-placed into
    // the zeroed table) was measured 2026-09-26 with the budget cut to
    // 128 MB so that hard/3867 clears inside its first 1.5M nodes: 8%
    // fewer misses, but +4.4% cycles (slower in 7 of 7 paired rounds) and
    // +0.8% instructions; the copy and the re-placing cost more than the
    // misses they save.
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
        // Every doubling re-walks every entry (a DRAM miss each), so once a
        // workload has proven large -- and in anytime mode, where it will
        // keep growing -- jump 8x and skip two of the three intermediate
        // rehashes. Capped by the budget-derived max_slots_.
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
// Orientation bit folded into the tag. A line solve depends only on (cells,
// clue, length); the packed key cannot tell trailing EMPTY cells from cells
// beyond the line's end, so rows and columns must not share entries when
// their lengths differ. On square puzzles they can, so the bit is dropped
// there to keep the legacy cache's sharing.
std::uint16_t g_tag_col_bit = 1;
// High bit of every 2-bit cell in a packed key: set exactly for UNKNOWN cells.
constexpr std::uint64_t kUnknownBits = 0xAAAAAAAAAAAAAAAAULL;
// Tag per row / per column (spec id * 2 + orientation bit), precomputed in
// solve() so the hit path reads one uint16 instead of dereferencing the
// LineSpec for its id -- a dependent load ahead of the hash.
// Per line, what the drain's lookup needs of the tag, in one word:
// FastLineCache::tag_mul(tag), whose low 16 bits are the tag's complement
// (from which the slot's stored tag word is one xor, full_tag_n) and whose
// upper bits perturb the hash. One array, one base pointer, scaled
// addressing: two arrays held two registers in a loop that spills, and a
// 16-byte record cost the 3-word drain a shift per index.
std::vector<std::uint64_t> g_row_tag;
std::vector<std::uint64_t> g_col_tag;

// Per line (rows, then columns at H + c), the line solver's sweep memo
// (LineSweepMemo) and the arena its state arrays live in.
std::vector<LineSweepMemo> g_line_memo;
std::vector<std::uint64_t> g_line_memo_arena;
// What settling a cell of line i to value v xors into the cell's cross
// line's key: (UNKNOWN ^ v) << 2 * (i & 31), at [2 * i + v]. The same for a
// row and a column of the same index, so one table serves both. Written
// per cell by write_intersection_many, which loads it by the value instead
// of shifting, so its loop holds no shift count.
std::vector<std::uint64_t> g_cross_xor;

// The sweep memos: a row has W cells, a column H, n + 1 words of forward and of
// backward states each. Invalid until the line's first solve; content-checked
// against the key after that. Only lines with an automaton have a use for them.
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

// Each line's tag (its spec id, columns flagged) and the tag's hash multiply.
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

// NONOGRAM_LINE_CACHE_LEGACY=1 forces the string-keyed cache (the fallback for
// lines longer than kMaxFastCells) on every puzzle; used to differential-test
// the two.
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


// ---------------------------------------------------------------------------
// Trail — records cell-index mutations so probe_cell and solve_backtrack can
// undo them in place (avoiding pic.copy()). Threaded through all propagation
// paths. A single Trail is owned by solve(); each backtrack branch uses
// trail.size() as a mark, applies its branch pixel + propagation, then
// truncates the trail (reverting cells to UNKNOWN) before the next branch.
// probe_cell uses a private local Trail because its mutations are reverted
// before returning to its caller (solve_backtrack), so they don't need to
// commingle with the outer trail.
// ---------------------------------------------------------------------------

// The cell trail's storage: the std::vector<int> subset the trail uses, plus
// append(n), which grows by n entries and hands back the pointer to write
// them through. write_intersection appends once per line: a bounds check
// and a pointer bump, no zeroing of the new entries (vector::resize
// memsets them) and no per-cell size bookkeeping (vector::push_back).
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
    // New entries (if any) are indeterminate.
    void resize(std::size_t n) { if (n > capacity()) grow(n); end_ = buf_ + n; }
    void push_back(int v) {
        if (end_ == cap_) grow(capacity() + 1);
        *end_++ = v;
    }
    // No capacity check: a trail never holds more entries than the picture
    // has cells (every entry is a distinct cell settled since the trail's
    // base, unset when it is popped), and every Trail is reserved to H * W
    // before its first append (solve's trail at its setup, the probe trail
    // per probe, the estimate dive's per dive). The stats build verifies.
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
    // Doubling growth to at least `want` entries; the entries stay in place.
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
    // Per-row / per-col UNKNOWN counts at the last branch node, maintained
    // from this trail alone: the node entry subtracts every entry pushed
    // since `counted` (cells settled by branch pixels, commits and real
    // propagation), and revert_branch adds back the counted entries it pops.
    // Probes use their own Trail and revert every cell before returning,
    // so the probe hot path pays nothing (counting inside Picture's
    // set_known/unset cost pikachu --anytime 3.3% of instructions).
    // Only the solve() trail carries these; probe trails leave them empty.
    std::vector<int> row_unknown;
    std::vector<int> col_unknown;
    std::size_t counted = 0;
    // Rows bucketed by their unknown count as bitsets (bucket k = rows with
    // exactly k unknowns, row_words words each), and a histogram of column
    // counts, so the latched branch-cell scan visits only rows that can
    // hold the minimum key instead of testing every row.
    std::vector<std::uint64_t> row_bucket;
    std::vector<int> col_hist;
    // Off in count mode, whose sweeps never scan for a cell: then only bucket
    // 0 (rows without unknowns) is kept.
    bool buckets = true;
    int row_words = 0;
    // Lines whose packed key changed since the state cache last read their
    // hash (count mode only; see SolveState::state_cache). settle and
    // unsettle are exactly the net cell changes between two branch nodes,
    // so the flags are set there, not per cell change inside Picture:
    // probes change and revert thousands of cells per node.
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
    // No hash flag on unsettle: a revert is always followed by the key
    // restore, which either clears every flag (a node whose keys were up
    // to date: every line is back at the value it has) or flags exactly
    // the lines whose hash it restores, and a line settled under a gated
    // node keeps the flag its settle set. The flags a revert set were
    // only ever cleared again (hard/3867 at 1.5M nodes: 70 million
    // instructions setting them, 89 million clearing them).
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

// Trail entries carry (row, col) rather than a linear index so a revert can
// update the packed line keys without a division to recover the row.
inline int trail_pack(int row, int col) { return (row << 16) | col; }

// x << (n mod 64). The shift instruction masks its count to six bits by
// itself; spelling the mask in C++ left the compiler an `and` per cell in
// the write loops (it does not fold the mask into shlx's count).
inline std::uint64_t shl_mod64(std::uint64_t x, std::uint64_t n) {
    std::uint64_t r;
    asm("shlx %2, %1, %0" : "=r"(r) : "r"(x), "r"(n));
    return r;
}
inline int trail_row(int e) { return e >> 16; }
inline int trail_col(int e) { return e & 0xFFFF; }

// Zero-filled array on 2 MB-aligned memory advised for transparent huge
// pages: the state table is accessed at random, so with 4 KB pages every
// lookup was also a TLB miss.
template <class T>
class HugeArray {
public:
    HugeArray() = default;
    ~HugeArray() { release(); }
    HugeArray(const HugeArray&) = delete;
    HugeArray& operator=(const HugeArray&) = delete;
    // Zero-filled by SlotBuf (fresh prefaulted huge pages, no memset pass).
    void assign(std::size_t n, bool whole = false, std::size_t most = 0) {
        buf_.allocate(n * sizeof(T), whole, most * sizeof(T));
        data_ = reinterpret_cast<T*>(buf_.p);
        n_ = n;
    }
    // To n elements in place, as SlotBuf::extend(). A table that grows so takes
    // half the memory from the kernel: kernel cycles -8 to -31% on five puzzles.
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

// Fixed-budget table of region counts by state (see SolveState::state_cache).
// Open addressing over 16-byte slots, four to a cache line: 88 bits of the key
// (the sum of the hashes of the region's lines), the entry's work (log2 of the
// branch nodes its subtree cost) and the count. The key is a hash, not the
// state: at a full budget (2^25 entries) the chance of a false hit is 2^-63 a
// lookup. An insert into full lines evicts the entry with the least work, since
// an entry's value is the search it saves. The budget is
// NONOGRAM_STATE_CACHE_MB (default 512). Slots of 32 bytes, which held the
// whole key and count, took 5 to 8% more cycles on medium/38332,
// easy_large/7382, easy_large/36950 and easy_medium/38583.
// Once the whole budget is full, an eviction takes kAge quarters of a
// doubling off the work of the entries in its windows, and a hit adds
// kHitWorth: without that the large entries of searches long over were never
// evicted. Instructions at 4 and 16 MB: medium/38332 -40% and -41%,
// hard/3867 -33% and -10%. Not shipped: a hit worth 1, 5, 6 or 15 doublings;
// ageing by one or four quarters (medium/38332 +7% and +10% at 4 MB).
// A filter of one bit per key in front of the table (one to eight bits
// per slot, rebuilt as evictions accumulate), so that a miss skips the
// window scan, was measured 2026-09-26: 61% of hard/3867's lookups at
// 1.5M nodes miss, but the filter's word is prefetched with the windows
// and arrives with them, and no array of 512 KB to 4 MB stays in a
// nearer cache beside the line cache's traffic -- 3867 +2% to +3%
// cycles at every size, hard/30532 -1.5%.
// to = from, a word at a time: a count just stored as two words and read back
// as one vector waits for the store queue.
inline void copy_words(u128& to, u128 from) {
    std::uint64_t lo = static_cast<std::uint64_t>(from), hi = static_cast<std::uint64_t>(from >> 64);
    asm("" : "+r"(lo), "+r"(hi));
    to = static_cast<u128>(hi) << 64 | lo;
}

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

    // From now on the table is one that other threads use too (see crew.hpp).
    struct Shared;
    void share(Shared& table);
    __attribute__((noinline)) const Slot* find_shared(Key k);
    __attribute__((noinline)) bool insert_shared(Key k, u128 count, std::uint64_t work_nodes);
    // For either kind of table.
    const Slot* find_any(Key k) { return shared_ != nullptr ? find_shared(k) : find(k); }
    bool insert_any(Key k, u128 count, std::uint64_t work_nodes) { return shared_ != nullptr ? insert_shared(k, count, work_nodes) : insert(k, count, work_nodes); }
    void look_again();  // once it has grown
    bool wants_growth = false;
    std::atomic<std::uint64_t>* on_growth = nullptr;  // set to zero when it does

    // Starts at kMinSlots and grows when three quarters full up to the budget,
    // so a puzzle with a few hundred nodes never touches (or zeroes) the
    // budget. Growing when half full, medium/38332 took 6% more cycles.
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
    // four lines each, insane/7785 took a quarter more cycles for the same nodes.
    // Not shipped: the second line in the first's 4 KB page, for one TLB miss
    // instead of two: over four sampling seeds extreme/30254 took 5% fewer nodes
    // and 11% fewer cycles, but extreme/2712 13% more nodes and 12% more cycles,
    // and hard/3867 at 4 MB, over ten, 30% more nodes.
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
    // Of what find() returned: its count and its work byte.
    u128 count(const Slot* s) const {
        const std::uint64_t c = s->rest & (kFar - 1);
        return __builtin_expect((s->rest & kFar) != 0, 0) ? far_[c] : c;
    }
    static int work(const Slot* s) { return static_cast<int>(s->rest >> 56); }
    // Both lines, as the first is often full of others long before the table is:
    // with the first alone medium/38332, easy_large/7382 and easy_large/36950
    // take 3 to 5% more cycles.
    // Not shipped: a mark at the lines that a key has found full, so that the
    // second need not be read behind the others (level, also with this).
    void prefetch(Key k) const {
        __builtin_prefetch(line(k.a));
        __builtin_prefetch(line(k.a >> 32));
    }
    // To be called with what find() returned, once the search has used it.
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
    // The work byte is log2 of the node count with two fraction bits
    // (byte = 4*lg + next two mantissa bits), so decode_work is within 20%.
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

    // A full table grows past kCheapSlots only while enough of what it stores is
    // asked for again: medium/18297 hits 2% of its states, the others 10 to 50%.
    // No constant matters much: a share of 1/8 or 1/32 changes nothing, and held at
    // 1 to 4 MB medium/18297 takes 1 to 2% fewer cycles, within the noise.
    bool pays() {
        held_ = nslots_ >= kCheapSlots && hits_ * kHitPays < inserts_;
        if (held_ && inserts_ > nslots_) hits_ = inserts_ = 0;
        return !held_;
    }

    // Doubles while small; from 128k slots (2 MB, one huge page) grows 4x,
    // since every growth re-places every entry (two window scans each) and
    // the re-placing was 2/3 of StateTable::insert on easy_medium/108.
    // Capped by the budget-derived max_slots_, which is a power of two.
    // Not shipped: 2x from 8 MB on (hard/3867 and easy_large/7382 +5% cycles, two
    // others level); growing in place, as an entry in its second line must go
    // back to its first (medium/38332 and hard/3867 +0.7 and +0.9%
    // instructions, cycles level).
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
        // Both lines full: the entry with the least work goes.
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

// One line's 128-bit seed for the state cache: depends on the line's tag
// (index plus a row/column bit) alone, so it is computed once per line (kept
// in SolveState); residual_key below folds the line's residual constraint
// into it.
inline StateTable::Key line_seed(std::uint64_t tag) {
    namespace wy = ankerl::unordered_dense::detail::wyhash;
    return StateTable::Key{wy::mix(0x243F6A8885A308D3ULL ^ tag, 0xE7037ED1A0B428DBULL),
                           wy::mix(0x13198A2E03707344ULL ^ tag, 0x8EBC6AF09C88C6E3ULL)};
}

// ---------------------------------------------------------------------------
// SolveState — mirrors picture.py SolveState (without print_state).
// ---------------------------------------------------------------------------

class SweeperBase;

class Crew;
struct SolveState;
struct RegionPart;
bool goes_on(SolveState& st);

struct SolveState {

    int probing_min_solutions;

    int solutions_found = 0;
    bool used_contradiction = false;
    bool used_backtrack = false;
    // Progress: the search space is split in half at every branch node, so
    // a subtree at branch depth d holds 2^-d of it; explored_mass sums the
    // completed subtrees. solutions / explored_mass is a running estimate
    // of the total count (exact fraction, uniform-density extrapolation).
    int branch_depth = 0;
    bool grown = false;  // the node about to be entered is the last one again, with more cells settled
    ProbeOrder probe_order;
    int settled_row = -1, settled_col = -1;  // the cell a branch or a probe settled last, -1 for none
    // The path from the root to the node being searched: '0' / '1' for the
    // first / second branch value, 'a' + i for the i-th region of a split.
    // Two runs of the same tree (same policy) stopped at different times
    // compare by this string lexicographically, a prefix ranking below its
    // extensions; the explored fraction cannot separate them once both sit
    // inside one big subtree. Kept as a preallocated buffer plus length
    // (solve() sizes it for the deepest possible path) and read into a
    // string only at a stop: a std::string push/pop per node was 3.5% of
    // the branch node on easy_medium/108.
    std::unique_ptr<char[]> path_buf;
    std::size_t path_len = 0;
    void path_push(char c) { path_buf[path_len++] = c; }
    void path_pop() { --path_len; }
    std::string path_string() const { return std::string(path_buf.get(), path_len); }
    // Count mode (solve(..., count_mode=true)): no solution callbacks; every
    // solve_real / solve_backtrack call leaves the number of solutions of
    // the subtree it just searched in `result`. After propagation the
    // unknown cells are split into independent regions (rows and columns
    // joined by an unknown cell), each region is counted with the search
    // restricted to its rows via `region_row`, and the counts multiply:
    // every full solution is one choice per region, so this is exact.
    bool count_mode = false;
    u128 result = 0;
    std::vector<char> region_row;   // empty = whole grid
    std::vector<std::uint64_t> region_bits;  // the same rows as a bitset (trail.row_words words)
    std::uint64_t regions_split = 0, region_calls = 0;
    // Count of the whole current region by state, consulted at every
    // count-mode branch node: the state is the region's rows with unknowns
    // (their packed keys) and the columns those rows have unknowns in, so
    // two branch orders that settle the same cells reach the same key and
    // the second is not searched. The split above only separates regions
    // that share no line; this catches the recurrence inside one region.
    // Measured before it shipped (stats build, count mode, bench/nodes.py,
    // 0 mismatches): corpus branch nodes 5,121,344 -> 1,571,730 (-69%),
    // probes -30%; hard/7382 2,800,356 -> 532,363 nodes, medium/12130
    // 1,235,610 -> 598,608, easy_medium/108 587,907 -> 133,835,
    // easy_large/6689 36,944 -> 5,187; the one puzzle with more nodes is
    // easy_large/3929 (+5.9k of 15k). PGO wall: 7382 22.2 -> 16.3 s,
    // 12130 6.8 -> 5.7 s, 108 0.40 -> 0.23 s, 6689 0.12 -> 0.04 s; 4774
    // 0.30 -> 0.36 s and 3929 0.10 -> 0.15 s (cheap nodes, few lookups
    // per gate window). On the partially solved class, explored fraction
    // after 300 s, cache on / off: 10810 32x, 7290 25x, 10088 5.8x, 9798
    // 4.8x, 5903 2x, 7785 1.6x, 5485 1.07x, 2712 / 2647 / 3867 / pikachu
    // slightly ahead, 12548 / 13480 / 9892 identical (both inside one
    // subtree the fraction cannot resolve); none behind.
    StateTable state_cache;
    // Count mode on lines of at most kMaxFastCells cells: the key builder's
    // tables and memos are that wide.
    bool use_state_cache = false;
    // Per-line contributions to the state key (the line's hash while it has
    // unknowns, zero otherwise) and their running combination over the
    // whole grid, both brought up to date from the trail's dirty lists at
    // every branch node.
    std::vector<StateTable::Key> row_hash, col_hash;
    std::vector<StateTable::Key> row_seed, col_seed;  // line_seed per row / column
    StateTable::Key grid_key{0, 0};
    // The current region's key: the grid key restricted to the region's
    // rows and to the columns that had unknowns in them at the split
    // (a column's unknowns all lie in one region, and a line without
    // unknowns contributes zero), kept up to date with grid_key by the
    // same per-line deltas. Summed once per region at the split, where
    // it was summed at every node of the region's search: hard/3867 at
    // 1.5M nodes spent 2% of its instructions on that sum.
    StateTable::Key region_key{0, 0};
    std::vector<char> region_col;   // the region's columns (with region_row)
    const RegionPart* part = nullptr;  // the region's cells when its lines have others too
    std::vector<RegionPart> parts;     // of a node about to branch that turned out to have some
    // Undo trail of the per-line contributions: a node that brings a
    // dirty line up to date records the value it replaced, and a parent
    // restores everything its child's subtree recorded once the child's
    // cells are reverted -- the lines are then back at the parent's content
    // and their contributions at the parent's values, so they are not
    // dirty and the sibling branch recomputes only what it changes itself.
    // Before this the sibling recomputed every line the whole subtree had
    // touched, because the revert flags each unsettled cell's lines.
    struct KeyUndo { int line; StateTable::Key old; };  // line: row r, or H + c
    std::vector<KeyUndo> key_undo;
    std::uint64_t state_lookups = 0, state_hits = 0, state_evictions = 0;
    // Adaptive gate by node size (bucket = log2 of the unknown cells):
    // hits come almost only from small nodes, and which sizes pay differs
    // by puzzle (10810: the 16-63-cell buckets took 2.2M lookups for 363
    // hits while the 4-15-cell ones hit 30%; on 3867 every bucket up to 31
    // cells pays). Every kScWindow lookups in a bucket, the branch nodes
    // its hits saved (the entries' work bytes) are compared with the
    // lookups made; below sc_yield nodes per lookup the bucket stops
    // looking up and storing for kScResample nodes, then samples again.
    // NONOGRAM_STATE_CACHE_YIELD overrides the threshold (g_state_cache_yield).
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
    std::shared_ptr<SweeperBase> sweeper;  // made at the first sweep, on lines the state cache takes
    int sweep_pref = 0;             // the direction that won last
    std::atomic<std::uint64_t> race_limit{~0ULL};  // branch_nodes past which a sweep on trial gives up unless goes_on()
    Crew* crew = nullptr;            // with --threads
    int helper = 0;                  // which of its helpers this is the state of, 0 for none
    std::uint64_t last_node = ~0ULL;  // with a crew: race_limit but for its calls
    LineSweepMemo* line_memo = g_line_memo.data();
    bool race_abort = false;
    double last_sweep = 0;           // branch nodes of the last region that a sweep finished, its race included
    bool on_trial = false;           // in the sweep of a region past kSweepBelow
    std::uint64_t tuned = 0;         // branch nodes that tuning the sweeps' order of lines took (see kTuneFrom)
    std::uint64_t probe_work = 0;    // probes of the passes run
    std::uint64_t trial_spent = 0;   // branch nodes of the trials given up
    std::uint64_t trials = 0, trials_won = 0;
    std::uint64_t useful_work() const { return probe_work + branch_nodes - trial_spent; }
    bool skip_probing = false;
    // Dead-work watchdog for the latched (no-probing) mode. The yield window
    // shuts probing off when few probes find contradictions, but that is
    // the wrong signal for a puzzle whose tree is mostly dead subtrees that
    // line solving alone discovers late: medium/3929 latches after a dry
    // stretch, then spends 89% of its 556k latched nodes in dead subtrees,
    // while probing throughout gives a 36k-node tree. Solution-dense trees
    // (hard/6689 2.2M solutions, medium/108 564k) are the ones where the
    // shut-off pays, and there almost every subtree is live. So while
    // latched, count completed branch subtrees as dead or live, and when a
    // window of 4096 is over 90% dead, turn probing back on for good.
    // The window and fraction are conservative on purpose: easy_small/4774
    // (195k solutions, 11% dead subtrees overall) un-latches at 50%/1024 or
    // 75%/1024 and loses 4x; at 90%/4096 it stays latched while 3929 still
    // goes 1.63s -> 0.27s (556k -> 116k nodes).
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

    // Benchmark hook: if NONOGRAM_MAX_NODES is set (>0), abort the search after
    // that many backtrack nodes. Lets pikachu-class never-terminating puzzles
    // be timed over a deterministic, fixed amount of work. 0 = unlimited
    // (normal).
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
        // In anytime mode skip_probing can never latch, so the whole yield
        // window is dead work on every probe -- skip it entirely.
        if (keep_probing || skip_probing || probing_pinned || g_no_skip) return;
        // Mirror picture.py: don't let yield-window disable probing until
        // we've already found multiple solutions.
        if (solutions_found < probing_min_solutions) return;
        // probe_outcome_sum is the window's running sum (re-summing the
        // window on every probe pair was 100 iterations per pair).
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

// ---------------------------------------------------------------------------
// Forward declarations.
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// solve_one_batch: returns (success, positions, values). On success==false,
// positions/values empty (caller must check success first).
// fully_solved bookkeeping: insert into pic.solved_{rows,cols} on the fly.
// ---------------------------------------------------------------------------

// 16 bytes so it comes back in two registers instead of through memory.
// n8 >= 0: fast path, `ded` points at n8 bytes of pos | val << 7 (n8 may be
// 0 with ded null). n8 == kLegacy: `ded` is a const std::vector<int>* of
// packed (pos,val) ints (null when empty).
struct BatchResult {
    static constexpr int kLegacy = -1;
    const void* ded;
    int n8;
    bool success;
};

// Materialize the line's cells: rows are contiguous in pic.pixels (no copy);
// columns are strided, so gather into a reusable thread_local buffer.
inline const std::int8_t* line_cells(int index, bool is_col, const Picture& pic, std::size_t& n) {
    const int W = pic.width();
    const std::int8_t* px = pic.pixels.data();
    if (is_col) {
        static thread_local std::vector<std::int8_t> col_buf;
        const int H = pic.height();
        col_buf.resize(static_cast<std::size_t>(H));
        // Hoist the thread_local base pointer into a local; otherwise the
        // compiler reloads col_buf.data() from TLS (fs:) on every iteration.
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

// The state cache's hash of one line (see SolveState::state_cache): the
// line's residual constraint on its unknown cells, not its content. A
// region's count depends on a line only through which fillings of its
// unknown cells the clue admits: a language, fixed by the clue DFA's state
// after the known prefix, the cells from the first to the last unknown and
// the states that accept the known suffix, and hashed in a form that keeps
// nothing else of them (language_hash). Keyed on the content, a region
// searched below two fillings of the cells around it was searched twice;
// keyed on the two state sets and the digits between them, it still was
// when the filled cells lay between unknown ones (hard/30532: 53,601 branch
// nodes against 89.5 million, 0.9 s against 183 s).
// The forward state set after the known cells [0, fu) and the backward set
// before the known cells [lu, n). Cell i is cells[i * stride]: a column is
// read in place (stride W).
// Pinned inline: the three instantiations are called from one place each
// (the width dispatch in residual_key), and the compiler's own choice flips
// with unrelated edits -- one build had residual_sweeps<1> out of line, at
// 12 arguments per call, easy_medium/12130 +1.6% (+111 million).
template <int NW>
__attribute__((always_inline))
inline void residual_sweeps(const LineAutomaton& spec, const std::int8_t* cells, std::size_t stride, std::size_t n,
                            std::size_t fu, std::size_t lu,
                            std::uint64_t* fwd, std::uint64_t* bwd) {
    // Per-cell-value mask tables, as in the line solver: the sweeps are
    // then branch-free on the (data-dependent) cell values.
    //   forward:  next = (cur & stay[v]) | ((cur << 1) & step[v])
    //   backward: prev = (cur & stay[v]) | ((cur & step[v]) >> 1)
    // The tables live in the spec (LineAutomaton::stay / step): built per call
    // on the stack they were 22 million instructions of easy_medium/12130's
    // 3.2 million calls.
    // A clue that fits a line of kMaxFastCells has at most that many
    // states plus two, so three words are the widest here.
    static_assert(NW <= static_cast<int>(LineAutomaton::kTableWords), "the spec's tables cover the fast widths");
    const auto& stay = spec.stay;
    const auto& step = spec.step;
    if (NW == 1) {
        // One word: two cells per step through the pair table
        // (LineAutomaton::pair), the odd cell alone. The cells swept are known
        // (before the first unknown, after the last), so a pair's index is
        // two bits. A cell cost ten instructions in the loop above; a pair
        // costs sixteen.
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

// The hash of the language a line's unknown cells still admit: the fillings
// of cells [fu, lu]'s unknowns that take the clue DFA from the state fwd
// (the one state the known prefix leads to) into bwd (the states that accept
// the known suffix). It is the hash of the minimal layered automaton of that
// language: from lu back to fu each live state (reachable from fwd, able to
// reach bwd) gets the hash of its two successors, a known cell passes its
// successor's hash on, and a state's index never enters. So two contents
// that leave the unknowns the same choices hash the same however the known
// cells between them are filled, which the cells' digits kept apart. For lines
// that BlockSpec takes, its language() does the same by clue block.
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
            // Ascending: a state's successors are itself and the next one,
            // so the layer is rewritten in place.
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

// The cells of a line that BlockSpec takes as sets, from its key.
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
// A language hash with the unknown cells it speaks of. Their cells_hash() can
// be taken off again, which leaves what the line's choices are wherever it lies.
template <int KW>
inline __m128i with_unknowns(__m128i x, const std::uint64_t* words) {
    const __m128i sd = _mm_set_epi64x(static_cast<long long>(0xD1310BA698DFB5ACULL), 0x2FFD72DBD01ADFB7LL);
    const Cells<(KW + 1) / 2> open = line_cells<(KW + 1) / 2, KW>(words).unknown;
    x = _mm_aesenc_si128(_mm_aesenc_si128(_mm_aesenc_si128(_mm_xor_si128(x, sd), sd), sd), sd);
    return _mm_xor_si128(x, cells_hash(open.w[0], KW > 2 ? open.w[(KW - 1) / 2] : 0));
}

// residual_key_miss for such a line.
template <int W, int KW>
inline __m128i block_key(const BlockSpec& spec, int n, const std::uint64_t* words) {
    const LineCells<W> c = line_cells<W, KW>(words);
    BlockSpec::Left<W> left;
    BlockSpec::Later later;
    spec.solve<true>(n, c.unknown, c.full, left, &later);
    return with_unknowns<KW>(later.language(), words);
}

// KW: the key word count, so the loops over the words fold for the common
// one-word case. Kept out of line: the instantiations inlined into
// residual_key made one 50 KB function that cost easy_medium/12130 0.9% more
// than the separate ones (measured both ways, 2026-09-24), and which shape
// the compiler picks flips with the instantiation's size.
template <int KW>
__attribute__((noinline))
__m128i residual_key_miss(const LineSpec& spec, const std::int8_t* cells, std::size_t stride,
                                      std::size_t n, const std::uint64_t* words) {
    constexpr int kw = KW;
    if (const int len = static_cast<int>(n); spec.blocks.takes(len))
        return BlockSpec::words(len) == 1 ? block_key<1, KW>(spec.blocks, len, words) : block_key<2, KW>(spec.blocks, len, words);
    // First and last unknown cell from the packed key.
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

// What a line adds to the state key: residual_key_miss with the line folded in.
inline __m128i line_share(__m128i seed, __m128i residual) {
    return _mm_aesenc_si128(_mm_aesenc_si128(_mm_xor_si128(residual, seed), seed), seed);
}

// The residual of a line_share.
inline __m128i unshared(__m128i seed, __m128i share) {
    for (int round = 0; round < 2; ++round)
        share = _mm_aesdeclast_si128(_mm_aesimc_si128(_mm_xor_si128(share, seed)), _mm_setzero_si128());
    return _mm_xor_si128(share, seed);
}

// Memo of residual_key_miss by line and content, direct-mapped: a sweep meets
// the same line contents over and over, and building a key takes some 300
// instructions (it was 57% of medium/38332's and 23% of hard/3867's). A slot
// is the line's KW key words, its seed's first word (0: empty) and the key.
// Resuming the builder's sweeps from the line's previous key was dropped with
// it: +-0.3% once most calls stop here.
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

// Solves a line that BlockSpec takes, given its key, into its slot. KEY: the
// words of a key of the puzzle, of which this line's cells take KW, or 0 to ask
// the table: a short line of a large board has more words than cells for them.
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

// Miss path, kept out of line so the hit path below stays small enough to
// inline into solve_lines' drain loop.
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
    // A column is read in place at stride W (no gather), and the line
    // solver takes its unknown mask from the packed key.
    const std::size_t W = static_cast<std::size_t>(pic.width());
    const std::int8_t* px = pic.pixels.data();
    const std::int8_t* line = is_col ? px + static_cast<std::size_t>(index) : px + static_cast<std::size_t>(index) * W;
    const std::size_t stride = is_col ? W : 1;
    const std::size_t line_n = is_col ? static_cast<std::size_t>(pic.height()) : W;
    // UNKNOWN is digit 2 (0b10) in the packed key, so the line has an
    // unknown cell iff some cell's high bit is set. A fully known line only
    // needs the forward validity check, not the backward sweep.
    std::uint64_t any = 0;
    for (int w = 0; w < pic.key_words; ++w) any |= key[w];
    const bool has_unknown = (any & kUnknownBits) != 0;
    LineSweepMemo* const memo = &g_line_memo[is_col ? static_cast<std::size_t>(pic.height()) + static_cast<std::size_t>(index)
                                                    : static_cast<std::size_t>(index)];
    solve_line_batch(line, stride, line_n, key, *spec.automaton, res, has_unknown, memo);
    return g_fast_cache.insert(key, tag, res);
}

// KW: the puzzle's key word count when known at compile time (1..4), else 0.
// h: hash of the line's (key, tag), computed by the caller.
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
    // Spilled deductions are rare (more than the slot's inline bytes):
    // a branch, not a select that loads the arena's base on every hit.
    const std::uint8_t* ded = s + hdr + 4;
    if (__builtin_expect(flags & kFlagSpilled, 0)) ded = g_fast_cache.arena() + load_u32(s + hdr + 4);
    return BatchResult{ded, n, true};
}

// ---------------------------------------------------------------------------
// write_intersection: apply the deduced positions/values to pic, marking
// the cross-direction dirty for any cells that go from UNKNOWN to a value.
//
// Every pixel transition UNKNOWN -> value is recorded into trail (linear cell
// index r*W + c). On revert, the caller truncates the trail and walks each
// recorded index back to UNKNOWN.
// ---------------------------------------------------------------------------

// Everything the per-cell loop touches lives in locals, and what is the
// same for every cell of the line is done once: the pixel and dirty-flag
// byte stores alias every object, so a value read through pic or the trail
// was reloaded after each of them (the width, the pixel, key, dirty and
// queue buffers, the key word count and the queue tail: eight loads per
// cell), the line's offsets were multiplied out per cell, unknown_count was
// decremented in memory per cell and each trail entry went through
// std::vector::push_back -- 54 instructions per settled cell, 12.6% of the
// hard/3867 budget. Now the trail grows once per line (no zeroing, no
// bounds check: see CellTrail::append) and is written through a pointer,
// the cross queue's tail is a local written back at the end (the queue
// never grows from its own side during the write), unknown_count is
// subtracted once, and the line's own key word and shift on the cross keys
// are computed once. KW and IS_ROW are compile-time (solve_lines' own
// parameters): a runtime key word count made the compiler version the loop
// on kw == 1 and spill, and most lines settle only a few cells, so the
// per-call cost matters as much as the per-cell cost.
template <int KW, bool IS_ROW, typename Iter, typename Pos, typename Val>
__attribute__((noinline))
void write_intersection_many(Iter first, Iter last, Pos pos_of, Val val_of,
                             int line_index, Picture& pic, Trail& trail);

// No UNKNOWN re-check anywhere below: the cache entry was computed for
// exactly the line's current content (that is its key), and the line DP
// only emits deductions for cells that are UNKNOWN in that content.
template <int KW, bool IS_ROW, typename Iter, typename Pos, typename Val>
inline void write_intersection_impl(Iter first, Iter last, Pos pos_of, Val val_of,
                                    int line_index, Picture& pic, Trail& trail) {
    if (last - first != 1) {
        write_intersection_many<KW, IS_ROW>(first, last, pos_of, val_of, line_index, pic, trail);
        return;
    }
    // One cell, the most common case: straight-line code that needs no
    // saved registers, where the loop below keeps ten values live and
    // spends 59 instructions per call on its frame and setup. (Inlining
    // it into the drain was measured: the drain's own live values spill
    // around it and the call's cost comes back as spills, +0.6% on
    // easy_medium/12130 for the 1-word drain, +1.5% on hard/3867 for the
    // 3-word one.) A straight-line two-cell path (18% of the calls on
    // hard/3867 at 1.5M nodes, 17% on easy_large/7382, 13% on 12130) was
    // measured 2026-09-26: written here it made the wrapper save six
    // registers before the count test, +0.4% on 3867 and +2.1% on 12130;
    // as its own function it saved 2.7 instructions per call, -0.06% on
    // 3867 and +0.25% on 12130 -- the loop's setup is what two cells
    // need as well.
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
    // This line's word and shift in the cross-direction keys.
    const std::size_t lw = KW == 1 ? 0 : li >> 5;
    // The line's base in pixels (rows are contiguous, columns strided by W),
    // in its own keys, and the cross direction's key base, dirty flags and
    // queue.
    const std::size_t W = static_cast<std::size_t>(pic.width());
    std::int8_t* const px = pic.pixels.data() + (IS_ROW ? li * W : li);
    std::uint64_t* own = (IS_ROW ? pic.row_keys : pic.col_keys).data() + li * kw;
    std::uint64_t* cross = (IS_ROW ? pic.col_keys : pic.row_keys).data() + lw;
    // One register each: left to itself the compiler keeps the key
    // vector's base and the line's word offset apart and adds them per
    // cell, and the two offsets were what the 2-word loop spilled.
    asm("" : "+r"(own), "+r"(cross));
    std::uint8_t* const dirty = (IS_ROW ? pic.col_dirty : pic.row_dirty).data();
    FifoQueue& queue = IS_ROW ? pic.col_queue : pic.row_queue;
    int* const qbuf = queue.data();
    int* qp = qbuf + queue.tail();  // one cursor, not a buffer and a tail
    // The trail entry's fixed half (trail_pack: row << 16 | col).
    const unsigned lpack = IS_ROW ? static_cast<unsigned>(line_index) << 16 : static_cast<unsigned>(line_index);
    // The cross key's xor for each value (see g_cross_xor): a load indexed
    // by the value instead of a shift, so the loop holds no shift count
    // and has a register for the cross word offset. Copied to the stack,
    // whose base is free to address; a pointer into the global table cost
    // a register and put two values per cell back on the stack.
    std::uint64_t xcross[2];
    std::memcpy(xcross, g_cross_xor.data() + 2 * li, sizeof xcross);
    // Not unrolled: most lines settle one or two cells, and the loop is
    // register-tight (the 3-word instantiation spilled three values per
    // cell when unrolled by two). Everything below is unsigned so that no
    // sign extension is emitted: the position is 7 bits and the value one.
#pragma GCC unroll 1
    for (; first != last; ++first, ++tp) {
        const unsigned pos = static_cast<unsigned>(pos_of(*first));  // the cell's index along this line
        // The value as a word, not a byte: val_of's byte type had the
        // compiler compute in 8 bits and widen again before the shift.
        const unsigned v = static_cast<unsigned>(val_of(*first));
        const std::size_t p = pos;
        // UNKNOWN ^ v with v in {EMPTY, FULL} = {0, 1}: 2 | v.
        const std::uint64_t x = v | 2u;
        px[IS_ROW ? p : p * W] = static_cast<std::int8_t>(v);
        // The key shift 2 * (pos & 31) is 2 * pos mod 64 (shl_mod64), and
        // 2 * pos is also the cross key's word offset when KW == 2.
        std::size_t pos2 = 2 * p;
        // Opaque, so the cross index below reuses the register rather
        // than recomputing the offset from pos with a copy and a shift.
        if (KW == 2) asm("" : "+r"(pos2));
        own[KW == 1 ? 0 : p >> 5] ^= shl_mod64(x, pos2);
        cross[KW == 2 ? pos2 : p * kw] ^= xcross[v];
        *qp = static_cast<int>(pos);
        // The flags are only ever 0 or 1 (every writer stores a literal),
        // so 1 - dirty is d ^ 1: a load and a xor, not a compare and a set.
        std::size_t d = dirty[p];
        asm("" : "+r"(d));  // as for v: the xor stays a word operation
        dirty[p] = 1;
        qp += d ^ 1;
        // A row entry is an add (one lea, pos stays live for the flags), a
        // column entry a shift and an or.
        *tp = static_cast<int>(IS_ROW ? lpack + pos : (pos << 16) | lpack);
        if (stamp) stamp_cell(IS_ROW ? line_index : static_cast<int>(pos),
                              IS_ROW ? static_cast<int>(pos) : line_index);
    }
    queue.set_tail(static_cast<std::size_t>(qp - qbuf));
    pic.unknown_count -= static_cast<int>(n);
}

// FAST: the deductions are the fast cache's packed bytes (bit 7 = value,
// bits 0-6 = position); else the legacy cache's encoded ints. Never inlined
// into the drain: as a template it was, and the drain loop's own locals
// (cache view, queue cursor, key and tag pointers) then spilled around the
// write -- the drain grew by more than the write saved.
template <bool FAST, int KW, bool IS_ROW>
__attribute__((noinline))
void write_intersection(const BatchResult& r, int line_index, Picture& pic, Trail& trail) {
    if (FAST) {
        const std::uint8_t* d = static_cast<const std::uint8_t*>(r.ded);
        write_intersection_impl<KW, IS_ROW>(d, d + r.n8,
                                            [](std::uint8_t b) { return static_cast<int>(b & 0x7F); },
                                            [](std::uint8_t b) {
                                                // A word copy behind a barrier: the compiler
                                                // otherwise shifts the byte in 8 bits and
                                                // widens the result again for the key xor.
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

// ---------------------------------------------------------------------------
// solve_lines: drain the appropriate dirty queue; on contradiction returns
// false, on success returns true.
// ---------------------------------------------------------------------------

// FAST: the fast line cache (vs the legacy string-keyed one); KW: the key
// word count when it is one of the fast cache's 1..4, else 0 (runtime).
template <bool FAST, int KW>
inline bool solve_lines(const std::vector<const LineSpec*>& mapped,
                        Picture& pic,
                        bool is_row,
                        Trail& trail) {
    auto& queue = is_row ? pic.row_queue : pic.col_queue;
    std::uint8_t* const dirty = (is_row ? pic.row_dirty : pic.col_dirty).data();
    // Draining rows changes only the current row's key and column keys
    // (and vice versa), so the next queued line's key is already what its
    // lookup will hash: it is hashed one line ahead, its slot prefetched
    // under this line's lookup and writes, and the hash handed on. On a
    // 90 x 69 count run the slot load was the top stall of the drain.
    const int kw = KW > 0 ? KW : pic.key_words;
    const std::uint64_t* keys = is_row ? pic.row_keys.data() : pic.col_keys.data();
    const std::uint64_t* tagrec = (is_row ? g_row_tag : g_col_tag).data();
    // The queue's cursor and the cache's geometry live in locals for the
    // drain: the dirty-flag and pixel byte stores below alias every object
    // in memory, so anything read through a pointer or a global would be
    // reloaded after each of them (eight loads per lookup on the 3-word
    // drain). The queue never grows during its own drain.
    // Hashing and prefetching two lines ahead instead of one (the hashes
    // in a register pipeline, each line hashed once) was measured
    // 2026-09-25: +0.5-0.9% instructions on every puzzle (the extra live
    // value spills) and cycles within noise on the shielded core, at 150k
    // and at 1.5M nodes of hard/3867 (medians -2.5% / +0.3%, best of
    // rounds +0.4% / +4.7%); drains average 2.6 lines. The direction-
    // switch prefetch below fetches a stale slot on 11% (3867) to 19%
    // (30532) of switches, so re-prefetching on the final key is not
    // worth a hash either.
    FastLineCache::View v = g_fast_cache.view();
    const int* qbuf = queue.data();
    std::size_t qh = queue.head();
    const std::size_t qt = queue.tail();
    std::uint64_t h = 0;
    if (FAST && qh < qt) h = g_fast_cache.hash_tm<KW>(keys + static_cast<std::size_t>(qbuf[qh]) * kw, tagrec[qbuf[qh]]);
    while (qh < qt) {
        const int index = qbuf[qh++];
        // Cleared per pop. Clearing the drained range after the loop
        // instead (to take the flag buffer out of the loop's live set) was
        // measured: the loop spilled as before and the epilogue loop was
        // vectorised into 130 more instructions of drain, +3.2% / +4.4% /
        // +3.7% on hard/3867, easy_medium/12130, easy_large/7382.
        dirty[index] = 0;
        std::uint64_t next_h = 0;
        if (FAST && qh < qt) {
            const int nx = qbuf[qh];
            next_h = g_fast_cache.hash_tm<KW>(keys + static_cast<std::size_t>(nx) * kw, tagrec[nx]);
            FastLineCache::prefetch<KW>(v, next_h);
        } else if (FAST) {
            // The last line of this direction: the other direction's first
            // queued line is hashed on its current key and its slot
            // prefetched under this line's lookup and write. This line's
            // write may still change that key (then a wrong slot was
            // fetched, at no cost to the result); the hash is recomputed
            // when that drain starts either way.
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

// Propagation to a fixpoint: drain rows and columns until neither queue
// holds a line. Returns false on a contradiction (a line with no valid
// filling), leaving the queues as they are for the caller's revert.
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

// The fast/legacy choice and the key word count are per puzzle; decided
// once per propagation, not per line, so the lookup's hash and key compare
// inside are straight-line code for 1 to 4 words (the fast cache's whole
// range) instead of loops with a runtime trip count (a 90 x 69 count run
// -10.7% instructions), and the drain loop itself stays inlined in the
// per-width instantiation instead of being called per queue.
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

// ---------------------------------------------------------------------------
// probe_cell: try setting (row, col) to val, drain queues. Returns
// (ok, pixels_filled). ok=false on contradiction, pixels_filled=0.
//
// Mutates pic in place under a trail and reverts every change before
// returning, regardless of which path is taken (RAII guard). Avoids the
// per-probe pic.copy() that dominated the hot path.
//
// Precondition: at entry, both queues are empty and all dirty bits are 0.
// (Holds because solve_real drains both queues before calling solve_backtrack,
// which calls probe_cell without touching the picture.)
// ---------------------------------------------------------------------------

struct ProbeResult {
    bool ok;
    int pixels_filled;
};

// What the probes of one pass at one node imply about each other. When
// probing A=v settled B=w without a contradiction, the propagation from
// B=w alone reaches a subset of that fixpoint (line propagation is
// monotone and the fixpoint is closed under it), so B=w is consistent and
// settles at most as many cells: the fill of the A=v probe bounds the
// fill of the B=w probe from above. The pass records, per (cell, value),
// the smallest such bound seen; a later probe whose bound is already below
// the best branch score so far cannot become the branch cell (its own
// fill is at most the bound) and cannot be forced (it is consistent), so
// it is skipped and the bound stands in for its fill in the comparisons
// below. The branch cell and the forced cells of the pass are unchanged;
// the node's tree is bit-for-bit identical. Only recorded for probes whose
// fill is below the best score (note_below), since a higher bound could
// only matter once the best grows past it and those probes carry the long
// trails that make recording cost what the skips save. Bounds hold for one
// board: a forced commit advances the generation (invalidate()).
struct ProbeBounds {
    // One word per (cell, value): the generation's complement in the high
    // half, the fill in the low half, so within the current generation the
    // smallest fill is the minimum word and note() is a branch-free min. An
    // empty word (all ones) never matches the generation (never 0).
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
    // The bound, or INT_MAX when no probe of this pass settled the cell to val.
    int bound(int row, int col, std::int8_t val) const {
        const std::uint64_t w = v[at(row, col, val)];
        return (w >> 32) == (stamp() >> 32) ? static_cast<int>(w & 0xFFFFFFFFu) : INT_MAX;
    }
};
std::uint64_t g_stat_probe_skips = 0;  // probes the bounds made unnecessary

// Returns the cells of the trail entries [first, last) to UNKNOWN, newest
// first: Picture::unset per cell with everything in locals. Per cell the
// member version reloaded the width, the key word count and the pixel and
// key buffers after the pixel byte store (36 instructions per cell in
// revert_branch's loop, five of them reloads).
// KW: the key word count when it is 1..4, else 0 (runtime). With one word
// every row and column index is below 32, so the word index and the
// shift's mask fold away (easy_medium/12130: 27.9 million reverted cells,
// 10.5% of the run in this loop).
// The key xors as loads from g_cross_xor by the cell's value instead of
// the shift were measured 2026-09-25: +0.35% on hard/3867 and hard/30532,
// +0.9% on easy_large/7382 (a live table base and the value's lea cost
// more than shlx). Restoring the keys from a snapshot of every line's
// key taken at the node instead of toggling per cell is not worth
// building: the copy scales with the line count (hard/3867: 159 lines
// of three words, about 720 instructions per node for the copy in and
// two restores, against 350 for its 27 reverted cells at 150k nodes),
// and a node's revert shrinks deeper in the tree.
template <int KW>
inline void unset_cells_t(Picture& pic, const int* first, const int* last) {
    const std::size_t W = static_cast<std::size_t>(pic.width());
    const std::size_t kw = KW > 0 ? static_cast<std::size_t>(KW) : static_cast<std::size_t>(pic.key_words);
    std::int8_t* const px = pic.pixels.data();
    std::uint64_t* const rk = pic.row_keys.data();
    std::uint64_t* const ck = pic.col_keys.data();
    while (last != first) {
        // Unsigned: the row is a logical shift with no sign extension after
        // it, and the shift counts go to shlx unmasked (shl_mod64) -- the
        // masks and the extension were 3 of the loop's 30 instructions.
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

// RAII guard that snapshots a small amount of Picture state at construction
// and restores pic to its entry state on destruction by walking the trail.
struct ProbeGuard {
    Picture& pic;
    Trail& trail;
    int saved_unknown_count;

    ProbeGuard(Picture& p, Trail& t)
        : pic(p),
          trail(t),
          saved_unknown_count(p.unknown_count) {
        // Precondition: queues empty, dirty all zero.
        assert(p.row_queue.empty() && p.col_queue.empty());
    }

    ~ProbeGuard() {
        // Walk trail in reverse and restore each cell to UNKNOWN. We bypass
        // Picture::set_pixel because it only adjusts unknown_count for the
        // UNKNOWN -> value direction.
        unset_cells(pic, trail.changed_cell_indices.begin(), trail.changed_cell_indices.end());
        pic.unknown_count = saved_unknown_count;

        // Drain any pending queue entries and clear their dirty flags.
        // (Anything in the queue has dirty[i] = 1 by construction; clearing
        // dirty for popped indices fully restores the empty/zero invariant.)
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
    // Reusable per-probe trail. probe_cell never nests (it calls only
    // solve_lines, which never probes), and the previous probe's ProbeGuard
    // already reverted every cell it touched, so we just clear the index buffer
    // and reuse its capacity — no per-probe heap allocation.
    static thread_local Trail trail;
    trail.changed_cell_indices.clear();
    // write_intersection appends unchecked (see CellTrail::append).
    trail.changed_cell_indices.reserve(static_cast<std::size_t>(pic.height()) * static_cast<std::size_t>(pic.width()));
    // A valid memo answers the probe (see ProbeMemo).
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

    // Apply the probe pixel (record on trail).
    pic.set_known(row, col, val);
    trail.changed_cell_indices.push_back(trail_pack(row, col));

    pic.mark_row_dirty(row);
    pic.mark_col_dirty(col);

    // No separate full-board validation pass: only the row+col just set can
    // be inconsistent (the board was consistent at probe entry), and both are
    // dirty, so solve_lines below re-solves them and reports any contradiction
    // via solve_line_batch's total==0. solve_check was a redundant O(H+W)
    // re-validation of every line on every probe.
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
        // Every cell this probe settled is bounded by its fill (see ProbeBounds).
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

// Implication-graph analysis of the current node's probe record (see
// g_debug_impl). Fills `forced` with (packed cell, value) pairs that every
// solution below this node must take; returns false when the node is dead.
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
    // Adjacency as CSR.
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
    // Tarjan SCC (iterative).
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
    // Tarjan numbers components in reverse topological order (a component is
    // completed after everything it reaches), so reach sets can be built in
    // component order 0..ncomp-1.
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

// ---------------------------------------------------------------------------
// solve_backtrack
// ---------------------------------------------------------------------------

// Helper: revert pic to the state captured at branch entry. Walks the trail
// from its current size back to `mark`, restoring each cell to UNKNOWN.
// Restores unknown_count and the solved-row/col sets from snapshots. Drains
// any leftover queue entries (clearing their dirty bits) so the picture
// is in a clean queues-empty / dirty-zero state, matching branch entry.
void revert_branch(Picture& pic,
                   Trail& trail,
                   std::size_t mark,
                   int saved_unknown_count) {
    // Entries below `counted` were subtracted from the per-line counts at a
    // branch node; add them back. Entries above it never were. Two loops
    // over the two ranges, newest first, instead of a test per entry.
    const int* tr = trail.changed_cell_indices.data();
    const std::size_t n = trail.changed_cell_indices.size();
    const std::size_t split = std::max(mark, std::min(n, trail.counted));
    if (g_memo_enabled && n > mark) memo_next_gen();  // a revert changes its lines too
    // The stamps and the per-line counts do not depend on the pixels, so
    // each range is unset in one pass (unset_cells) after its bookkeeping.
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

// Counts the current region by a row or column sweep. The direction that won
// last goes first (see kSweepAgain); a region that takes more is estimated in
// all four, and they take turns (see kSweepLoyal). With `trial` the sweep itself
// is on trial (see kTrialBelow): given up, it sets given_up and leaves the
// node as it found it.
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
    const std::uint64_t stop_at = trial ? first_node + static_cast<std::uint64_t>(kTrialCap * static_cast<double>(state.useful_work())) : ~0ULL;
    state.on_trial = trial;
    state.trials += trial;
    ++g_stat_race_roots;
    if (state.use_state_cache && g_fast_mode && !state.sweeper) make_sweeper(state, pic.key_words, mapped_rows, mapped_cols);
    SweeperBase* const sweeper = state.use_state_cache ? state.sweeper.get() : nullptr;  // probing makes one without the state cache too
    if (sweeper) sweeper->load(pic);
    // Sweeps in direction `dir` for at most `budget` nodes. True when the race
    // ends there: the sweep is finished, stopped or not wanted any more.
    bool result = true;
    double gain = 0;  // the share of the region it explored
    const auto ends = [&](int dir, double budget) {
        const std::uint64_t left = stop_at - std::min(stop_at, state.branch_nodes);
        state.race_limit = budget < static_cast<double>(left) ? state.branch_nodes + static_cast<std::uint64_t>(budget) : stop_at;
        state.sweep_dir = dir;
        const bool done = sweeper ? (state.crew ? state.crew->run(*sweeper, pic) : sweeper->run()) : solve_backtrack(mapped_rows, mapped_cols, pic, state, on_solution, trail);
        state.sweep_dir = -1;
        state.race_limit = ~0ULL;
        if (done) {
            state.sweep_pref = dir;
            state.last_sweep = static_cast<double>(state.branch_nodes - first_node);
            state.trials_won += trial;
            return true;
        }
        result = state.race_abort;
        if (!result) return true;
        state.race_abort = false;
        given_up = latched && !state.skip_probing;
        gain = (g_explored_mass - mass) / (scale * half_pow(static_cast<std::uint64_t>(depth)));
        // Back to the node the sweep started from.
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
    bool over = ends(state.sweep_pref, std::max<double>(g_sweep_race, rare() ? 0 : std::min(kSweepAgain * state.last_sweep, kSweepAgainMost)));
    double cost[4] = {};  // the nodes each direction is thought to take
    double spent = 0;  // those the last estimates took
    if (!over) {
        ++g_stat_race_ran;
        double least = trial ? static_cast<double>(stop_at - std::min(stop_at, state.branch_nodes)) / kSweepHopeless : HUGE_VAL;
        double best = HUGE_VAL;
        const std::uint64_t before = state.branch_nodes;
        if (state.crew) {
            state.crew->estimate(*sweeper, pic, {0, 1, 2, 3}, kSweepHopeless * least, SweeperBase::kSampled, cost);
            best = *std::min_element(cost, cost + 4);
        }
        for (int i = 0; i < 4 && !over && !state.crew; ++i) {
            const int dir = state.sweep_pref ^ i;
            if (sweeper) {
                // The estimates left would take more nodes than the best sweep so far.
                if (i > 0 && best * i < static_cast<double>((4 - i) * (state.branch_nodes - before))) {
                    cost[dir] = kSweepHopeless * best;
                    continue;
                }
                cost[dir] = sweeper->estimate(dir, kSweepHopeless * least);
            } else {
                if (i > 0) over = ends(dir, g_sweep_race);
                cost[dir] = g_sweep_race / std::max(gain, 1e-300);
            }
            least = std::min(least, cost[dir]);
            best = std::min(best, cost[dir]);
        }
        // The order of the lines, for the direction about to run (see kTuneFrom).
        if (sweeper && !over && best < HUGE_VAL) {
            if (!rare() && state.tuned > 0) {
                sweeper->untune();
                state.tuned = 0;
            }
            if (rare() && state.state_lookups >= kTuneAfter && best >= kTuneFrom && state.tuned * kTuneShare <= state.branch_nodes) {
                const std::uint64_t untuned = state.branch_nodes;
                const int dir = static_cast<int>(std::min_element(cost, cost + 4) - cost);
                const bool tuned = sweeper->tune(dir, kTuneSampled);
                state.tuned += state.branch_nodes - untuned;
                if (tuned) cost[dir] = sweeper->estimate(dir, HUGE_VAL);
            }
        }
        spent = static_cast<double>(state.branch_nodes - before);
    }
    static const SweepOdds odds[] = {SweepOdds(kSpread[0]), SweepOdds(kSpread[1]), SweepOdds(kSpread[2])};
    const int won = state.sweep_pref;
    cost[won] /= kSweepLoyal;
    const auto outrun = [&](int d) { return kSweepOutran * cost[d] * (d == won ? kSweepLoyal : 1); };
    double age[4] = {}, ran = 0;  // the nodes each direction, and all since the last estimates, have run
    std::size_t finer = 0;
    while (!over) {
        const auto due = [&](int d, double at) { return odds[finer](at, cost[d]); };
        int dir = 0;
        for (int d = 1; d < 4; ++d) if (due(d, age[d]) < due(dir, age[dir])) dir = d;
        double next = HUGE_VAL;
        for (int d = 0; d < 4; ++d) if (d != dir) next = std::min(next, due(d, age[d]));
        const double least = due(dir, age[dir]);
        const double left = trial ? static_cast<double>(stop_at - std::min(stop_at, state.branch_nodes)) : HUGE_VAL;
        if (least > left) {
            given_up = true;
            break;
        }
        // More samples take kFiner times the nodes of the last ones.
        const bool refines = sweeper && finer + 1 < std::size(odds);
        const double pays = kFinerPays * kFiner * spent;
        const bool worth = least > kFinerWorth * kFiner * spent;
        if (refines && ran >= pays && (worth || age[0] >= outrun(0) || age[1] >= outrun(1) || age[2] >= outrun(2) || age[3] >= outrun(3))) {
            const std::uint64_t before = state.branch_nodes;
            const std::size_t sampled = SweeperBase::kSampled * (finer == 0 ? kFiner : kFiner * kFiner);
            double best = left / kSweepHopeless;
            double was[4];
            for (int d = 0; d < 4; ++d) was[d] = due(d, age[d]);
            int order[] = {0, 1, 2, 3};
            std::sort(order, order + 4, [&](int a, int b) { return was[a] < was[b]; });
            const std::vector<int> near(order, std::find_if(order, order + 4, [&](int d) { return was[d] > kSweepFar * least; }));
            if (state.crew) state.crew->estimate(*sweeper, pic, near, kSweepHopeless * best, sampled, cost);
            for (const int d : near) {
                age[d] = 0;
                if (!state.crew) cost[d] = sweeper->estimate(d, kSweepHopeless * best, sampled);
                best = std::min(best, cost[d]);
                if (d == won) cost[d] /= kSweepLoyal;
            }
            ++finer;
            ran = 0;
            spent = static_cast<double>(state.branch_nodes - before);
            continue;
        }
        double until = std::max(age[dir] * kSweepStep, cost[dir] * kSweepFirst);
        while (due(dir, until) < kSweepHold * next) until *= kSweepStep;
        if (refines) until = std::min(until, std::max(age[dir] + std::max(pays - ran, 1000.0), worth ? 0 : outrun(dir)));
        // Without a table a sweep starts over.
        over = ends(dir, sweeper ? until - age[dir] : until);
        ran += until - age[dir];
        age[dir] = until;
    }
    state.on_trial = false;
    if (trial && given_up) {
        state.trial_spent += state.branch_nodes - first_node;
        state.solutions_found = solutions;
    }
    return result;
}

// Probes the cells until those left settle no more, on lines the engine takes.
// Whatever the order, that is the same board, so the cells likely to settle
// next come first (see ProbeOrder). kQuiet: the board is as it was, and
// SweeperBase::probed() has the fills of every cell.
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
        // depends on it. Instructions over eight sampling seeds:
        // medium/18297 -4.4%, hard/23210 level.
        const bool agree = f.agree && state.count_mode && state.used_backtrack;
        if (full && empty && !agree) {
            const int score = by_larger ? std::max(f.full, f.empty) : std::min(f.full, f.empty);
            if (score > best) { best = score; best_row = row; best_col = col; }
            i = after;
            continue;
        }
        if (agree) {
            sweeper.settle_agreed(pic, trail);
        } else {
            next.settled(i, W);
            state.mark_contradiction();
            // On the trail, so that a parent can revert it.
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

// The picture's row keys with none but the part's unknown cells so.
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
    // Benchmark abort: stop after node_limit backtrack nodes (return false
    // propagates as a stop signal, exactly like the --max callback). The
    // same path serves request_stop() (SIGTERM/SIGINT in main).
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

    // Per-row / per-col UNKNOWN counts, used as the "most constrained line"
    // signal in the composite sort key (lower => more constrained line).
    // Brought up to date from the trail entries pushed since the previous
    // branch node (see Trail); recounting them here by popcounting every
    // line key was 27% of the latched node on hard/6689.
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
        // The region's rows that still have unknowns (bucket 0 of the trail
        // is the rows without), not every row: the row-by-row sum was 34
        // million instructions of hard/3867 at 150k nodes.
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

    // Looked up before the split and the probing: a hit here saves both.
    StateTable::Key state_key{0, 0};
    const bool use_state_cache = state.use_state_cache;
    // Cleared when the node's size bucket is gated off, and in a part of a
    // region: another part of it can have the same lines. Its sweeps' states
    // go by its own cells.
    bool cache_this_node = use_state_cache && state.part == nullptr;
    SmallTimer small_timer(n_unknown);
    int nb = 0;  // node-size bucket: log2 of the unknown cells
    // The node-size bucket is log2 of the unknown cells (it was a shift
    // loop: hard/3867 at 1.5M nodes, 34 million instructions).
    nb = std::min(63 - __builtin_clzll(static_cast<std::uint64_t>(n_unknown)), SolveState::kScBuckets - 1);
    if (cache_this_node && state.sc_off[nb]) {
        // Gated off: no key, no lookup, no store (the trail's dirty lists
        // keep accumulating and are applied at the next node that needs
        // the key). Sample again after a stretch, the tree changes.
        cache_this_node = false;
        if (++state.sc_skipped[nb] >= SolveState::kScResample) {
            state.sc_off[nb] = false;
            state.sc_skipped[nb] = 0;
        }
    }
    // Work is measured in branch nodes: the entry's work byte holds what
    // its subtree cost, which is what a hit saves. It was measured in
    // cycles (rdtsc at entry, after the lookup and at the insert), which
    // cost 28 cycles a read on this machine and do not overlap, 0.8% of
    // hard/3867 at 1.5M nodes; and the trees of the puzzles whose table
    // evicts (least work first) were not reproducible between two runs of
    // one binary. Node counts make the eviction order, and so the tree,
    // the same on every run.
    const std::uint64_t nodes_at_entry = state.branch_nodes;
    // No node comes to the root's state again. Nine in ten of the puzzles that
    // propagation leaves open are solved there, by probes, and need no key at all.
    const bool at_root = cache_this_node && state.branch_depth == 0 && region == nullptr;
    const auto take_key = [&] {
        if (!g_key_memo_ready) reset_key_memo(kw);
        // The key combines one 128-bit hash per line with unknowns (a sum,
        // so the order of lines does not matter). Each line's contribution (its hash, or zero once it has
        // no unknowns) and their whole-grid combination are kept in
        // SolveState and updated here for the lines the trail flagged since
        // the last node, so a node pays for its changed lines only: the
        // multiply chain over every line cost 10810 +36% cycles per node,
        // this +4%. A region search combines the region's lines explicitly.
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
                // The column read in place (stride W), not gathered.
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
        // The region's key is the grid key over the region's lines (see
        // SolveState::region_key); both are kept by the deltas above.
        state_key = region ? StateTable::normalize(rgk.a, rgk.b) : StateTable::normalize(gk.a, gk.b);
        // The lookup itself follows the split detection below, so the
        // table's cache misses overlap with that scan. The lookup first,
        // so that a hit skips the scan, was measured 2026-09-26: 39% of
        // the lookups hit on hard/3867 at 1.5M nodes, instructions -1.1%
        // there and -3.3% on hard/30532, but cycles +1.4% and +1.2% by
        // paired rounds; the scan is what hides the table's latency.
        state.state_cache.prefetch(state_key);
    };
    if (cache_this_node && !at_root) take_key();
    // What a child's subtree records above this mark is undone after the
    // child's cells are reverted (see SolveState::key_undo). With the node's
    // lines all up to date here, the revert leaves nothing dirty; a node
    // gated off the cache leaves its dirty lines dirty, and a restored
    // value is then flagged again since it may predate them.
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
            // Every restored line returns to its value at the mark, so the
            // grid key does too: copied back rather than re-derived per
            // entry (hard/30532: the entry loop was 3% of its cycles).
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
    const bool splits_lines = state.count_mode && use_state_cache && g_fast_mode;
    if (state.count_mode) {
        // Split the region's unknown cells into independent regions: rows
        // and columns joined by an unknown cell. More than one means the
        // count is the product of the regions' counts, each found by the
        // same search restricted to that region's rows.
        //
        // Connected components by closure over the packed row keys: a
        // component grows from its lowest row by OR-ing the unknown bits of
        // every row it reaches into a column mask and sweeping the remaining
        // rows for one that shares a column with the mask, until a sweep
        // adds nothing. Word operations per row per sweep, and the common
        // single-region node ends after the sweep that empties the row set.
        // A union-find over every unknown cell (two finds per cell) was 30%
        // of the branch node on easy_small/4774. The component's root is its
        // lowest row, and components are found in ascending order of that
        // row, which is the order the old row scan first met each root.
        // Growing a component by alternating steps over rows and columns
        // instead (the reached rows' unknown columns from the row keys, the
        // new columns' unknown rows from the column keys, compressed to row
        // bits), so that each key is read once, was measured 2026-09-25:
        // the sweeps here average about two passes, and reading every
        // column key costs what the second pass did -- hard/30532 -4.0%
        // instructions, hard/3867 +1.0%, easy_medium/12130 +2.2% (it loses
        // the one-word path below), easy_large/7382 -0.1%.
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
        // A region search keeps its own rows: the region bitset, a word
        // at a time (it was a membership test per row with unknowns,
        // hard/3867 at 1.5M nodes: 180 million instructions, 0.9%).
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
        // Component i's rows as a bitset at comp_rows[i * row_words ..]; a
        // per-row root array needed an H-wide fill at every node.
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
            // store the first read here waited on (14% of medium/38332's cycles).
            for (int wd = 0; wd < row_words; ++wd) comp_rows.push_back(wd == wd0 ? 1ULL << (r0 & 63) : 0);
            std::uint64_t* comp = comp_rows.data() + static_cast<std::size_t>(roots) * row_words;
            ++roots;
            bool grew = true;
            if (kw == 1) {
                // One key word per row: the column mask is a register and
                // the join test one and. The runtime-count word loops
                // below cost easy_medium/12130 (every row one word) 60 of
                // the closure's 180 million instructions.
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
                // Two key words per row (33 to 64 columns): both mask words
                // in registers, the join test two ands and an or. The
                // runtime-count loops below cost hard/30532 (50 x 50) about
                // 50 instructions per row visited, 8% of its instructions.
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
                // Three words (65 to 96 columns), likewise.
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
        // Nor do parts of it that only share lines need each other. Instructions
        // over eight sampling seeds: hard/3867 11.5G to 7.2G, partially_solved/29433
        // 24G to 1.0G (the smallest part first: 7.8G and 1.2G). Regions down to
        // 60 cells too: five more puzzles have parts there, all of few nodes.
        // Looked for before a trial and before a branch alone, as most boards
        // are solved by probes, which restart the node with each pass.
        std::vector<RegionPart> parts = std::exchange(state.parts, {});
        const bool on_trial = !state.skip_probing && state.sweep_dir < 0 && state.branch_depth > 0 && n_unknown > g_sweep_below && n_unknown <= g_trial_below
            && state.useful_work() >= std::max(kTrialStart, state.trial_spent);
        if (on_trial && roots == 1 && splits_lines && parts.empty()) {
            if (!state.sweeper) make_sweeper(state, kw, mapped_rows, mapped_cols);
            parts = state.sweeper->parts(pic);
        }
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
            // Each region search below sums its leaves to this node's whole
            // share of the search space, so k regions would add it k times;
            // the share is restored once when the split completes.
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
                // A region seen before (the branch cell's lines split it
                // off, so it is the same under both branch values) is a
                // state-cache hit at the region search's root node: the
                // key there is the region's lines, exactly this region.
                const std::uint64_t* comp = comps.data() + static_cast<std::size_t>(region_index) * row_words;
                state.region_row.assign(static_cast<std::size_t>(H), 0);
                for (int r = 0; r < H; ++r) state.region_row[static_cast<std::size_t>(r)] = static_cast<char>((comp[r >> 6] >> (r & 63)) & 1);
                state.region_bits.assign(comp, comp + row_words);
                // The region's key and columns (SolveState::region_key): the
                // rows' contributions, and the columns any of them has an
                // unknown in, from the lines' current values -- the same
                // values the search's first node starts its deltas from.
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
        if (on_trial) {
            bool given_up = false;
            const bool go_on = race_sweeps(mapped_rows, mapped_cols, pic, state, on_solution, trail, true, given_up);
            if (!given_up) return go_on;
            state.result = 0;
        }
        if (state.skip_probing || state.on_trial || (n_unknown <= g_sweep_below && state.branch_depth > 0)) {
            bool given_up = false;
            if (state.sweep_dir < 0) {
                const bool go_on = race_sweeps(mapped_rows, mapped_cols, pic, state, on_solution, trail, false, given_up);
                if (!given_up) return go_on;
                state.result = 0;
            }
            if (!given_up) {
            // The first unknown cell in the sweep's direction. cm holds the
            // columns of the one component.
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


    // Neighbor score: count of filled (non-UNKNOWN) orthogonal neighbours,
    // out-of-bounds counting as 1. Read from the packed row keys, whose
    // unknown bits the scans below already walk: for the unknown cell at
    // odd bit `bit` of row r's word w, the up and down neighbours are the
    // same bit of the rows above and below, the left and right neighbours
    // the bits two below and above (carried in from the adjacent words at
    // the word edges). A neighbour outside the picture reads 0, i.e.
    // filled, as before; the key bits past the last column are 0. Four
    // shifts per cell instead of four pixel loads with bounds tests
    // (easy_medium/12130: 163 million instructions, 2.1%).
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

    // Composite key: ascending line_constraint (uir[r] + uic[c]), then
    // descending neighbor, compared as the pair (line_constraint, -neighbor)
    // so std::less gives the desired order (a larger neighbor wins ties).

    if (sweeping) {
        // The sweep chose the cell above.
    } else if (state.skip_probing || (g_small_noprobe > 0 && n_unknown <= g_small_noprobe && state.branch_depth > 0)) {
        // Pick the unknown cell with the smallest composite key (most-
        // constrained line; tie-broken by highest neighbor score). Single
        // row-major scan, no coords/scores arrays materialized.
        // The winner is the row-major-first cell with the minimum key, and a
        // cell in a row with k unknowns has line_constraint >= k + min_uic
        // (min_uic = smallest unknown count of any column that still has
        // unknowns). So rows are visited by increasing k from the trail's
        // buckets, each row scanned once for its best cell, and the walk
        // stops at the first k whose bound exceeds the best key found. Rows
        // the old full scan would have picked from all have bound <= that
        // key, so they are all visited; ties on the key go to the smaller
        // row, then the smaller column, which is the row-major-first cell.
        std::pair<int, int> best_key;
        bool have = false;
        int min_uic = 1;
        while (trail.col_hist[static_cast<std::size_t>(min_uic)] == 0) ++min_uic;
        const int words = trail.row_words;
        // The columns by unknown count as digit masks in the row keys'
        // layout: cum[t] marks the columns with 1..t unknowns. A row with
        // k unknowns can only better or tie the best key in a column with
        // at most best - k unknowns, so its cells are masked to those
        // before they are walked: hard/30532's nodes walked 134 cells and
        // rejected most on the line constraint alone.
        // Built only for a large node: a small one (a region of a few
        // rows, or the NONOGRAM_SMALL_NOPROBE latch) walks fewer cells than the
        // masks cost (hard/3867: 3 rows and 10 cells per scan).
        // Accumulating the levels on demand (the walk asks for best - uir)
        // instead of the prefix over every level was measured 2026-09-25:
        // hard/30532 +0.3% -- the walk reaches nearly every level, and
        // the demand loop costs per row. Taking the maximum in the fill
        // pass with the table sized for H levels: +0.08%, the zeroing
        // costs what the pass did. Building a word's neighbour
        // masks at the first cell that needs its score instead of per
        // word walked: +0.2%, most words walked score a cell.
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
                    // Per row, not the bucket word masked by the region
                    // bitset: the mask ran for every empty bucket word
                    // too, +0.2% on hard/3867 at 1.5M nodes (2026-09-26).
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
                            // The key is (line constraint, -neighbours) in
                            // lexicographic order, so a cell whose line
                            // constraint alone loses needs no neighbour
                            // count.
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
        // Collect unknown coords in row-major order (matches np.argwhere order)
        // with a single-int sort key encoding the composite ordering: ascending
        // line_constraint, then descending neighbor (0..4). enc = lc*5 + (4-nb)
        // is order-equivalent to the (lc, -nb) pair, and its range is tiny, so a
        // stable counting sort (O(n), no merge buffer / comparator indirection)
        // replaces the O(n log n) stable_sort while producing the identical order.
        static thread_local std::vector<std::pair<int, int>> unknown_coords;
        static thread_local std::vector<int> enc;
        // Enumerate the unknown cells from the packed row keys (same
        // row-major, ascending-column order as a cell scan): each set bit of
        // key & kUnknownBits is an unknown cell at column 32*w + bit/2.
        unknown_coords.clear();
        enc.clear();
        unknown_coords.reserve(static_cast<std::size_t>(n_unknown));
        enc.reserve(static_cast<std::size_t>(n_unknown));
        int max_enc = 0;
        // The rows in ascending order from the region's bitset (a search
        // without regions: every row), less the rows without unknowns.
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
        double best_score = -HUGE_VAL;     // NONOGRAM_BRANCH_K experiment only
        bool have_best = false;
        // Forced cells are committed in place and the pass continues; the
        // node restarts once at the end of a pass that committed anything
        // (see the restart below), not once per forced cell.
        bool committed = false;
        const std::int8_t* pxs = pic.pixels.data();
        if (g_debug_impl) { g_impl_rec.clear(); g_impl_off.clear(); }

        // A probe whose bound (ProbeBounds) is below the best score so far
        // is consistent and cannot become the branch cell, so it is skipped
        // and the bound stands in for its fill. The NONOGRAM_BRANCH_K score
        // needs both real fills and the NONOGRAM_ANYTIME_TB experiments read
        // the loser's fill on a tie, so the skip is off in those; it is on in
        // the shipped min-balanced and anytime-max orders.
        static thread_local ProbeBounds bounds;
        const bool skip_ok = !g_no_probe_skip && state.balance_k <= 0.0 && g_anytime_tb == 0;
        // Lines the engine takes are probed there; probe_cell serves the rest
        // and the stats build's experiments that read its trail.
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
                // The memo pair (one line) of a cell four probes ahead.
                const auto& nx = unknown_coords[static_cast<std::size_t>(order[oi + 4])];
                __builtin_prefetch(&g_memo[static_cast<std::size_t>(nx.first) * W + nx.second]);
            }
            if (pxs[row * W + col] != UNKNOWN) continue;  // settled by an earlier commit this pass
            // Each value is skipped only when a bound proves it consistent
            // (bound set) AND below the best score. A skipped value is never
            // a contradiction, so the "exactly one probe contradicts" test
            // that forces a cell, and the "both contradict" test that kills
            // the node, both see the same outcomes a full probe would: the
            // strategy label and the tree are unchanged. In particular, a
            // contradicting FULL never lets EMPTY be assumed consistent --
            // that would mark a contradiction on a node that is merely dead.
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
                // Forced commit: record the pixel on the trail so a parent
                // backtrack frame can revert it if its own branch fails, then
                // propagate in place and keep probing the remaining cells.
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

            // Branch-cell score. The search is exhaustive, so what matters is
            // the size of BOTH subtrees: scoring a cell by the smaller of its
            // two propagations (a balanced split) shrinks the tree far more
            // than scoring by the larger one -- 9-Dom (webpbn 8098) 116k ->
            // 5.3k nodes, extreme/6574 102k -> 2.5k, the corpus -63%. Sum,
            // product and Wu et al.'s Min-logd (min plus a log asymmetry
            // bonus) were all measured worse.
            // Ties on the min go to the cell whose OTHER probe fills the
            // least, i.e. the more balanced pair: 9-Dom 5,340 -> 3,232 nodes,
            // 6574 2,508 -> 154, easy_large/5281 6,776 -> 1,375, no puzzle
            // in the corpus worse by more than 7 nodes, counts and strategy
            // labels unchanged. Preferring the imbalanced pair instead gives
            // 8,114 / 10,305.
            // Not shipped: a score that falls with the distance from the cell
            // settled last (easy_large/27174 -19% instructions at best,
            // medium/18297 ten times as many); the best of the cells probed
            // when half or a third of them in ProbeOrder settled nothing, or of
            // those and the 8 or 32 best of the parent (instructions from half
            // to five times, by puzzle and setting, no setting better overall).
            // Anytime mode is the exception: on an enumeration that never
            // finishes the objective is solutions per second, and the
            // greedy max (deepest dive first) delivers them 11% faster on
            // pikachu, so it keeps max with first-found ties.
            const int f = full_res.pixels_filled, e = empty_res.pixels_filled;
            const int lo = std::min(f, e), hi = std::max(f, e);
            bool better;
            const bool max_order = state.keep_probing || g_branch_max;
            if (max_order) {
                better = hi > best_pixels;
                if (g_anytime_tb == 1) better = better || (hi == best_pixels && lo > best_lo);
                if (g_anytime_tb == 2) better = better || (hi == best_pixels && lo < best_lo);
            } else if (state.balance_k > 0.0) {
                const double sc = state.balance_k * lo - hi;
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
            // Deferred restart. Forcedness is monotone in the board, so the
            // set of cells committed by "commit every forced cell found in a
            // pass, then re-pass" is the same closure the old per-cell
            // restart reached, and the final pass commits nothing, so every
            // score the branch choice sees is fresh: the tree is identical,
            // with one restart per pass instead of one per forced cell
            // (9-Dom: 6.0M -> 4.0M probes for the same 5,340 nodes).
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
        // Search area at the first branch, after root propagation and
        // probing settled all they can: unknown cells, and the number of
        // clue placements still consistent with each line, as log2 of the
        // product over rows and over columns (min of the two bounds the
        // number of grids the search can visit).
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
    // STATE_CACHE: the region's state is its rows with unknowns (with their
    // packed keys) plus the columns those rows have unknowns in; a region
    // row's known cells are in its key, so the key determines the count.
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

    // Iterative two-branch loop, no pic.copy(). Each branch records a trail
    // mark + small snapshot, applies the branch pixel, recurses, then on
    // normal return reverts pic to the entry state for the next branch.
    // On stop signal (solve_real returns false) we propagate immediately
    // without reverting — the caller is aborting, pic state is no longer
    // observed.
    u128 subtree_total = 0;
    for (int branch = 0; branch < 2; ++branch) {
        const std::int8_t val = (branch == 0) ? first_val : second_val;

        const std::size_t mark = trail.changed_cell_indices.size();
        const int saved_unknown_count = pic.unknown_count;

        // Apply the branch pixel (record on trail).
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
        g_counted_so_far += state.result;  // a finished child; taken back when this node returns its own total
        // A child that branched has already accounted for its own subtree
        // through its children; only a leaf child is added here.
        if (g_explored_mass == mass_before) g_explored_mass += half_pow(static_cast<std::uint64_t>(state.branch_depth) + 1) * g_mass_scale;
        // The insert below touches the key's two windows, evicted from the
        // caches by the subtree; start fetching them under the last revert.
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
        // Count mode has the exact subtree count; the solution counter
        // misses region leaves and state-cache hits, and a hit subtree
        // read as dead made the watchdog pin probing on (10810: 32 probes
        // per node instead of 12, 15% behind the no-cache run at 60 s).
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

// ---------------------------------------------------------------------------
// solve_real
// ---------------------------------------------------------------------------

bool solve_real(const std::vector<const LineSpec*>& mapped_rows,
                const std::vector<const LineSpec*>& mapped_cols,
                Picture& pic,
                SolveState& state,
                const OnSolution& on_solution,
                Trail& trail) {
    // Drain all dirty lines first (this both propagates and validates every
    // changed line via solve_line_batch's total==0). The board was consistent
    // on entry except for the freshly-dirtied lines, so this fully validates
    // it — replacing the old redundant solve_check full-board pass. The
    // is_solved() callback must come AFTER this drain so an invalid completing
    // assignment is rejected (solve_lines returns false) rather than accepted.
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

// One Knuth dive: descend a single random root-to-leaf path, accumulating the
// product of viable-branch counts. Returns that weight if the path reaches a
// full solution, 0.0 if it dead-ends. Mutates pic in place (no backtracking;
// the caller discards pic after each dive).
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

        // Pick the most-constrained unknown cell (fewest unknowns in row+col).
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

        // Count viable values via lookahead probes (each reverts pic).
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

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

namespace {
// The LineSpecs of a puzzle, one per clue. A line solve depends only on
// (content, clue), not on which row/col it is, so same-clue lines can share a
// LineSpec and therefore share line-cache entries -> smaller working set,
// fewer misses. Reserved to its upper bound so that the addresses (used as
// stable cache-key identities) never move.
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
    // The lines' specs.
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

void solve(const std::vector<std::vector<int>>& rows,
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
    // The stats build's NONOGRAM_BRANCH_K knob is the same switch, for
    // bench/nodes.py.
    state.balance_k = g_branch_k_set ? g_branch_k : balance_k;
    Trail trail;
    // Every cell at most once on the trail, and write_intersection appends
    // unchecked (see CellTrail::append): reserve the whole picture.
    trail.changed_cell_indices.reserve(static_cast<std::size_t>(H) * static_cast<std::size_t>(W));
    state.count_mode = count_mode;
    state.use_state_cache = count_mode && !g_no_state_cache && std::max(H, W) <= kMaxFastCells;
    // Nine in ten puzzles need no more than propagation, and take 5% fewer cycles
    // from start to end of the process without this, and 16% without the line
    // table. Not shipped: the heap's first pages faulted in at once (level), and
    // the program's code (+2%).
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
    (void)solve_real(mapped_rows, mapped_cols, pic, state, on_solution, trail);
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
        // Priority: BACKTRACK > CONTRA > BASIC. Mirrors SolveState.get_strategy()
        // in picture.py.
        if (state.used_backtrack) {
            *out_strategy = Strategy::BACKTRACK;
        } else if (state.used_contradiction) {
            *out_strategy = Strategy::CONTRA;
        } else {
            *out_strategy = Strategy::BASIC;
        }
    }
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
    for (long d = 0; d < n_dives; ++d) {
        Picture pic(H, W);
        Trail trail;
        // write_intersection appends unchecked (see CellTrail::append).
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
