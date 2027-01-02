#pragma once
#include <x86intrin.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"  // 64-byte vectors stay inside this header

// A set of a line's cells, or of the boundaries between them, in W words.
template <int W>
struct Cells {
    std::uint64_t w[W] = {};
    static Cells below(int n) { Cells c; for (int i = 0; i < W; ++i) c.w[i] = ~0ULL; return c.below_only(static_cast<unsigned>(n)); }
    // Built in registers: a set changed word by word in memory and then read as
    // one vector waits for the store queue.
    static Cells only(int i) {
        Cells c;
        c.w[0] = W == 1 || i < 64 ? 1ULL << (i & 63) : 0;
        if (W == 2) c.w[W - 1] = i < 64 ? 0 : 1ULL << (i & 63);
        return c;
    }
    bool any() const { std::uint64_t o = 0; for (const std::uint64_t x : w) o |= x; return o != 0; }
    int first() const { return W == 1 || w[0] != 0 ? __builtin_ctzll(w[0]) : 64 + __builtin_ctzll(w[W - 1]); }
    int last() const { return W == 1 || w[W - 1] == 0 ? 63 - __builtin_clzll(w[0]) : 127 - __builtin_clzll(w[W - 1]); }
    int count() const { int n = 0; for (const std::uint64_t x : w) n += __builtin_popcountll(x); return n; }
    bool has(int i) const { return (w[W == 1 ? 0 : i >> 6] >> (i & 63)) & 1; }
    void add(int i) { w[W == 1 ? 0 : i >> 6] |= 1ULL << (i & 63); }
    Cells below_only(unsigned n) const {
        Cells c;
        c.w[0] = _bzhi_u64(w[0], n);
        if (W == 2) c.w[W - 1] = _bzhi_u64(w[W - 1], std::max(n, 64u) - 64);
        return c;
    }
#define EACH_WORD(op) Cells c; for (int i = 0; i < W; ++i) c.w[i] = op; return c
    friend Cells operator&(const Cells& a, const Cells& b) { EACH_WORD(a.w[i] & b.w[i]); }
    friend Cells operator|(const Cells& a, const Cells& b) { EACH_WORD(a.w[i] | b.w[i]); }
    friend Cells operator^(const Cells& a, const Cells& b) { EACH_WORD(a.w[i] ^ b.w[i]); }
    Cells minus(const Cells& b) const { const Cells& a = *this; EACH_WORD(a.w[i] & ~b.w[i]); }
#undef EACH_WORD
};

// The line solver for lines of up to 126 cells, by clue block instead of by cell,
// with a word for a set of cells or of boundaries between cells (LineSpec and
// solve_line_batch in lines.hpp serve the other lines). W: 1 for lines of up to 62
// cells, else 2.
struct BlockSpec {
    static constexpr int kMaxCells = 126;
    static constexpr int kMaxBlocks = 64;
    static constexpr int words(int n) { return n <= 62 ? 1 : 2; }
    // The lengths, then zeros: a load of eight from any block on stays inside.
    // In bytes and apart with those of the other clues, for fewer page faults.
    const unsigned char* len = nullptr;
    int blocks = 0;
    int longest = 1;
    // solve() takes the clue: not one that fits no such line, nor one with a 0
    // beside other blocks, which the automaton reads as a wider gap, nor a
    // block a shift of one word cannot pass.
    bool usable = false;

    // The zeroed bytes that a clue takes for len and before_.
    static std::size_t room(const std::vector<int>& clue) { return 2 * clue.size() + 9; }

    BlockSpec() = default;
    BlockSpec(const std::vector<int>& clue, unsigned char* room) : len(room), before_(room + clue.size() + 8) {
        if (clue.size() == 1 && clue[0] == 0) usable = true;
        if (usable || clue.size() >= kMaxBlocks) return;
        int at = 0;
        for (const int c : clue) {
            if (c <= 0 || c > 62 || at + c > kMaxCells) return;
            longest = std::max(longest, c);
            packed_ |= ((Bits{1} << c) - 1) << at;
            room[blocks] = static_cast<unsigned char>(c);
            room[clue.size() + 8 + static_cast<std::size_t>(++blocks)] = static_cast<unsigned char>(at += c + 1);
        }
        usable = true;
    }
    bool takes(int n) const { return usable && n <= kMaxCells; }
    // The cells x of a line of n from its other end.
    template <int W>
    static Cells<W> turned_about(const Cells<W>& x, int n) { return shr(reverse(x), 64 * W - n); }

    // open: the unknown cells both FULL and EMPTY in some filling. full: those
    // FULL in one.
    template <int W>
    struct Left { Cells<W> open, full; };

private:
    __extension__ typedef unsigned __int128 Bits;
    typedef std::uint64_t Lanes __attribute__((vector_size(64)));
    typedef std::uint64_t Pair __attribute__((vector_size(16)));
    template <int W, class V = Lanes>
    struct Wide { V w[W]; };
    // A set for each block, a word at a time.
    template <int W>
    struct Column {
        alignas(64) std::uint64_t v[W][kMaxBlocks + 8];
        Cells<W> get(int j) const { Cells<W> c; for (int w = 0; w < W; ++w) c.w[w] = v[w][j]; return c; }
        Wide<W> load(int j) const { Wide<W> c; for (int w = 0; w < W; ++w) c.w[w] = BlockSpec::load(v[w] + j); return c; }
        void store(int j, const Wide<W>& c) { for (int w = 0; w < W; ++w) __builtin_memcpy(v[w] + j, &c.w[w], 64); }
    };
    // What language() takes, of a line cut to W words.
    template <int W>
    struct Choices { const unsigned char* len; int blocks; Cells<W> open, full; Column<W> starts; };

public:
    // A solved line's language(), worked out only if it is wanted.
    class Later {
    public:
        __m128i language() const { return words_ == 1 ? BlockSpec::language(one_) : BlockSpec::language(two_); }

    private:
        friend struct BlockSpec;
        template <int W>
        Choices<W>& choices() { words_ = W; if constexpr (W == 1) return one_; else return two_; }
        int words_ = 1;
        Choices<1> one_;
        Choices<2> two_;
    };

    // The members of x, a part of `of`, by their places in it.
    template <int W>
    static Cells<W> ranks(const Cells<W>& x, const Cells<W>& of) {
        Cells<W> c;
        c.w[0] = _pext_u64(x.w[0], of.w[0]);
        if (W == 2) {
            const Bits far = Bits{_pext_u64(x.w[W - 1], of.w[W - 1])} << __builtin_popcountll(of.w[0]);
            c.w[0] |= static_cast<std::uint64_t>(far);
            c.w[W - 1] = static_cast<std::uint64_t>(far >> 64);
        }
        return c;
    }

    // The cells at which another part of the line begins: each a blank in every
    // filling, with the same blocks before it, so that the choices on either
    // side stay whatever the other side holds.
    template <int W>
    Cells<W> cuts(int n, const Cells<W>& unknown, const Cells<W>& known_full) const {
        Left<W> left;
        Later later;
        if (!solve<true>(n, unknown, known_full, left, &later) || !left.open.any()) return Cells<W>{};
        return later.words_ == 1 ? cuts<W>(later.one_, left.open.first()) : cuts<W>(later.two_, left.open.first());
    }

    // False when no filling fits. With LANGUAGE, `later` is set when a cell is
    // open.
    template <bool LANGUAGE, int W>
    bool solve(int n, const Cells<W>& unknown, const Cells<W>& known_full, Left<W>& left, Later* later = nullptr) const {
        int k = blocks;  // the blocks left to place
        if (W == 2) {
            // The known cells up to the last EMPTY one before the first unknown
            // cell, and from the first EMPTY one after the last, leave a line
            // of their own between them, mostly one of a single word (cutting
            // one-word lines too: +2 to +16% cycles).
            const Cells<W> known_empty = Cells<W>::below(n).minus(unknown | known_full);
            int lo = n, hi = n;
            if (unknown.any()) {
                const Cells<W> before = known_empty.below_only(static_cast<unsigned>(unknown.first()));
                const Cells<W> after = known_empty.minus(Cells<W>::below(unknown.last()));
                lo = before.any() ? before.last() + 1 : 0;
                hi = after.any() ? after.first() : n;
            }
            const Cells<W> head = known_full.below_only(static_cast<unsigned>(lo)), tail = known_full.minus(Cells<W>::below(hi));
            const int from = runs(head);
            k -= from + runs(tail);
            if (k < 0 || !same_lengths(head | tail, from, k)) return false;
            if (lo == n) {
                left.open = left.full = Cells<W>{};
                return k == 0;
            }
            if (hi - lo <= 62) {
                Left<1> mid;
                if (!place<LANGUAGE, 1>(hi - lo, len + from, k, Cells<1>{{shr(unknown, lo).w[0]}}, Cells<1>{{shr(known_full, lo).below_only(static_cast<unsigned>(hi - lo)).w[0]}}, mid, later)) return false;
                left.open = shl_far(Cells<W>{{mid.open.w[0]}}, lo);
                left.full = shl_far(Cells<W>{{mid.full.w[0]}}, lo);
                return true;
            }
            k = blocks;
        }
        return place<LANGUAGE, W>(n, len, k, unknown, known_full, left, later);
    }

private:
    Bits packed_ = 0;                         // the blocks as runs from cell 0 on, one blank apart
    const unsigned char* before_ = nullptr;  // the cells of packed_ before each block

    template <int W>
    static int runs(const Cells<W>& x) { return x.minus(shl(x, 1)).count(); }
    // Whether the runs of x are as long as the blocks but the k from `from` on:
    // with one blank kept behind each run they are the clue's packed_ but for
    // those.
    template <int W>
    bool same_lengths(const Cells<W>& x, int from, int k) const {
        const Cells<W> kept = x | shl(x, 1);
        Bits runs = 0;
        for (int w = W - 1; w >= 0; --w) runs = (runs << __builtin_popcountll(kept.w[w])) | _pext_u64(x.w[w], kept.w[w]);
        const Bits head = (Bits{1} << before_[from]) - 1;
        return runs == ((packed_ & head) | ((packed_ >> (before_[from + k] - before_[from])) & ~head));
    }

    // first: the line's first open cell, which c may have elsewhere.
    template <int W, int V>
    static Cells<W> cuts(const Choices<V>& c, int first) {
        Cells<W> at;
        for (int j = 0, end = 0; j < c.blocks; ++j) {
            const Cells<V> starts = c.starts.get(j);
            if (j > 0 && end < starts.first()) at.add(end + first - c.open.first());
            end = starts.last() + c.len[j];
        }
        return at;
    }

    template <bool LANGUAGE, int W>
    bool place(int n, const unsigned char* len, int k, const Cells<W>& unknown, const Cells<W>& known_full, Left<W>& left, Later* later) const {
        const Cells<W> may_full = unknown | known_full, may_empty = Cells<W>::below(n).minus(known_full);
        // Boundary p lies before cell p; a blank is added at both ends. up[j]:
        // the boundaries that the first j blocks, each with the blank behind
        // it, can be done by. down[j]: likewise the blocks from j on, each with
        // the blank before it, boundaries counted from the end.
        Column<W> fits, fits_down;
        Column<1> steps;  // a block's length and its blank
        const int turn = 64 * W - 1 - n;  // turned round, boundary p is n - p
        Cells<W> blank = may_empty, blank_down = shr(reverse(may_empty), turn + 1);
        blank.add(n);
        blank_down.add(n);
        const Wide<W> wide_blank = all(blank), wide_down = all(blank_down);
        const Runs<W> runs(may_full);
        for (int g = 0; g < k; g += 8) {
            const Lanes l = load(len + g);
            const Wide<W> x = runs.starts(l, longest);
            fits.store(g, both(x, shr(wide_blank, l)));
            fits_down.store(g, shr(both(turned(x, turn), wide_down), l));
            steps.store(g, Wide<1>{{l + 1}});
        }
        // up[j] and down[k - j] side by side, as both are found at once.
        Pair ends[W][kMaxBlocks + 16];
        constexpr int kFirst = 8;  // the place of j = 0: eight at a time are read from there and from before k
        Wide<W, Pair> x = {}, blanks;
        x.w[0] = Pair{1, 1};
        for (int w = 0; w < W; ++w) blanks.w[w] = Pair{blank.w[w], blank_down.w[w]};
        x = flood(x, blanks);
        for (int w = 0; w < W; ++w) ends[w][kFirst] = x.w[w];
        Cells<W> e, rest;
        for (int w = 0; w < W; ++w) e.w[w] = x.w[w][0];
        for (int j = 0, i = k - 1; i >= 0; ++j, --i) {
            for (int w = 0; w < W; ++w) x.w[w] &= Pair{fits.v[w][j], fits_down.v[w][i]};
            x = flood(shl_words<W>(x, Pair{steps.v[0][j], steps.v[0][i]}), blanks);
            for (int w = 0; w < W; ++w) ends[w][kFirst + 1 + j] = x.w[w];
        }
        for (int w = 0; w < W; ++w) rest.w[w] = x.w[w][1];
        if (!((x.w[W == 1 ? 0 : (n + 1) >> 6][0] >> ((n + 1) & 63)) & 1)) return false;
        // Turned round, down[j]'s boundary p lies before cell p too. A cell can
        // be EMPTY where up[j] has just passed a blank that down[j] starts
        // with.
        e = shr(e, 1) & shr(reverse(rest), turn);
        Wide<W> full = {}, empty = {};
        for (int g = 0; g < k; g += 8) {
            const Lanes l = load(len + g);
            Wide<W> up, up_next, down;
            for (int w = 0; w < W; ++w) {
                const Pair* const from = ends[w] + kFirst;
                up.w[w] = firsts(from + g);
                up_next.w[w] = __builtin_shufflevector(up.w[w], all(from[g + 8][0]), 1, 2, 3, 4, 5, 6, 7, 8);
                down.w[w] = seconds_back(from + (k - g - 8));
            }
            const Wide<W> behind = turned(down, turn);
            const Wide<W> x = both(both(up, fits.load(g)), shr(behind, l));
            if (LANGUAGE) later->choices<W>().starts.store(g, x);
            const Wide<W> gap = both(shr(up_next, all(1)), behind), covered = cover(x, l, longest);
            for (int w = 0; w < W; ++w) {
                full.w[w] = with(full.w[w], covered.w[w], k - g);
                empty.w[w] = with(empty.w[w], gap.w[w], k - g);
            }
        }
        Cells<W> f;
        for (int w = 0; w < W; ++w) {
            const Pair its = any(full.w[w], empty.w[w]);
            f.w[w] = its[0];
            e.w[w] |= its[1];
        }
        left.full = unknown & f;
        left.open = left.full & e;
        if (LANGUAGE) {
            Choices<W>& c = later->choices<W>();
            c.len = len; c.blocks = k; c.open = left.open; c.full = known_full;
        }
        return true;
    }

    // The hash of the family of the sets of unknown cells that can be the FULL
    // ones together, as language_hash in search.cpp has it for any line. The
    // family of the blocks from j on, with block j at t or later, is that with
    // block j later and that with it at t; the hash of a set is the set itself,
    // so what every member holds is xored on, and the hash of two such parts is
    // the later one's xor a mix of the other's. Neither blocks nor known cells
    // enter it, and a cell goes by its place among the open ones, so contents
    // that leave the same choices hash the same wherever the line was cut or
    // lies. starts: where each block starts in some filling; full: the known
    // FULL cells. A block that starts in one place alone has no open cell and room for
    // every start behind it, so it is passed over, and nothing is asked of its starts.
    template <int W>
    static __m128i language(const Choices<W>& c) {
        const unsigned char* const len = c.len;
        const int blocks = c.blocks;
        const Cells<W> open = c.open;
        Cells<W> full = c.full;
        const __m128i k0 = _mm_set_epi64x(0x452821E638D01377LL, static_cast<long long>(0xBE5466CF34E90C6CULL));
        const __m128i k1 = _mm_set_epi64x(static_cast<long long>(0xC0AC29B7C97C50DDULL), 0x3F84D5B5B5470917LL);
        const __m128i none = _mm_set_epi64x(0x243F6A8885A308D3LL, 0x13198A2E03707344LL);
#if defined(__AVX512VBMI2__) && defined(__AVX512VPOPCNTDQ__) && defined(__VAES__)
        if constexpr (W == 1) return language(c, k0, k1, none);
#endif
        __m128i h[2][64 * W];  // by start, for this block and the one behind it
        int at = 0;
        h[at][0] = none;
        Cells<W> behind;
        full.add(64 * W - 1);  // cuts the last start off from the one behind it
        for (int j = blocks - 1; j >= 0; --j) {
            const Cells<W> starts = c.starts.get(j);
            int i = starts.count();
            if (i == 1) {
                behind = Cells<W>{};
                continue;
            }
            const __m128i* const from = h[at];
            at ^= 1;
            __m128i* const to = h[at];
            const unsigned l = static_cast<unsigned>(len[j]);
            __m128i later = _mm_setzero_si128();
            unsigned next = 64 * W;
            for (int w = W - 1; w >= 0; --w) {
                for (std::uint64_t m = starts.w[w]; m != 0;) {
                    const unsigned bit = 63 - static_cast<unsigned>(__builtin_clzll(m)), t = 64 * static_cast<unsigned>(w) + bit;
                    m = _bzhi_u64(m, bit);
                    const Cells<W> run = ranks(open.below_only(t + l) ^ open.below_only(t), open);
                    const __m128i here = _mm_xor_si128(from[behind.below_only(t + l + 1).count()],
                                                       W == 1 ? _mm_cvtsi64_si128(static_cast<long long>(run.w[0]))
                                                              : _mm_set_epi64x(static_cast<long long>(run.w[W - 1]), static_cast<long long>(run.w[0])));
                    if ((full.below_only(next) ^ full.below_only(t)).any()) later = here;
                    else later = _mm_xor_si128(later, _mm_aesenc_si128(_mm_aesenc_si128(_mm_aesenc_si128(_mm_xor_si128(here, k0), k1), k0), k1));
                    to[--i] = later;
                    next = t;
                }
            }
            behind = starts;
        }
        return h[at][0];
    }
#if defined(__AVX512VBMI2__) && defined(__AVX512VPOPCNTDQ__) && defined(__VAES__)
    // The same, eight starts at a time.
    static __m128i language(const Choices<1>& c, __m128i k0, __m128i k1, __m128i none) {
        const __m512i ones = _mm512_set1_epi64(-1), one = _mm512_set1_epi64(1), open = _mm512_set1_epi64(static_cast<long long>(c.open.w[0]));
        const __m512i full = _mm512_set1_epi64(static_cast<long long>(c.full.w[0] | 1ULL << 63));  // cuts the last start off
        const __m512i key0 = _mm512_broadcast_i64x2(k0), key1 = _mm512_broadcast_i64x2(k1);
        const __m512i cells = _mm512_set_epi8(63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32,
                                                 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        const auto below = [&](__m512i bit) { return _mm512_add_epi64(bit, ones); };
        const auto mixed = [&](__m512i x) { return _mm512_aesenc_epi128(_mm512_aesenc_epi128(_mm512_aesenc_epi128(_mm512_xor_si512(x, key0), key1), key0), key1); };
        alignas(64) std::uint64_t h[2][2][64];  // by start, for this block and the one behind it, the two words of each
        int at = 0;
        h[at][0][0] = static_cast<std::uint64_t>(_mm_cvtsi128_si64(none));
        h[at][1][0] = static_cast<std::uint64_t>(_mm_extract_epi64(none, 1));
        std::uint64_t moving = 0;  // the blocks with more than one start
        for (int g = 0; g < c.blocks; g += 8) {
            const __m512i x = _mm512_loadu_si512(c.starts.v[0] + g);
            moving |= static_cast<std::uint64_t>(_mm512_test_epi64_mask(x, below(x))) << g;
        }
        moving = _bzhi_u64(moving, static_cast<unsigned>(c.blocks));
        for (std::uint64_t left = moving; left != 0;) {
            const int j = 63 - __builtin_clzll(left);
            left = _bzhi_u64(left, static_cast<unsigned>(j));
            const std::uint64_t starts = c.starts.v[0][j], its = (moving >> j & 2) != 0 ? c.starts.v[0][j + 1] : 0;
            const __m512i behind = _mm512_set1_epi64(static_cast<long long>(its));
            const bool near = __builtin_popcountll(its) <= 8;
            const std::uint64_t (*const from)[64] = h[at];
            at ^= 1;
            std::uint64_t (*const to)[64] = h[at];
            alignas(64) unsigned char places[64];
            _mm512_store_si512(places, _mm512_mask_compress_epi8(_mm512_set1_epi8(64), starts, cells));
            __m512i next = ones, later[2] = {_mm512_setzero_si512(), _mm512_setzero_si512()};
            for (int i = (__builtin_popcountll(starts) - 1) & ~7; i >= 0; i -= 8) {
                const __m512i start = _mm512_sllv_epi64(one, _mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(places + i))));
                const __m512i end = _mm512_slli_epi64(start, c.len[j]), before = below(start);
                const __m512i run = _mm512_sub_epi64(_mm512_sllv_epi64(one, _mm512_popcnt_epi64(_mm512_and_si512(open, below(end)))), _mm512_sllv_epi64(one, _mm512_popcnt_epi64(_mm512_and_si512(open, before))));
                const __m512i which = _mm512_popcnt_epi64(_mm512_and_si512(behind, below(_mm512_add_epi64(end, end))));
                const auto behind_it = [&](int w) { return near ? _mm512_permutexvar_epi64(which, _mm512_load_si512(from[w])) : _mm512_i64gather_epi64(which, from[w], 8); };
                const __m512i low = _mm512_xor_si512(behind_it(0), run), high = behind_it(1);
                const __m512i even = mixed(_mm512_unpacklo_epi64(low, high)), odd = mixed(_mm512_unpackhi_epi64(low, high));
                // Those with a known FULL cell before the next start have none later.
                const __m512i after = _mm512_alignr_epi64(next, before, 1);
                next = before;
                unsigned cut = _mm512_test_epi64_mask(full, _mm512_xor_si512(after, before));
                const __mmask8 open1 = static_cast<__mmask8>(~cut);
                cut |= cut >> 1;
                const __mmask8 open2 = static_cast<__mmask8>(~cut);
                cut |= cut >> 2;
                const __mmask8 open4 = static_cast<__mmask8>(~cut);
                cut |= cut >> 4;
                const __mmask8 open8 = static_cast<__mmask8>(~cut);
                __m512i x[2] = {_mm512_mask_unpacklo_epi64(low, open1, even, odd), _mm512_mask_unpackhi_epi64(high, open1, even, odd)};
                for (int w = 0; w < 2; ++w) {
                    x[w] = _mm512_xor_si512(x[w], _mm512_maskz_alignr_epi64(open1, _mm512_setzero_si512(), x[w], 1));
                    x[w] = _mm512_xor_si512(x[w], _mm512_maskz_alignr_epi64(open2, _mm512_setzero_si512(), x[w], 2));
                    x[w] = _mm512_xor_si512(x[w], _mm512_maskz_alignr_epi64(open4, _mm512_setzero_si512(), x[w], 4));
                    x[w] = later[w] = _mm512_xor_si512(x[w], _mm512_maskz_permutexvar_epi64(open8, _mm512_setzero_si512(), later[w]));
                    _mm512_store_si512(to[w] + i, x[w]);
                }
            }
        }
        return _mm_set_epi64x(static_cast<long long>(h[at][1][0]), static_cast<long long>(h[at][0][0]));
    }
#endif

    // The starts of the runs of l cells of a set, for the l of each lane.
#if defined(__AVX512F__) && defined(__AVX512CD__)
    // Such a run is two of 2^e cells, the most that it holds: one begins where it
    // does and one ends where it does.
    static Lanes power(Lanes l) { return all(1ULL << 63) >> leading(l); }
    static Lanes leading(Lanes l) { return reinterpret_cast<Lanes>(_mm512_lzcnt_epi64(reinterpret_cast<__m512i>(l))); }
    template <int W>
    struct Runs {
        Wide<W> of;  // for 2^e cells in lane 7 - e, which are the last bits of leading()
        explicit Runs(const Cells<W>& x) : of(all(x)) {
            of = both(of, shr(of, Lanes{0, 0, 1, 1, 1, 1, 1, 0}));
            of = both(of, shr(of, Lanes{0, 0, 2, 2, 2, 2, 0, 0}));
            of = both(of, shr(of, Lanes{0, 0, 4, 4, 4, 0, 0, 0}));
            of = both(of, shr(of, Lanes{0, 0, 8, 8, 0, 0, 0, 0}));
            of = both(of, shr(of, Lanes{0, 0, 16, 0, 0, 0, 0, 0}));
        }
        Wide<W> starts(Lanes l, int) const {
            const Lanes first = leading(l);
            Wide<W> x;
            for (int w = 0; w < W; ++w) x.w[w] = reinterpret_cast<Lanes>(_mm512_permutexvar_epi64(reinterpret_cast<__m512i>(first), reinterpret_cast<__m512i>(of.w[w])));
            return both(x, shr(x, l - power(l)));
        }
    };
    // The cells of the runs of l that start at x.
    template <int W>
    static Wide<W> cover(Wide<W> x, Lanes l, int longest) {
        Lanes half = power(l);
        x = either(x, shl(x, l - half));
        for (; longest > 1; longest >>= 1) {
            half >>= 1;
            x = either(x, shl(x, half));
        }
        return x;
    }
#else
    template <int W>
    struct Runs {
        Wide<W> of;
        explicit Runs(const Cells<W>& x) : of(all(x)) {}
        Wide<W> starts(Lanes l, int longest) const {
            Wide<W> x = of;
            Lanes have = all(1);
            for (int done = 1; done < longest; done *= 2) {
                const Lanes by = least(have, l - have);
                x = both(x, shr(x, by));
                have += by;
            }
            return x;
        }
    };
    template <int W>
    static Wide<W> cover(Wide<W> x, Lanes l, int longest) {
        Lanes have = all(1);
        for (int done = 1; done < longest; done *= 2) {
            const Lanes by = least(have, l - have);
            x = either(x, shl(x, by));
            have += by;
        }
        return x;
    }
#endif

    static Lanes all(std::uint64_t v) { return Lanes{} + v; }
    template <int W>
    static Wide<W> all(const Cells<W>& c) { Wide<W> v; for (int w = 0; w < W; ++w) v.w[w] = all(c.w[w]); return v; }
    static Lanes load(const std::uint64_t* p) { Lanes v; __builtin_memcpy(&v, p, 64); return v; }
    static Lanes load(const unsigned char* p) {
#ifdef __AVX512F__
        return reinterpret_cast<Lanes>(_mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));  // g++ converts word by word
#else
        return Lanes{p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]};
#endif
    }
    static Lanes least(Lanes a, Lanes b) { return a < b ? a : b; }
    template <int W>
    static Wide<W> both(Wide<W> a, const Wide<W>& b) { for (int w = 0; w < W; ++w) a.w[w] &= b.w[w]; return a; }
    template <int W>
    static Wide<W> either(Wide<W> a, const Wide<W>& b) { for (int w = 0; w < W; ++w) a.w[w] |= b.w[w]; return a; }
    // The last word of two shifted to the right, and the first one to the left.
    template <class S>
    static S shrd(S low, S high, S by) { return (low >> by) | ((high << 1) << (63 - by)); }
    template <class S>
    static S shld(S high, S low, S by) { return (high << by) | ((low >> 1) >> (63 - by)); }
#ifdef __AVX512VBMI2__
    static Lanes shrd(Lanes low, Lanes high, Lanes by) { return reinterpret_cast<Lanes>(_mm512_shrdv_epi64(reinterpret_cast<__m512i>(low), reinterpret_cast<__m512i>(high), reinterpret_cast<__m512i>(by))); }
    static Lanes shld(Lanes high, Lanes low, Lanes by) { return reinterpret_cast<Lanes>(_mm512_shldv_epi64(reinterpret_cast<__m512i>(high), reinterpret_cast<__m512i>(low), reinterpret_cast<__m512i>(by))); }
#endif
    // Shifts by less than 64: S is a word, Pair or Lanes, X an array of W of them.
    template <int W, class X, class S>
    static X shr_words(X x, S by) {
        if (W == 2) x.w[0] = shrd(x.w[0], x.w[W - 1], by);
        else x.w[0] >>= by;
        if (W == 2) x.w[W - 1] >>= by;
        return x;
    }
    template <int W, class X, class S>
    static X shl_words(X x, S by) {
        if (W == 2) x.w[W - 1] = shld(x.w[W - 1], x.w[0], by);
        x.w[0] <<= by;
        return x;
    }
    template <int W>
    static Wide<W> shr(const Wide<W>& x, Lanes by) { return shr_words<W>(x, by); }
    template <int W>
    static Wide<W> shl(const Wide<W>& x, Lanes by) { return shl_words<W>(x, by); }
    template <int W>
    static Cells<W> shl(const Cells<W>& x, unsigned by) { return shl_words<W>(x, std::uint64_t{by}); }
    template <int W>
    static Cells<W> shr(Cells<W> x, int by) {
        if (W == 2 && by >= 64) { x.w[0] = x.w[W - 1]; x.w[W - 1] = 0; by -= 64; }
        return shr_words<W>(x, static_cast<std::uint64_t>(by));
    }
    template <int W>
    static Cells<W> shl_far(Cells<W> x, int by) {
        if (W == 2 && by >= 64) { x.w[W - 1] = x.w[0]; x.w[0] = 0; by -= 64; }
        return shl(x, static_cast<unsigned>(by));
    }
    // a with the first `lanes` of b.
    static Lanes with(Lanes a, Lanes b, int lanes) {
#ifdef __AVX512F__
        return reinterpret_cast<Lanes>(_mm512_mask_or_epi64(reinterpret_cast<__m512i>(a), static_cast<__mmask8>(_bzhi_u32(0xFF, static_cast<unsigned>(lanes))), reinterpret_cast<__m512i>(a), reinterpret_cast<__m512i>(b)));
#else
        for (int i = 0; i < std::min(8, lanes); ++i) a[i] |= b[i];
        return a;
#endif
    }
    // What any lane of a holds, and of b.
    static Pair any(Lanes a, Lanes b) {
#ifdef __AVX512F__
        const __m512i x = reinterpret_cast<__m512i>(a), y = reinterpret_cast<__m512i>(b), four = _mm512_or_si512(_mm512_unpacklo_epi64(x, y), _mm512_unpackhi_epi64(x, y));
        const __m256i two = _mm256_or_si256(_mm512_castsi512_si256(four), _mm512_extracti64x4_epi64(four, 1));
        return reinterpret_cast<Pair>(_mm_or_si128(_mm256_castsi256_si128(two), _mm256_extracti128_si256(two, 1)));
#else
        Pair o{};
        for (int i = 0; i < 8; ++i) o |= Pair{a[i], b[i]};
        return o;
#endif
    }
    // Of eight pairs the first words, and the second ones from the last pair on. Read
    // pair by pair, as they were just stored so: a wider load waits for the store queue.
#ifdef __AVX512F__
    static __m512i four(const Pair* p) {
        const auto two = [](const Pair* q) { return _mm256_inserti128_si256(_mm256_castsi128_si256(reinterpret_cast<__m128i>(q[0])), reinterpret_cast<__m128i>(q[1]), 1); };
        return _mm512_inserti64x4(_mm512_castsi256_si512(two(p)), two(p + 2), 1);
    }
    static Lanes firsts(const Pair* p) { return __builtin_shufflevector(reinterpret_cast<Lanes>(four(p)), reinterpret_cast<Lanes>(four(p + 4)), 0, 2, 4, 6, 8, 10, 12, 14); }
    static Lanes seconds_back(const Pair* p) { return __builtin_shufflevector(reinterpret_cast<Lanes>(four(p)), reinterpret_cast<Lanes>(four(p + 4)), 15, 13, 11, 9, 7, 5, 3, 1); }
#else
    static Lanes firsts(const Pair* p) { return Lanes{p[0][0], p[1][0], p[2][0], p[3][0], p[4][0], p[5][0], p[6][0], p[7][0]}; }
    static Lanes seconds_back(const Pair* p) { return Lanes{p[7][1], p[6][1], p[5][1], p[4][1], p[3][1], p[2][1], p[1][1], p[0][1]}; }
#endif
    template <class T>
    static T swap_bits(T x) {
        x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
        x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
        return ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
    }
    template <int W>
    static Cells<W> reverse(const Cells<W>& x) {
        Cells<W> r;
#ifdef __GFNI__
        for (int w = 0; w < W; ++w) r.w[w] = __builtin_bswap64(static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm_gf2p8affine_epi64_epi8(_mm_cvtsi64_si128(static_cast<long long>(x.w[W - 1 - w])), _mm_set1_epi64x(static_cast<long long>(0x8040201008040201ULL)), 0))));
#else
        for (int w = 0; w < W; ++w) r.w[w] = __builtin_bswap64(swap_bits(x.w[W - 1 - w]));
#endif
        return r;
    }
    static Lanes reverse(Lanes v) {
#if defined(__AVX512BW__) && defined(__GFNI__)
        const __m512i bits = _mm512_gf2p8affine_epi64_epi8(reinterpret_cast<__m512i>(v), _mm512_set1_epi64(static_cast<long long>(0x8040201008040201ULL)), 0);
        return reinterpret_cast<Lanes>(_mm512_shuffle_epi8(bits, _mm512_set4_epi32(0x08090A0B, 0x0C0D0E0F, 0x00010203, 0x04050607)));
#else
        v = swap_bits(v);
        for (int i = 0; i < 8; ++i) v[i] = __builtin_bswap64(v[i]);
        return v;
#endif
    }
    template <int W>
    static Wide<W> turned(const Wide<W>& x, int turn) {
        Wide<W> r;
        for (int w = 0; w < W; ++w) r.w[w] = reverse(x.w[W - 1 - w]);
        if (W == 2 && turn >= 64) { r.w[0] = r.w[W - 1]; r.w[W - 1] = Lanes{}; turn -= 64; }
        return shr(r, all(static_cast<std::uint64_t>(turn)));
    }
    // The boundaries reached from those of x over blanks: a carry runs up each
    // run of blanks from its first boundary in x.
    template <int W>
    static Wide<W, Pair> flood(Wide<W, Pair> x, const Wide<W, Pair>& blanks) {
        Pair carry{};
        for (int w = 0; w < W; ++w) {
            const Pair sum = (x.w[w] & blanks.w[w]) + blanks.w[w] - carry;
            carry = reinterpret_cast<Pair>(sum < blanks.w[w]);
            x.w[w] |= sum ^ blanks.w[w];
        }
        return x;
    }
};
#pragma GCC diagnostic pop
