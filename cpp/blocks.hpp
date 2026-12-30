#pragma once
#include <x86intrin.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"  // 64-byte vectors stay inside this header

// The line solver for lines of up to 62 cells, by clue block instead of by
// cell: a word holds a set of cells or of boundaries between cells, so a block
// takes a few shifts wherever it can stand (LineSpec and solve_line_batch in
// lines.hpp serve the longer lines).
struct BlockSpec {
    static constexpr int kMaxCells = 62;
    static constexpr int kMaxBlocks = 32;
    alignas(64) std::uint64_t len[kMaxBlocks] = {};
    int blocks = 0;
    int longest = 1;
    // The solver takes the clue: not one that fits no such line, nor one with
    // a 0 beside other blocks, which the automaton reads as a wider gap.
    bool usable = false;

    BlockSpec() = default;
    explicit BlockSpec(const std::vector<int>& clue) {
        if (clue.size() == 1 && clue[0] == 0) usable = true;
        if (usable || clue.size() >= kMaxBlocks) return;
        for (const int c : clue) {
            if (c <= 0 || c > kMaxCells) return;
            len[blocks++] = static_cast<std::uint64_t>(c);
            longest = std::max(longest, c);
        }
        usable = true;
    }

    // n: the line's cells. may_full / may_empty: the cells not known EMPTY /
    // not known FULL. False when no filling fits; else the cells FULL and
    // those EMPTY in some filling.
    bool solve(int n, std::uint64_t may_full, std::uint64_t may_empty, std::uint64_t& full, std::uint64_t& empty) const {
        // Boundary p lies before cell p; a blank is added at both ends.
        // up[j]: the boundaries that the first j blocks, each with the blank
        // behind it, can be done by. down[j]: likewise the blocks from j on,
        // each with the blank before it, boundaries counted from the end.
        alignas(64) std::uint64_t up[kMaxBlocks + 8], down[kMaxBlocks + 8], fits[kMaxBlocks], fits_down[kMaxBlocks];
        const int k = blocks;
        const std::uint64_t end = 1ULL << n;
        const std::uint64_t blank = may_empty | end, blank_down = (reverse(may_empty) >> (64 - n)) | end;
        for (int g = 0; g < k; g += 8) {
            // The starts of the runs of len cells that may be full, by doubling.
            Lanes x = all(may_full), have = all(1);
            const Lanes l = load(len + g);
            for (int done = 1; done < longest; done *= 2) {
                const Lanes by = least(have, l - have);
                x &= x >> by;
                have += by;
            }
            store(fits + g, x & (all(blank) >> l));
            store(fits_down + g, (reverse(x) >> (all(static_cast<std::uint64_t>(63 - n)) + l)) & (all(blank_down) >> l));
        }
        std::uint64_t a = flood(1, blank), b = flood(1, blank_down);
        up[0] = a;
        down[k] = b;
        for (int j = 0; j < k; ++j) {
            const int i = k - 1 - j;
            a = flood((a & fits[j]) << 1 << len[j], blank);
            b = flood((b & fits_down[i]) << 1 << len[i], blank_down);
            up[j + 1] = a;
            down[i] = b;
        }
        if (((a >> n) >> 1) == 0) return false;
        // Turned round, down[j]'s boundary p lies before cell p too. A cell can
        // be EMPTY where up[j] has just passed a blank that down[j] starts with.
        const std::uint64_t turn = static_cast<std::uint64_t>(63 - n);
        std::uint64_t e = (up[0] >> 1) & (reverse(down[0]) >> turn), f = 0;
        for (int g = 0; g < k; g += 8) {
            const Lanes l = load(len + g), rest = reverse(load(down + g + 1)) >> all(turn);
            Lanes x = load(up + g) & load(fits + g) & (rest >> l), have = all(1);
            Lanes gap = (load(up + g + 1) >> all(1)) & rest;
            for (int done = 1; done < longest; done *= 2) {
                const Lanes by = least(have, l - have);
                x |= x << by;
                have += by;
            }
            const int lanes = std::min(8, k - g);
            f |= any(x, lanes);
            e |= any(gap, lanes);
        }
        full = f;
        empty = e & (end - 1);
        return true;
    }

private:
    typedef std::uint64_t Lanes __attribute__((vector_size(64)));
    static Lanes all(std::uint64_t v) { return Lanes{} + v; }
    static Lanes load(const std::uint64_t* p) { Lanes v; __builtin_memcpy(&v, p, 64); return v; }
    static void store(std::uint64_t* p, Lanes v) { __builtin_memcpy(p, &v, 64); }
    static Lanes least(Lanes a, Lanes b) { return a < b ? a : b; }
    static std::uint64_t any(Lanes v, int lanes) {
#ifdef __AVX512F__
        return static_cast<std::uint64_t>(_mm512_mask_reduce_or_epi64(static_cast<__mmask8>((1u << lanes) - 1), reinterpret_cast<__m512i>(v)));
#else
        std::uint64_t o = 0;
        for (int i = 0; i < lanes; ++i) o |= v[i];
        return o;
#endif
    }
    template <class T>
    static T swap_bits(T x) {
        x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
        x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
        return ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
    }
    static std::uint64_t reverse(std::uint64_t x) { return __builtin_bswap64(swap_bits(x)); }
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
    // The boundaries reached from those of x over blanks: a carry runs up
    // each run of blanks from its first boundary in x.
    static std::uint64_t flood(std::uint64_t x, std::uint64_t blanks) {
        return x | (((x & blanks) + blanks) ^ blanks);
    }
};
#pragma GCC diagnostic pop
