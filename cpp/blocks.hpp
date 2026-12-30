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
    // those EMPTY in some filling, and the cells each block starts at in one
    // (starts has room for kMaxBlocks, rounded up to 8).
    bool solve(int n, std::uint64_t may_full, std::uint64_t may_empty, std::uint64_t& full, std::uint64_t& empty, std::uint64_t* starts) const {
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
            store(starts + g, x);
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

    // The hash of the choices a line leaves its unknown cells: of the family
    // of the sets of them that can be the FULL ones together. The family of
    // the blocks from j on, with block j at t or later, is that with block j
    // later and that with it at t; the hash of a set is the set itself, so
    // what every member holds is xored on, and the hash of two such parts is
    // the later one's xor a mix of the other's. Neither blocks nor known cells
    // enter it: contents that leave the unknown cells the same choices hash
    // the same (language_hash in search.cpp does this for any line).
    // starts: as solve() leaves them; full: the known FULL cells.
    __m128i language(std::uint64_t unknown, std::uint64_t full, const std::uint64_t* starts) const {
        const __m128i k0 = _mm_set_epi64x(0x452821E638D01377LL, static_cast<long long>(0xBE5466CF34E90C6CULL));
        const __m128i k1 = _mm_set_epi64x(static_cast<long long>(0xC0AC29B7C97C50DDULL), 0x3F84D5B5B5470917LL);
        __m128i h[2][64];  // by start, for this block and the one behind it
        h[blocks & 1][0] = _mm_set_epi64x(0x243F6A8885A308D3LL, 0x13198A2E03707344LL);
        std::uint64_t behind = 0;
        full |= 1ULL << 63;  // cuts the last start off from the one behind it
        for (int j = blocks - 1; j >= 0; --j) {
            const __m128i* const from = h[~j & 1];
            __m128i* const to = h[j & 1];
            const unsigned l = static_cast<unsigned>(len[j]);
            __m128i later = _mm_setzero_si128();
            unsigned next = 64;
            std::uint64_t m = starts[j];
            for (int i = __builtin_popcountll(m) - 1; i >= 0; --i) {
                const unsigned t = 63 - static_cast<unsigned>(__builtin_clzll(m));
                m = _bzhi_u64(m, t);
                const std::uint64_t cells = _bzhi_u64(unknown, t + l) >> t << t;
                const __m128i here = _mm_xor_si128(from[__builtin_popcountll(_bzhi_u64(behind, t + l + 1))], _mm_cvtsi64_si128(static_cast<long long>(cells)));
                if ((_bzhi_u64(full, next) >> t) != 0) later = here;
                else later = _mm_xor_si128(later, _mm_aesenc_si128(_mm_aesenc_si128(_mm_aesenc_si128(_mm_xor_si128(here, k0), k1), k0), k1));
                to[i] = later;
                next = t;
            }
            behind = starts[j];
        }
        return h[0][0];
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
