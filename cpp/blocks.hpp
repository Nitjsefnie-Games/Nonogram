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
    // Built in registers: a set changed word by word in memory and then read
    // as one vector waits for the store queue.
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
    // The members below n.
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

// The line solver for lines of up to 126 cells, by clue block instead of by
// cell: a word holds a set of cells or of boundaries between cells, so a block
// takes a few shifts wherever it can stand (LineSpec and solve_line_batch in
// lines.hpp serve the other lines). W: 1 for lines of up to 62 cells, else 2.
struct BlockSpec {
    static constexpr int kMaxCells = 126;
    static constexpr int kMaxBlocks = 64;
    static constexpr int words(int n) { return n <= 62 ? 1 : 2; }
    // The lengths, then zeros: a load of eight from any block on stays inside.
    // In bytes, and apart with those of the other clues: a page of memory less
    // to fault in for every thirty lines.
    const unsigned char* len = nullptr;
    int blocks = 0;
    int longest = 1;
    // solve() takes the clue: not one that fits no such line, nor one with
    // a 0 beside other blocks, which the automaton reads as a wider gap, nor a
    // block a shift of one word cannot pass.
    bool usable = false;

    // The zeroed room that a clue takes for len and before_.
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

    // What a line's unknown cells are left with: those both FULL and EMPTY in
    // some filling, and those FULL in one.
    template <int W>
    struct Left { Cells<W> open, full; };

private:
    __extension__ typedef unsigned __int128 Bits;
    // A set for each of eight blocks.
    typedef std::uint64_t Lanes __attribute__((vector_size(64)));
    template <int W>
    struct Wide { Lanes w[W]; };
    // A set for each block, a word at a time.
    template <int W>
    struct Column {
        alignas(64) std::uint64_t v[W][kMaxBlocks + 8];
        Cells<W> get(int j) const { Cells<W> c; for (int w = 0; w < W; ++w) c.w[w] = v[w][j]; return c; }
        void set(int j, const Cells<W>& c) { for (int w = 0; w < W; ++w) v[w][j] = c.w[w]; }
        Wide<W> load(int j) const { Wide<W> c; for (int w = 0; w < W; ++w) c.w[w] = BlockSpec::load(v[w] + j); return c; }
        // load() of sets just stored one by one: a load wider than the store
        // it reads from waits until that has left the store queue.
        Wide<W> collect(int j) const {
            Wide<W> c;
            for (int w = 0; w < W; ++w) {
                const volatile std::uint64_t* const p = v[w] + j;
                c.w[w] = Lanes{p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]};
            }
            return c;
        }
        void store(int j, const Wide<W>& c) { for (int w = 0; w < W; ++w) __builtin_memcpy(v[w] + j, &c.w[w], 64); }
    };
    // What language() takes, of a line cut to W words.
    template <int W>
    struct Choices { const unsigned char* len; int blocks; Cells<W> open, full; Column<W> starts; };

public:
    // A solved line's language(), to be worked out if it is wanted.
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

    // n: the line's cells. False when no filling fits. With LANGUAGE, `later`
    // is set when a cell is open.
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
    // with one blank kept behind each run they are the clue's packed_ but for those.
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

    // solve() for the k blocks of `len`, the whole clue of a line of n cells.
    template <bool LANGUAGE, int W>
    bool place(int n, const unsigned char* len, int k, const Cells<W>& unknown, const Cells<W>& known_full, Left<W>& left, Later* later) const {
        const Cells<W> may_full = unknown | known_full, may_empty = Cells<W>::below(n).minus(known_full);
        // Boundary p lies before cell p; a blank is added at both ends.
        // up[j]: the boundaries that the first j blocks, each with the blank
        // behind it, can be done by. down[j]: likewise the blocks from j on,
        // each with the blank before it, boundaries counted from the end.
        Column<W> up, down, fits, fits_down;
        const int turn = 64 * W - 1 - n;  // turned round, boundary p is n - p
        Cells<W> blank = may_empty, blank_down = shr(reverse(may_empty), turn + 1);
        blank.add(n);
        blank_down.add(n);
        const Wide<W> wide_blank = all(blank), wide_down = all(blank_down);
        for (int g = 0; g < k; g += 8) {
            // The starts of the runs of len cells that may be full, by doubling.
            Wide<W> x = all(may_full);
            Lanes have = all(1);
            const Lanes l = load(len + g);
            for (int done = 1; done < longest; done *= 2) {
                const Lanes by = least(have, l - have);
                x = both(x, shr(x, by));
                have += by;
            }
            fits.store(g, both(x, shr(wide_blank, l)));
            fits_down.store(g, both(shr(turned(x, turn), l), shr(wide_down, l)));
        }
        Cells<W> a, b;
        a.w[0] = b.w[0] = 1;
        a = flood(a, blank);
        b = flood(b, blank_down);
        up.set(0, a);
        down.set(k, b);
        for (int j = 0; j < k; ++j) {
            const int i = k - 1 - j;
            a = flood(shl(a & fits.get(j), static_cast<unsigned>(len[j]) + 1), blank);
            b = flood(shl(b & fits_down.get(i), static_cast<unsigned>(len[i]) + 1), blank_down);
            up.set(j + 1, a);
            down.set(i, b);
        }
        if (!a.has(n + 1)) return false;
        // Turned round, down[j]'s boundary p lies before cell p too. A cell can
        // be EMPTY where up[j] has just passed a blank that down[j] starts with.
        Cells<W> f, e = shr(up.get(0), 1) & shr(reverse(down.get(0)), turn);
        for (int g = 0; g < k; g += 8) {
            const Lanes l = load(len + g);
            const Wide<W> rest = turned(down.collect(g + 1), turn);
            Wide<W> x = both(both(up.collect(g), fits.load(g)), shr(rest, l));
            if (LANGUAGE) later->choices<W>().starts.store(g, x);
            const Wide<W> gap = both(shr(up.collect(g + 1), all(1)), rest);
            Lanes have = all(1);
            for (int done = 1; done < longest; done *= 2) {
                const Lanes by = least(have, l - have);
                x = either(x, shl(x, by));
                have += by;
            }
            const int lanes = std::min(8, k - g);
            for (int w = 0; w < W; ++w) {
                f.w[w] |= any(x.w[w], lanes);
                e.w[w] |= any(gap.w[w], lanes);
            }
        }
        left.full = unknown & f;
        left.open = left.full & e;
        if (LANGUAGE) {
            Choices<W>& c = later->choices<W>();
            c.len = len; c.blocks = k; c.open = left.open; c.full = known_full;
        }
        return true;
    }

    // The hash of the choices a line leaves its unknown cells: of the family
    // of the sets of them that can be the FULL ones together. The family of
    // the blocks from j on, with block j at t or later, is that with block j
    // later and that with it at t; the hash of a set is the set itself, so
    // what every member holds is xored on, and the hash of two such parts is
    // the later one's xor a mix of the other's. Neither blocks nor known cells
    // enter it: contents that leave the unknown cells the same choices hash
    // the same (language_hash in search.cpp does this for any line). A cell
    // goes by its place among the open ones, wherever the line was cut or lies.
    // starts: where each block starts in some filling; full: the known FULL
    // cells.
    template <int W>
    static __m128i language(const Choices<W>& c) {
        const unsigned char* const len = c.len;
        const int blocks = c.blocks;
        const Cells<W> open = c.open;
        Cells<W> full = c.full;
        const __m128i k0 = _mm_set_epi64x(0x452821E638D01377LL, static_cast<long long>(0xBE5466CF34E90C6CULL));
        const __m128i k1 = _mm_set_epi64x(static_cast<long long>(0xC0AC29B7C97C50DDULL), 0x3F84D5B5B5470917LL);
        __m128i h[2][64 * W];  // by start, for this block and the one behind it
        h[blocks & 1][0] = _mm_set_epi64x(0x243F6A8885A308D3LL, 0x13198A2E03707344LL);
        Cells<W> behind;
        full.add(64 * W - 1);  // cuts the last start off from the one behind it
        for (int j = blocks - 1; j >= 0; --j) {
            const __m128i* const from = h[~j & 1];
            __m128i* const to = h[j & 1];
            const unsigned l = static_cast<unsigned>(len[j]);
            __m128i later = _mm_setzero_si128();
            unsigned next = 64 * W;
            const Cells<W> starts = c.starts.get(j);
            int i = starts.count();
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
        return h[0][0];
    }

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
    // Shifts by less than 64: S is a word or Lanes, X an array of W of them.
    template <int W, class X, class S>
    static X shr_words(X x, S by) {
        if (W == 2) x.w[0] = (x.w[0] >> by) | ((x.w[W - 1] << 1) << (63 - by));
        else x.w[0] >>= by;
        if (W == 2) x.w[W - 1] >>= by;
        return x;
    }
    template <int W, class X, class S>
    static X shl_words(X x, S by) {
        if (W == 2) x.w[W - 1] = (x.w[W - 1] << by) | ((x.w[0] >> 1) >> (63 - by));
        x.w[0] <<= by;
        return x;
    }
    template <int W>
    static Wide<W> shr(const Wide<W>& x, Lanes by) { return shr_words<W>(x, by); }
    template <int W>
    static Wide<W> shl(const Wide<W>& x, Lanes by) { return shl_words<W>(x, by); }
    template <int W>
    static Cells<W> shl(const Cells<W>& x, unsigned by) { return shl_words<W>(x, by); }
    template <int W>
    static Cells<W> shr(Cells<W> x, int by) {
        if (W == 2 && by >= 64) { x.w[0] = x.w[W - 1]; x.w[W - 1] = 0; by -= 64; }
        return shr_words<W>(x, static_cast<unsigned>(by));
    }
    template <int W>
    static Cells<W> shl_far(Cells<W> x, int by) {
        if (W == 2 && by >= 64) { x.w[W - 1] = x.w[0]; x.w[0] = 0; by -= 64; }
        return shl(x, static_cast<unsigned>(by));
    }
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
    template <int W>
    static Cells<W> reverse(const Cells<W>& x) {
        Cells<W> r;
        for (int w = 0; w < W; ++w) r.w[w] = __builtin_bswap64(swap_bits(x.w[W - 1 - w]));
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
    // Reversed, then shifted down by `turn`.
    template <int W>
    static Wide<W> turned(const Wide<W>& x, int turn) {
        Wide<W> r;
        for (int w = 0; w < W; ++w) r.w[w] = reverse(x.w[W - 1 - w]);
        if (W == 2 && turn >= 64) { r.w[0] = r.w[W - 1]; r.w[W - 1] = Lanes{}; turn -= 64; }
        return shr(r, all(static_cast<std::uint64_t>(turn)));
    }
    // The boundaries reached from those of x over blanks: a carry runs up
    // each run of blanks from its first boundary in x.
    template <int W>
    static Cells<W> flood(const Cells<W>& x, const Cells<W>& blanks) {
        Cells<W> r;
        unsigned long long sum;
        unsigned char carry = 0;
        for (int w = 0; w < W; ++w) {
            carry = _addcarry_u64(carry, x.w[w] & blanks.w[w], blanks.w[w], &sum);
            r.w[w] = x.w[w] | (sum ^ blanks.w[w]);
        }
        return r;
    }
};
#pragma GCC diagnostic pop
