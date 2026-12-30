#pragma once
// The sweep: counts a region by branching on its first unknown cell row by
// row or column by column (see race_sweeps in search.cpp, which includes this
// file inside its namespace). A sweep never probes and never scans for a cell,
// so it needs only the packed line keys: each depth has its own frame of them,
// a child starts from a copy of its parent's and nothing is ever reverted.

// What a sweep knows of one line content: the cells it settles, and the hash
// of the choices left to the others (language_hash) once they are settled.
struct alignas(64) SweepLine {
    __m128i key;              // hash of the line's tag and content, zero: empty slot
    __m128i lang;             // zero: no unknown cell left; all ones: contradiction, or not worked out yet
    std::uint64_t delta[4];   // xor onto the content's key words
    static constexpr std::uint64_t kContradiction = 0x5555555555555555ULL;  // delta[0]: no cell settles by xor 1
    bool contradiction() const { return delta[0] == kContradiction; }
};

class SweepLineTable {
public:
    void init(std::size_t budget_bytes) {
        max_slots_ = kMinSlots;
        while (max_slots_ * 2 * sizeof(SweepLine) <= budget_bytes) max_slots_ *= 2;
        alloc(kMinSlots);
    }
    std::size_t slots() const { return mask_ + 1; }
    void prefetch(__m128i key) const { __builtin_prefetch(&slots_[index(key)]); }
    SweepLine* find(__m128i key) {
        for (std::size_t i = index(key);; i = (i + 1) & mask_) {
            const __m128i k = slots_[i].key;
            const __m128i d = _mm_xor_si128(k, key);
            if (_mm_testz_si128(d, d)) return &slots_[i];
            if (_mm_testz_si128(k, k)) return nullptr;
        }
    }
    SweepLine* insert(const SweepLine& e) {
        if (++count_ * 4 > slots()) {
            if (slots() < max_slots_) grow();
            else if (count_ * 2 > slots()) alloc(slots());  // full: everything goes
        }
        return place(e);
    }

private:
    static constexpr std::size_t kMinSlots = 4096;
    std::size_t index(__m128i key) const { return static_cast<std::size_t>(_mm_cvtsi128_si64(key)) & mask_; }
    SweepLine* place(const SweepLine& e) {
        std::size_t i = index(e.key);
        while (!_mm_testz_si128(slots_[i].key, slots_[i].key)) i = (i + 1) & mask_;
        slots_[i] = e;
        return &slots_[i];
    }
    void alloc(std::size_t n) {
        slots_.assign(n);
        mask_ = n - 1;
        count_ = 1;
    }
    void grow() {
        HugeArray<SweepLine> old;
        old.swap(slots_);
        const std::size_t n = count_;
        alloc(old.size() * 2);
        count_ = n;
        for (const SweepLine& e : old) if (!_mm_testz_si128(e.key, e.key)) place(e);
    }
    HugeArray<SweepLine> slots_;
    std::size_t mask_ = 0, count_ = 0, max_slots_ = 0;
};

class SweeperBase {
public:
    virtual ~SweeperBase() = default;
    // Takes the current region of the picture as the sweep's root.
    virtual void load(const Picture& pic) = 0;
    // Counts it in state.sweep_dir's direction into state.result; false when
    // stopped (as solve_backtrack).
    virtual bool run() = 0;

    // Takes the picture as the board to probe on, at a node of this branch
    // depth, and forgets the bounds. `grown`: the node's last board with more
    // cells settled.
    virtual void load_probes(const Picture& pic, int depth, bool grown) = 0;
    // The known cells once (row, col) is settled FULL and EMPTY with all that
    // follows, -1 for a contradiction. The probe of a value that an earlier
    // probe since load_probes settled, itself filling fewer cells than the
    // best of its time, is skipped: line propagation is monotone, so that
    // value is consistent and fills no more, and any fill below best stands
    // in for it. (next_row, next_col) is the cell probed after this one.
    struct Fills { int full, empty; };
    virtual Fills probe(int row, int col, int next_row, int next_col, int best) = 0;
};

template <int KW>
class Sweeper final : public SweeperBase {
    static constexpr int LW = (KW + 1) / 2;  // 64-bit words of a set of lines
    struct Set {
        std::uint64_t w[LW] = {};
        bool any() const { std::uint64_t o = 0; for (std::uint64_t x : w) o |= x; return o != 0; }
        void add(int i) { w[LW == 1 ? 0 : i >> 6] |= 1ULL << (i & 63); }
        bool has(int i) const { return (w[LW == 1 ? 0 : i >> 6] >> (i & 63)) & 1; }
        int first() const { int k = 0; while (w[k] == 0) ++k; return 64 * k + __builtin_ctzll(w[k]); }
        int last() const { int k = LW - 1; while (w[k] == 0) --k; return 64 * k + 63 - __builtin_clzll(w[k]); }
    };
    struct Region { Set rows; __m128i base; bool whole; };  // base: what the frame's key holds beside the region
    // Rows (0) and columns (1): the packed keys, and what each line adds to
    // the state key.
    struct Side { std::uint64_t* k; __m128i* con; };
    struct Head { __m128i key; Set live[2]; };  // live: the lines with unknown cells
    struct Frame { Head* h; Side s[2]; };

public:
    Sweeper(SolveState& st, const std::vector<const LineSpec*>& rows, const std::vector<const LineSpec*>& cols, std::size_t budget)
        : st_(st), specs_{&rows, &cols}, n_{static_cast<int>(rows.size()), static_cast<int>(cols.size())} {
        table_.init(budget);
        for (int s = 0; s < 2; ++s) {
            for (int i = 0; i < n_[s]; ++i) {
                const std::uint64_t t = static_cast<std::uint64_t>((*specs_[s])[static_cast<std::size_t>(i)]->id) * 2 + (s == 1 ? g_tag_col_bit : 0);
                const StateTable::Key a = line_seed(t | (1ULL << 42)), b = line_seed(static_cast<std::uint64_t>(i) | (1ULL << (40 + s)));
                tag_[s][i] = load128(&a);
                seed_[s][i] = load128(&b);
            }
        }
        std::size_t at = round(sizeof(Head));
        for (int s = 0; s < 2; ++s) {
            off_[s] = at; at += round(static_cast<std::size_t>(n_[s]) * KW * 8);
            off_[2 + s] = at; at += round(static_cast<std::size_t>(n_[s]) * 16);
        }
        frame_bytes_ = at;
    }

    void load(const Picture& pic) override {
        const std::size_t depth = static_cast<std::size_t>(pic.unknown_count) + 3;
        if (depth > frames_) {
            mem_.reset(static_cast<unsigned char*>(std::aligned_alloc(64, depth * frame_bytes_)));
            if (!mem_) throw std::bad_alloc();
            frames_ = depth;
        }
        const Frame f = frame(0);
        std::memcpy(f.s[0].k, pic.row_keys.data(), static_cast<std::size_t>(n_[0]) * KW * 8);
        std::memcpy(f.s[1].k, pic.col_keys.data(), static_cast<std::size_t>(n_[1]) * KW * 8);
        f.h->key = _mm_setzero_si128();
        for (int s = 0; s < 2; ++s) {
            const std::vector<char>& in = s == 0 ? st_.region_row : st_.region_col;
            f.h->live[s] = Set{};
            lo_[s] = n_[s]; hi_[s] = 0;
            for (int i = 0; i < n_[s]; ++i) {
                f.s[s].con[i] = _mm_setzero_si128();
                if (!in.empty() && !in[static_cast<std::size_t>(i)]) continue;
                const std::uint64_t* const k = f.s[s].k + i * KW;
                SweepLine& e = *lookup<true>(s, i, k, hash(s, i, k));
                if (_mm_test_all_ones(e.lang)) finish(s, i, k, e);
                if (_mm_testz_si128(e.lang, e.lang)) continue;
                f.s[s].con[i] = contribution(s, i, e.lang);
                f.h->key = _mm_add_epi64(f.h->key, f.s[s].con[i]);
                f.h->live[s].add(i);
                lo_[s] = std::min(lo_[s], i); hi_[s] = i + 1;
            }
        }
        // solve_real counts a solution when the whole picture is solved.
        int unknown = 0;
        for (int i = 0; i < n_[0]; ++i)
            if (f.h->live[0].has(i)) for (int w = 0; w < KW; ++w) unknown += __builtin_popcountll(f.s[0].k[i * KW + w] & kUnknownBits);
        large_ = unknown > g_sweep_below;
        root_ = Region{f.h->live[0], _mm_setzero_si128(), unknown == pic.unknown_count};
    }

    bool run() override {
        copy(frame(0), frame(1));
        return node(1, root_);
    }

    void load_probes(const Picture& pic, int depth, bool grown) override {
        if (fixpoints_.empty()) init_probes();
        for (int s = 0; s < 2; ++s) {
            const std::uint64_t* k = (s == 0 ? pic.row_keys : pic.col_keys).data();
            for (int i = 0; i < n_[s]; ++i)
                for (int w = 0; w < KW; ++w) board_.k[s][w][i] = *k++ ^ blank_.k[s][w][i];
        }
        for (int w = 0; w < KW; ++w) std::fill_n(noted_[w], n_[0], 0);
        known_ = n_[0] * n_[1] - pic.unknown_count;
        opened_row_ = -1;
        depth_ = depth;
        if (!grown) node_at_[static_cast<std::size_t>(depth)] = ++last_node_;
    }

    Fills probe(int row, int col, int next_row, int next_col, int best) override {
        __m128i h[4];
        if (row == opened_row_ && col == opened_col_) std::memcpy(h, opened_, sizeof h);
        else open(row, col, h);
        open(next_row, next_col, opened_);
        opened_row_ = next_row;
        opened_col_ = next_col;
        const std::uint64_t noted = noted_[col >> 5][row] >> (2 * (col & 31));
        Fills f{known_, known_};
        if (noted & 1) g_stat_probe_skips += g_debug_stats;
        else f.full = probe_value(row, col, FULL, h, best);
        if (noted & 2) g_stat_probe_skips += g_debug_stats;
        else f.empty = probe_value(row, col, EMPTY, h + 2, best);
        return f;
    }

private:
    // --- Probes ---
    // A board as cell masks: per side and key word, one word per line with two
    // bits per cell, 0 unknown, 2 EMPTY, 3 FULL (a key xor the key of the
    // line's blank). The union of two boards is an or, and word by word all
    // lines of a side sit side by side for it.
    static constexpr int kLines = 32 * KW;
    struct alignas(64) Board { std::uint64_t k[2][KW][kLines]; };
    // Where the last long probe of a cell to a value ended, at which node. What
    // a value implies on a board it implies on every board that only grew from
    // it, so a probe at that node or below starts from there, and one that
    // settles the cell to the value takes all of it at once.
    struct Fixpoint { std::uint64_t node = 0; int depth = 0, fill = 0; };
    static constexpr int kLongProbe = 8;  // lookups from which a probe is kept

    __attribute__((noinline)) void init_probes() {
        const std::size_t cells = static_cast<std::size_t>(n_[0]) * static_cast<std::size_t>(n_[1]);
        fixpoints_.resize(2 * cells);
        node_at_.assign(cells + 2, 0);
        fixpoint_words_ = static_cast<std::size_t>(KW * (span(0) + span(1)));
        kept_.reset(static_cast<std::uint64_t*>(std::aligned_alloc(64, 2 * cells * fixpoint_words_ * 8)));
        if (!kept_) throw std::bad_alloc();
        for (int s = 0; s < 2; ++s)
            for (int i = 0; i < n_[s]; ++i)
                for (int p = 0; p < n_[1 - s]; ++p) blank_.k[s][p >> 5][i] |= 2ULL << (2 * (p & 31));
    }
    int span(int s) const { return (n_[s] + 7) & ~7; }
    std::size_t fixpoint(int row, int col, int val) const {
        return 2 * (static_cast<std::size_t>(row) * static_cast<std::size_t>(n_[1]) + static_cast<std::size_t>(col)) + static_cast<std::size_t>(val);
    }
    bool holds(const Fixpoint& f) const { return f.depth <= depth_ && f.node != 0 && node_at_[static_cast<std::size_t>(f.depth)] == f.node; }

    static std::uint64_t mask(int p, int val) { return (2ULL | static_cast<std::uint64_t>(val)) << (2 * (p & 31)); }
    void key(const Board& b, int s, int i, std::uint64_t* k) const {
        for (int w = 0; w < KW; ++w) k[w] = b.k[s][w][i] ^ blank_.k[s][w][i];
    }
    // The hash of the line's key, with the cells of `more` settled as well in word mw.
    __m128i hash(const Board& b, int s, int i, int mw = 0, std::uint64_t more = 0) const {
        auto word = [&](int w) { return static_cast<long long>(b.k[s][w][i] ^ blank_.k[s][w][i] ^ (w == mw ? more : 0)); };
        return hash(tag_[s][i], KW == 1 ? _mm_cvtsi64_si128(word(0)) : _mm_set_epi64x(word(KW == 1 ? 0 : 1), word(0)),
                    KW <= 2 ? _mm_setzero_si128() : KW == 3 ? _mm_cvtsi64_si128(word(KW - 1)) : _mm_set_epi64x(word(KW - 1), word(KW <= 2 ? 0 : 2)));
    }
    // The hashes of the cell's row and column with the cell FULL, then EMPTY.
    void open(int row, int col, __m128i* h) const {
        for (int val = FULL; val >= EMPTY; --val) {
            *h = hash(board_, 0, row, col >> 5, mask(col, val));
            table_.prefetch(*h++);
            *h = hash(board_, 1, col, row >> 5, mask(row, val));
            table_.prefetch(*h++);
        }
    }

    int probe_value(int row, int col, int val, const __m128i* h, int best) {
        if (g_debug_stats) ++g_stat_probes;
        const std::size_t self = fixpoint(row, col, val);
        Set dirty[2];
        if (holds(fixpoints_[self])) {
            if (!unite(board_, self, dirty)) return -1;
        } else {
            std::uint64_t forced[2][KW], any = 0;
            for (int s = 0; s < 2; ++s) {
                const int i = s == 0 ? row : col, p = s == 0 ? col : row;
                const SweepLine* e = table_.find(h[s]);
                if (__builtin_expect(e == nullptr, 0)) {
                    std::uint64_t k[KW];
                    key(board_, s, i, k);
                    k[p >> 5] ^= mask(p, val);
                    e = miss<false>(s, i, k, h[s]);
                }
                if (e->contradiction()) return -1;
                for (int w = 0; w < KW; ++w) any |= forced[s][w] = e->delta[w];
            }
            if (any == 0) return known_ + 1;
            for (int s = 0; s < 2; ++s)
                for (int w = 0; w < KW; ++w)
                    for (int i = 0; i < span(s); ++i) probed_.k[s][w][i] = board_.k[s][w][i];
            probed_.k[0][col >> 5][row] |= mask(col, val);
            probed_.k[1][row >> 5][col] |= mask(row, val);
            apply(0, row, forced[0], dirty[1]);
            apply(1, col, forced[1], dirty[0]);
            // The longest probe known of the cells settled so far.
            const Fixpoint* most = nullptr;
            for (int s = 0; s < 2; ++s) {
                for (int w = 0; w < KW; ++w) {
                    for (std::uint64_t m = forced[s][w] & kUnknownBits; m != 0; m &= m - 1) {
                        const int b = __builtin_ctzll(m), p = 32 * w + (b >> 1), v = static_cast<int>(forced[s][w] >> (b - 1)) & 1;
                        const Fixpoint& f = fixpoints_[s == 0 ? fixpoint(row, p, v) : fixpoint(p, col, v)];
                        if (holds(f) && (most == nullptr || f.fill > most->fill)) most = &f;
                    }
                }
            }
            if (most != nullptr && !unite(probed_, static_cast<std::size_t>(most - fixpoints_.data()), dirty)) return -1;
        }
        int lookups = 0;
        for (int s = 0; dirty[0].any() || dirty[1].any(); s ^= 1) {
            const Set d = dirty[s];
            dirty[s] = Set{};
            if (!drain_probe(s, d, dirty[1 - s], lookups)) return -1;
        }
        int filled = 0;
        for (int w = 0; w < KW; ++w)
            for (int i = 0; i < span(0); ++i) filled += __builtin_popcountll(probed_.k[0][w][i] & kUnknownBits);
        if (filled < best) {
            for (int w = 0; w < KW; ++w) {
                for (int i = 0; i < span(0); ++i) {
                    const std::uint64_t d = probed_.k[0][w][i];
                    noted_[w][i] |= d & ~((d & ~kUnknownBits) << 1);
                }
            }
        }
        if (lookups >= kLongProbe) {
            fixpoints_[self] = Fixpoint{node_at_[static_cast<std::size_t>(depth_)], depth_, filled};
            std::uint64_t* to = kept_.get() + self * fixpoint_words_;
            for (int s = 0; s < 2; ++s)
                for (int w = 0; w < KW; ++w, to += span(s))
                    for (int i = 0; i < span(s); ++i) to[i] = probed_.k[s][w][i];
        }
        return filled;
    }

    // probed_ becomes `from` and the kept fixpoint together. A line is closed
    // in the fixpoint, and in `from` unless it is dirty there: it is dirty now
    // when it equals neither. False when they contradict each other.
    bool unite(const Board& from, std::size_t kept, Set* dirty) {
        const std::uint64_t* f = kept_.get() + kept * fixpoint_words_;
        std::uint64_t clash = 0;
        for (int s = 0; s < 2; ++s) {
            const int n = span(s);
            Set d;
            for (int i = 0; i < n; i += 8) {
                unsigned beyond_f, beyond_from;  // lines with cells the other lacks
#ifdef __AVX512F__
                __m512i bf = _mm512_setzero_si512(), bg = bf, c = bf;
                for (int w = 0; w < KW; ++w) {
                    const __m512i a = _mm512_load_si512(f + w * n + i), b = _mm512_load_si512(from.k[s][w] + i);
                    const __m512i u = _mm512_or_si512(a, b);
                    _mm512_store_si512(probed_.k[s][w] + i, u);
                    bf = _mm512_or_si512(bf, _mm512_xor_si512(u, a));
                    bg = _mm512_or_si512(bg, _mm512_xor_si512(u, b));
                    c = _mm512_or_si512(c, _mm512_and_si512(_mm512_and_si512(a, b), _mm512_slli_epi64(_mm512_xor_si512(a, b), 1)));
                }
                beyond_f = _mm512_test_epi64_mask(bf, bf);
                beyond_from = _mm512_test_epi64_mask(bg, bg);
                clash |= _mm512_test_epi64_mask(c, _mm512_set1_epi64(static_cast<long long>(kUnknownBits)));
#else
                beyond_f = beyond_from = 0;
                for (int j = 0; j < 8; ++j) {
                    std::uint64_t bf = 0, bg = 0;
                    for (int w = 0; w < KW; ++w) {
                        const std::uint64_t a = f[w * n + i + j], b = from.k[s][w][i + j], u = a | b;
                        probed_.k[s][w][i + j] = u;
                        bf |= u ^ a;
                        bg |= u ^ b;
                        clash |= a & b & ((a ^ b) << 1) & kUnknownBits;
                    }
                    beyond_f |= static_cast<unsigned>(bf != 0) << j;
                    beyond_from |= static_cast<unsigned>(bg != 0) << j;
                }
#endif
                const int b = LW == 1 ? 0 : i >> 6;
                d.w[b] |= static_cast<std::uint64_t>(beyond_f & (beyond_from | static_cast<unsigned>(dirty[s].w[b] >> (i & 63)))) << (i & 63);
            }
            dirty[s] = d;
            f += KW * n;
        }
        return clash == 0;
    }

    // apply() on the probed board.
    void apply(int s, int i, const std::uint64_t* delta, Set& cross) {
        std::uint64_t* const other = probed_.k[1 - s][KW == 1 ? 0 : i >> 5];
        const int shift = 2 * (i & 31);
        for (int w = 0; w < KW; ++w) {
            const std::uint64_t d = delta[w];
            if (d == 0) continue;
            probed_.k[s][w][i] |= d;
            std::uint64_t cells = _pext_u64(d, kUnknownBits);
            const std::uint64_t full = _pext_u64(d, ~kUnknownBits);
            cross.w[LW == 1 ? 0 : w >> 1] |= cells << (32 * (w & 1));
            for (; cells != 0; cells &= cells - 1) {
                const int p = __builtin_ctzll(cells);
                other[32 * w + p] |= (2 | ((full >> p) & 1)) << shift;
            }
        }
    }

    // drain() for a probe, which needs neither the state key nor the live lines.
    bool drain_probe(int s, const Set& dirty, Set& cross, int& lookups) {
        int at[kMaxFastCells];
        __m128i hs[kMaxFastCells];
        int m = 0;
        for (int b = 0; b < LW; ++b) {
            for (std::uint64_t d = dirty.w[b]; d != 0; d &= d - 1) {
                const int i = 64 * b + __builtin_ctzll(d);
                hs[m] = hash(probed_, s, i);
                table_.prefetch(hs[m]);
                at[m++] = i;
            }
        }
        lookups += m;
        for (int j = 0; j < m; ++j) {
            const SweepLine* e = table_.find(hs[j]);
            if (__builtin_expect(e == nullptr, 0)) {
                std::uint64_t k[KW];
                key(probed_, s, at[j], k);
                e = miss<false>(s, at[j], k, hs[j]);
            }
            if (e->contradiction()) return false;
            apply(s, at[j], e->delta, cross);
        }
        return true;
    }

    // --- Sweeps ---
    static std::size_t round(std::size_t n) { return (n + 63) & ~std::size_t{63}; }
    Frame frame(int d) const {
        unsigned char* const p = mem_.get() + static_cast<std::size_t>(d) * frame_bytes_;
        return Frame{reinterpret_cast<Head*>(p), {{reinterpret_cast<std::uint64_t*>(p + off_[0]), reinterpret_cast<__m128i*>(p + off_[2])},
                                                  {reinterpret_cast<std::uint64_t*>(p + off_[1]), reinterpret_cast<__m128i*>(p + off_[3])}}};
    }
    static void copy_lines(const void* from, void* to, std::size_t lo, std::size_t hi) {
        const char* const a = static_cast<const char*>(from);
        char* const b = static_cast<char*>(to);
        for (std::size_t i = lo & ~std::size_t{63}; i < hi; i += 64) std::memcpy(b + i, a + i, 64);
    }
    // Only the root's span of lines is ever read.
    void copy(const Frame& a, const Frame& b) const {
        *b.h = *a.h;
        for (int s = 0; s < 2; ++s) {
            const std::size_t lo = static_cast<std::size_t>(lo_[s]), hi = static_cast<std::size_t>(hi_[s]);
            copy_lines(a.s[s].k, b.s[s].k, lo * KW * 8, hi * KW * 8);
            copy_lines(a.s[s].con, b.s[s].con, lo * 16, hi * 16);
        }
    }

    // Four AES rounds between the first and the second pair of words: two
    // contents of a line then collide with probability 2^-113 at most, and
    // contents of up to two words not at all.
    __m128i hash(int s, int i, const std::uint64_t* k) const {
        return hash(tag_[s][i], KW == 1 ? _mm_cvtsi64_si128(static_cast<long long>(k[0])) : KW == 2 ? load128(k) : two_words(k),
                    KW <= 2 ? _mm_setzero_si128() : KW == 3 ? _mm_cvtsi64_si128(static_cast<long long>(k[2])) : two_words(k + 2));
    }
    // Two loads: a word settled just before is still in the store buffer, and
    // a 16-byte load across it would wait until it has left (hard/3867 -5.5%
    // cycles; on two-word lines +2.3% instructions and no gain).
    static __m128i two_words(const std::uint64_t* k) {
        std::uint64_t lo = k[0];
        asm("" : "+r"(lo));  // or the compiler makes one load of them
        return _mm_insert_epi64(_mm_cvtsi64_si128(static_cast<long long>(lo)), static_cast<long long>(k[1]), 1);
    }
    static __m128i hash(__m128i t, __m128i k01, __m128i k23) {
        __m128i x = _mm_xor_si128(k01, t);
        x = _mm_aesenc_si128(_mm_aesenc_si128(x, t), t);
        if (KW > 2) {
            x = _mm_aesenc_si128(_mm_aesenc_si128(x, t), k23);
            x = _mm_aesenc_si128(_mm_aesenc_si128(x, t), t);
        }
        return x;
    }
    __m128i contribution(int s, int i, __m128i lang) const {
        return line_share(seed_[s][i], lang);
    }

    // LANG: the caller needs the language hash of a line met for the first
    // time; a probe does not.
    template <bool LANG>
    SweepLine* lookup(int s, int i, const std::uint64_t* k, __m128i h) {
        SweepLine* e = table_.find(h);
        return __builtin_expect(e != nullptr, 1) ? e : miss<LANG>(s, i, k, h);
    }
    static void unpack(const std::uint64_t* k, std::size_t n, std::int8_t* cells) {
        for (std::size_t p = 0; p < n; p += 8) {
            const std::uint64_t b = _pdep_u64(k[p >> 5] >> (2 * (p & 31)), 0x0303030303030303ULL);
            std::memcpy(cells + p, &b, 8);
        }
    }
    // Works out an entry's language hash. cells: the line's cells with the
    // entry's settled, when the caller has them.
    __attribute__((noinline)) void finish(int s, int i, const std::uint64_t* k, SweepLine& e, const std::int8_t* cells = nullptr) const {
        if (e.contradiction()) return;
        const std::size_t n = static_cast<std::size_t>(n_[1 - s]);
        std::uint64_t closed[KW], unknown = 0;
        for (int w = 0; w < KW; ++w) unknown |= (closed[w] = k[w] ^ e.delta[w]) & kUnknownBits;
        e.lang = _mm_setzero_si128();
        if (unknown == 0) return;
        std::int8_t unpacked[kMaxFastCells + 8];
        if (cells == nullptr) {
            unpack(closed, n, unpacked);
            cells = unpacked;
        }
        e.lang = residual_key_miss<KW>(*(*specs_[s])[static_cast<std::size_t>(i)], cells, 1, n, closed);
    }
    template <bool LANG>
    __attribute__((noinline)) SweepLine* miss(int s, int i, const std::uint64_t* k, __m128i h) {
        const int n = n_[1 - s];
        const LineSpec& spec = *(*specs_[s])[static_cast<std::size_t>(i)];
        SweepLine e{};
        e.key = h;
        e.lang = _mm_set1_epi8(-1);
        std::int8_t cells[kMaxFastCells + 8];
        bool fits, have_cells = false;
        if (n <= BlockSpec::kMaxCells && spec.blocks.usable) {
            std::uint64_t unknown = 0, known_full = 0, full, empty;
            for (int w = 0; w < std::min(KW, 2); ++w) {
                unknown |= _pext_u64(k[w], kUnknownBits) << (32 * w);
                known_full |= _pext_u64(k[w], ~kUnknownBits) << (32 * w);
            }
            fits = spec.blocks.solve(n, unknown | known_full, ((1ULL << n) - 1) & ~known_full, full, empty);
            if (fits) {
                const std::uint64_t settled = unknown & ~(full & empty);
                for (int w = 0; w < std::min(KW, 2); ++w)
                    e.delta[w] = _pdep_u64(settled >> (32 * w), kUnknownBits) | _pdep_u64((settled & full) >> (32 * w), ~kUnknownBits);
            }
        } else {
            std::uint64_t unknown = 0;
            for (int w = 0; w < KW; ++w) unknown |= k[w] & kUnknownBits;
            unpack(k, static_cast<std::size_t>(n), cells);
            solve_line_batch(cells, 1, static_cast<std::size_t>(n), k, spec, res_, unknown != 0, &g_line_memo[static_cast<std::size_t>(s == 0 ? i : n_[0] + i)]);
            fits = res_.total != 0;
            for (const int enc : res_.deductions) {
                const int p = deduce_pos(enc);
                e.delta[p >> 5] ^= static_cast<std::uint64_t>(UNKNOWN ^ deduce_val(enc)) << (2 * (p & 31));
                cells[p] = deduce_val(enc);
            }
            have_cells = true;
        }
        if (!fits) e.delta[0] = SweepLine::kContradiction;
        else if (LANG) finish(s, i, k, e, have_cells ? cells : nullptr);
        return table_.insert(e);
    }

    // Settles what line i of one side forces: delta onto its own key, the
    // cells onto the keys of the lines crossing it, which are flagged.
    static void apply(std::uint64_t* own, std::uint64_t* other, int i, const std::uint64_t* delta, Set& cross) {
        const int cw = KW == 1 ? 0 : i >> 5;
        const int shift = 2 * (i & 31);
        for (int w = 0; w < KW; ++w) {
            const std::uint64_t d = delta[w];
            if (d == 0) continue;
            own[i * KW + w] ^= d;
            std::uint64_t cells = _pext_u64(d, kUnknownBits);
            std::uint64_t full = _pext_u64(d, kUnknownBits >> 1);
            cross.w[LW == 1 ? 0 : w >> 1] |= cells << (32 * (w & 1));
            do {
                const int p = __builtin_ctzll(cells);
                cells &= cells - 1;
                other[(32 * w + p) * KW + cw] ^= (2 | ((full >> p) & 1)) << shift;
            } while (cells != 0);
        }
    }

    // Looks up every line of side s in `dirty`, settles what they force and
    // flags the lines crossing it. False on a contradiction.
    bool drain(const Frame& f, int s, const Set& dirty, Set& cross) {
        int at[kMaxFastCells];
        __m128i hs[kMaxFastCells];
        int m = 0;
        std::uint64_t* const own = f.s[s].k;
        std::uint64_t* const other = f.s[1 - s].k;
        for (int b = 0; b < LW; ++b) {
            for (std::uint64_t d = dirty.w[b]; d != 0; d &= d - 1) {
                const int i = 64 * b + __builtin_ctzll(d);
                const __m128i h = hash(s, i, own + i * KW);
                table_.prefetch(h);
                at[m] = i;
                hs[m++] = h;
            }
        }
        __m128i key = f.h->key;
        for (int j = 0; j < m; ++j) {
            const int i = at[j];
            SweepLine& e = *lookup<true>(s, i, own + i * KW, hs[j]);
            if (__builtin_expect(_mm_test_all_ones(e.lang), 0)) {
                if (e.contradiction()) return false;
                finish(s, i, own + i * KW, e);
            }
            const __m128i lang = e.lang;
            const std::uint64_t alive = !_mm_testz_si128(lang, lang);
            const __m128i c = _mm_and_si128(contribution(s, i, lang), _mm_set1_epi64x(-static_cast<long long>(alive)));
            key = _mm_add_epi64(key, _mm_sub_epi64(c, f.s[s].con[i]));
            f.s[s].con[i] = c;
            f.h->live[s].w[LW == 1 ? 0 : i >> 6] &= ~((alive ^ 1) << (i & 63));
            apply(own, other, i, e.delta, cross);
        }
        f.h->key = key;
        return true;
    }

    // Settles the cell and all that follows from it. False on a contradiction.
    bool settle(const Frame& f, int row, int col, std::int8_t val) {
        const std::uint64_t x = static_cast<std::uint64_t>(UNKNOWN ^ val);
        f.s[0].k[row * KW + (col >> 5)] ^= x << (2 * (col & 31));
        f.s[1].k[col * KW + (row >> 5)] ^= x << (2 * (row & 31));
        Set dirty[2];
        dirty[0].add(row);
        dirty[1].add(col);
        // The row's own cells leave this column as it is.
        table_.prefetch(hash(1, col, f.s[1].k + col * KW));
        do {
            if (dirty[0].any()) {
                const Set d = dirty[0];
                dirty[0] = Set{};
                if (!drain(f, 0, d, dirty[1])) return false;
            }
            if (dirty[1].any()) {
                const Set d = dirty[1];
                dirty[1] = Set{};
                if (!drain(f, 1, d, dirty[0])) return false;
            }
        } while (dirty[0].any());
        return true;
    }

    // Splits `left` off its first independent region: the rows joined to its
    // first row by unknown cells, whose columns go to cols.
    static Set component(const std::uint64_t* rk, Set& left, std::uint64_t* cols) {
        Set comp;
        const int r0 = left.first();
        left.w[LW == 1 ? 0 : r0 >> 6] &= ~(1ULL << (r0 & 63));
        comp.add(r0);
        for (int w = 0; w < KW; ++w) cols[w] = rk[r0 * KW + w] & kUnknownBits;
        for (bool grew = true; grew;) {
            grew = false;
            for (int b = 0; b < LW; ++b) {
                for (std::uint64_t m = left.w[b]; m != 0; m &= m - 1) {
                    const int r = 64 * b + __builtin_ctzll(m);
                    std::uint64_t joined = 0;
                    for (int w = 0; w < KW; ++w) joined |= rk[r * KW + w] & cols[w];
                    if (joined == 0) continue;
                    for (int w = 0; w < KW; ++w) cols[w] |= rk[r * KW + w] & kUnknownBits;
                    left.w[b] &= ~(1ULL << (r & 63));
                    comp.add(r);
                    grew = true;
                }
            }
        }
        return comp;
    }

    // A child's search, once its cell is settled in frame d.
    bool child(int d, const Region& rg, bool consistent) {
        const Frame f = frame(d);
        if (!consistent) {
            st_.result = 0;
            return true;
        }
        if (rg.whole && !f.h->live[0].any()) {
            st_.solution_found();
            st_.result = 1;
            return true;
        }
        return node(d, rg);
    }

    bool node(int d, const Region& rg) {
        if (st_.node_limit && ++st_.nodes > st_.node_limit) return false;
        if (g_stop_requested) {
            g_stop_path = st_.path_string();
            return false;
        }
        if (st_.branch_nodes > st_.race_limit) {
            st_.race_abort = true;
            return false;
        }
        const Frame f = frame(d);
        Set left;
        for (int b = 0; b < LW; ++b) left.w[b] = f.h->live[0].w[b] & rg.rows.w[b];
        if (!left.any()) {
            st_.result = 1;
            return true;
        }
        const StateTable::Key key = state_key(f, rg);
        const std::uint64_t nodes_at_entry = st_.branch_nodes;

        const std::uint64_t* const rk = f.s[0].k;
        std::uint64_t cols[KW];
        const Set rows = left;
        Set comp = component(rk, left, cols);
        ++st_.state_lookups;
        if (const u128* hit = st_.state_cache.find(key)) {
            ++st_.state_hits;
            st_.result = *hit;
            return true;
        }
        if (left.any()) {
            ++st_.regions_split;
            std::vector<Set> comps{comp};
            while (left.any()) comps.push_back(component(rk, left, cols));
            const double mass = g_explored_mass, scale = g_mass_scale;
            g_mass_scale = scale / static_cast<double>(comps.size());
            u128 total = 1;
            for (std::size_t i = 0; i < comps.size() && total != 0; ++i) {
                ++st_.region_calls;
                st_.path_push(static_cast<char>('a' + (i & 15)));
                // The regions share no line, so each is searched on the frame
                // the one before it left.
                if (!node(d, Region{comps[i], _mm_sub_epi64(f.h->key, region_key(f, comps[i])), false})) return false;
                st_.path_pop();
                total *= st_.result;
            }
            st_.result = total;
            g_mass_scale = scale;
            g_explored_mass = mass + g_half_pow[static_cast<std::size_t>(st_.branch_depth)] * scale;
            st_.state_evictions += st_.state_cache.insert(key, total, st_.branch_nodes - nodes_at_entry);
            return true;
        }

        int row, col;
        const int dir = st_.sweep_dir;
        if (dir < 2) {
            row = dir == 0 ? rows.first() : rows.last();
            col = first_unknown(rk + row * KW);
        } else {
            int w = dir == 2 ? 0 : KW - 1;
            while (cols[w] == 0) w += dir == 2 ? 1 : -1;
            col = 32 * w + ((dir == 2 ? __builtin_ctzll(cols[w]) : 63 - __builtin_clzll(cols[w])) >> 1);
            row = first_unknown(f.s[1].k + col * KW);
        }

        if (g_debug_stats) ++g_stat_nodes;
        if ((++st_.branch_nodes & 0xFFFF) == 0 && g_progress_interval > 0.0) maybe_print_progress();
        const bool latched_here = st_.skip_probing;
        u128 total = 0;
        // Both children are settled before either is searched, the second in
        // this node's frame: their entries of the state table, mostly in no
        // cache, arrive meanwhile.
        const Frame g = frame(d + 1);
        copy(f, g);
        bool consistent[2];
        consistent[0] = settle(g, row, col, FULL);
        prefetch_state(g, rg);
        consistent[1] = settle(f, row, col, EMPTY);
        prefetch_state(f, rg);
        for (int branch = 0; branch < 2; ++branch) {
            const double mass = g_explored_mass;
            ++st_.branch_depth;
            st_.path_push(branch == 0 ? '0' : '1');
            if (!child(branch == 0 ? d + 1 : d, rg, consistent[branch])) return false;
            st_.path_pop();
            --st_.branch_depth;
            total += st_.result;
            g_counted_so_far += st_.result;
            if (g_explored_mass == mass) g_explored_mass += g_half_pow[static_cast<std::size_t>(st_.branch_depth) + 1] * g_mass_scale;
        }
        st_.result = total;
        g_counted_so_far -= total;
        st_.state_evictions += st_.state_cache.insert(key, total, st_.branch_nodes - nodes_at_entry);
        if (latched_here) {
            st_.note_latched_subtree(total == 0);
            // The watchdog wants probing back: a large region is given back to it.
            if (!st_.skip_probing && large_ && !st_.on_trial) {
                st_.race_abort = true;
                return false;
            }
        }
        return true;
    }

    static StateTable::Key state_key(const Frame& f, const Region& rg) {
        const __m128i k = _mm_sub_epi64(f.h->key, rg.base);
        return StateTable::normalize(static_cast<std::uint64_t>(_mm_cvtsi128_si64(k)), static_cast<std::uint64_t>(_mm_extract_epi64(k, 1)));
    }
    void prefetch_state(const Frame& f, const Region& rg) const { st_.state_cache.prefetch(state_key(f, rg)); }

    static int first_unknown(const std::uint64_t* k) {
        int w = 0;
        while ((k[w] & kUnknownBits) == 0) ++w;
        return 32 * w + (__builtin_ctzll(k[w] & kUnknownBits) >> 1);
    }

    // What a region's lines add to the key.
    __m128i region_key(const Frame& f, const Set& rows) const {
        __m128i sum = _mm_setzero_si128();
        std::uint64_t cols[KW] = {};
        for (int b = 0; b < LW; ++b) {
            for (std::uint64_t m = rows.w[b]; m != 0; m &= m - 1) {
                const int r = 64 * b + __builtin_ctzll(m);
                sum = _mm_add_epi64(sum, f.s[0].con[r]);
                for (int w = 0; w < KW; ++w) cols[w] |= f.s[0].k[r * KW + w] & kUnknownBits;
            }
        }
        for (int w = 0; w < KW; ++w)
            for (std::uint64_t m = cols[w]; m != 0; m &= m - 1) sum = _mm_add_epi64(sum, f.s[1].con[32 * w + (__builtin_ctzll(m) >> 1)]);
        return sum;
    }

    SolveState& st_;
    const std::vector<const LineSpec*>* specs_[2];
    int n_[2], lo_[2] = {}, hi_[2] = {};
    __m128i tag_[2][kMaxFastCells], seed_[2][kMaxFastCells];
    std::size_t off_[4] = {}, frame_bytes_ = 0, frames_ = 0;
    std::unique_ptr<unsigned char, void (*)(void*)> mem_{nullptr, std::free};
    Region root_{};
    bool large_ = false;  // past kSweepBelow
    SweepLineTable table_;
    LineSolveResult res_;

    // The board probes start from, the one a probe is played on, and per cell
    // the values that need no probe (bit 0 FULL, bit 1 EMPTY).
    Board blank_{}, board_{}, probed_{};
    alignas(64) std::uint64_t noted_[KW][kLines] = {};
    __m128i opened_[4];  // open() of (opened_row_, opened_col_)
    int opened_row_ = -1, opened_col_ = -1, known_ = 0;
    int depth_ = 0;
    std::uint64_t last_node_ = 0;
    std::vector<std::uint64_t> node_at_;  // by depth, on the path to this node
    std::vector<Fixpoint> fixpoints_;     // by fixpoint()
    std::unique_ptr<std::uint64_t[], FreeDeleter> kept_;  // their boards, fixpoint_words_ each
    std::size_t fixpoint_words_ = 0;
};
