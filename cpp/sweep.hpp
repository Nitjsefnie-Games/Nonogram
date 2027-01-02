#pragma once
// The sweep: counts a region by branching on its first unknown cell row by row or
// column by column (see race_sweeps in search.cpp, which includes this file inside
// its namespace). Each depth has a frame of its own, begun as a copy of its
// parent's, so nothing is ever reverted.

constexpr std::uint64_t kContradiction = 0x5555555555555555ULL;  // as a content's first delta: no cell settles by xor 1

// A sweep's table holds 96 bits of a hash: among 2^24 contents of a line two then
// share a language hash with probability 2^-49 at most.
inline __m128i low96(__m128i x) { return _mm_and_si128(x, _mm_set_epi32(0, -1, -1, -1)); }
inline __m128i high96(__m128i x) { return _mm_and_si128(x, _mm_set_epi32(-1, -1, -1, 0)); }
inline bool none(__m128i x) { return _mm_testz_si128(x, x); }
#ifdef __AVX512F__
// Two entries of a table that doubles, 32 bytes each with the key in front: those whose
// key has `bit` go to `far`, the others to `near`, in their order and with zeros behind.
// one: the second belongs to the first. No branch, as none of this can be foreseen.
inline void part(const void* two, std::size_t bit, bool one, void* near, void* far) {
    const __m512i x = _mm512_load_si512(two);
    const unsigned has = _mm512_test_epi64_mask(x, _mm512_set1_epi64(static_cast<long long>(bit)));
    const unsigned first = has & 1, second = (has >> (one ? 0 : 4)) & 1;
    const __mmask8 goes = static_cast<__mmask8>(first * 0x0F | second * 0xF0);
    _mm512_store_si512(near, _mm512_maskz_compress_epi64(static_cast<__mmask8>(~goes), x));
    _mm512_store_si512(far, _mm512_maskz_compress_epi64(goes, x));
}
#endif

// The language hash is that of the choices left once the cells in `settled` are.
template <int LW>
struct SolvedLine {
    __m128i key;                 // hash of the line's tag and content
    __m128i lang;                // zero: no unknown cell left; unasked(): not worked out yet
    Cells<LW> settled, full;     // full: those of them that are FULL
    bool fits = true;            // false on a contradiction
};

// Nine in ten contents settle no more than kFew cells, and those lie in the entry;
// the others take both slots, the second as the cells and those FULL.
struct alignas(32) SweepLine {
    static constexpr int kFew = 7;
    static constexpr unsigned kMany = 0x40, kDead = 0x80;
    __m128i a, b;  // a: the key's low 96 bits and four cells; b: three cells, the state, 96 bits of the language hash

    bool is(__m128i key) const { return none(low96(_mm_xor_si128(a, key))); }
    __m128i lang() const { return high96(b); }
    // A byte for each cell, twice the position and one more if FULL, and on top
    // the state: how many they are, kMany or kDead.
    std::uint64_t cells() const {
        std::uint64_t c;
        std::memcpy(&c, reinterpret_cast<const char*>(this) + 12, 8);
        return c;
    }
    unsigned state() const { return static_cast<unsigned>(cells() >> 56); }
    const std::uint64_t* many() const { return reinterpret_cast<const std::uint64_t*>(this + 1); }
};

// 32 bytes for a line of up to 64 cells, so that both slots of a key are in one
// cache line.
template <int KW>
struct alignas(KW <= 2 ? 32 : 64) ProbeLine {
    __m128i key;
    std::uint64_t delta[KW];  // xor onto the content's key words
    bool is(__m128i k) const { return none(_mm_xor_si128(key, k)); }
};

// Each key has two slots, the last one asked for first. Few enough to stay near the
// L3 cache's share, as a line is solved again in fewer cycles than its entry takes
// from memory: with entries of 64 bytes, 512 MB took hard/3867, medium/18297 and
// easy_large/27174 15 to 16% more cycles for 8% fewer instructions at most, and 16
// and 32 MB up to 7% more than 64 (level with these of 32 bytes). Not shipped: keys
// and hashes in one cache line, the cells they settle in another (hard/3867 +25%
// cycles, +73% with those fetched once asked for); a line keyed by the choices left
// when last settled (hard/3867 43% more misses, as the key then depends on the way
// there).
template <class Line>
class SweepLineTable {
public:
    void init(std::size_t budget_bytes) {
        max_slots_ = kMinSlots;
        while (max_slots_ < kMaxSlots && max_slots_ * 2 * sizeof(Line) <= budget_bytes) max_slots_ *= 2;
        alloc(kMinSlots);
    }
    void prefetch(__m128i key) const { __builtin_prefetch(&slots_[index(key)]); }
    Line* find(__m128i key) {
        Line &first = slots_[index(key)], &second = slots_[index(key) + 1];
        if (__builtin_expect(first.is(key), 1)) return &first;
        if (!second.is(key)) return nullptr;
        std::swap(first, second);
        return &first;
    }
    // To be solved into where it lies: a copy of an entry just written word by
    // word waits for the store queue.
    Line* insert(__m128i key) {
        if (++count_ * 4 > slots_.size() * 3 && slots_.size() < max_slots_) grow();
        Line* const e = make_room(key);
        *e = Line{};
        e->key = key;
        return e;
    }

private:
    static constexpr std::size_t kMinSlots = 512, kMaxSlots = std::size_t{1} << 20;
    std::size_t index(__m128i key) const { return static_cast<std::size_t>(_mm_cvtsi128_si64(key)) & mask_; }
    Line* make_room(__m128i key) {
        const std::size_t i = index(key);
        slots_[i + 1] = slots_[i];  // empty only where slot i is
        return &slots_[i];
    }
    void alloc(std::size_t n) {
        slots_.assign(n, true, max_slots_);
        mask_ = n - 2;
    }
    void grow() {
        const std::size_t before = slots_.size();
        const std::size_t after = before * (before == kMinSlots ? 8 : 2);
        if (slots_.extend(after)) {
            mask_ = after - 2;
#ifdef __AVX512F__
            if (sizeof(Line) == 32 && after == 2 * before) {
                for (std::size_t i = 0; i < before; i += 2) part(&slots_[i], before, false, &slots_[i], &slots_[i + before]);
                return;
            }
#endif
            for (std::size_t i = 0; i < before; i += 2) {
                const Line line[2] = {slots_[i + 1], slots_[i]};
                slots_[i] = slots_[i + 1] = Line{};
                for (const Line& e : line) if (!none(e.key)) *make_room(e.key) = e;
            }
            return;
        }
        HugeArray<Line> old;
        old.swap(slots_);
        alloc(after);
        for (const Line& e : old) if (!_mm_testz_si128(e.key, e.key)) *make_room(e.key) = e;
    }
    HugeArray<Line> slots_;
    std::size_t mask_ = 0, count_ = 0, max_slots_ = 0;
};

// Not shipped: hashes that keep like contents of a line in one 4 KB page (a third
// fewer TLB misses, but hard/3867 +3% and medium/18297 +4 to +7% cycles); its first
// entry and mask in locals of answer() (+0.6 to +3.2% instructions on five
// puzzles); fetching with the non-temporal hint (cycles hard/3867 +1%, medium/18297
// +2%); a table of the last 8k to 16k entries in front, which would answer 82 to
// 86% of the lookups (hard/3867 and medium/18297 +15 to +49% cycles, by when the
// far entry is fetched). Not built: entries of 16 bytes, as 97% of hard/3867's
// misses are contents never met before.
class SweepTable {
public:
    void init(std::size_t budget_bytes) {
        max_pairs_ = kMinPairs;
        while (max_pairs_ < kMaxPairs && max_pairs_ * 2 * sizeof(Pair) <= budget_bytes) max_pairs_ *= 2;
        alloc(kMinPairs);
    }
    void prefetch(__m128i key) const { __builtin_prefetch(&pairs_[index(key)]); }
    void prefetch(std::uint64_t key) const { __builtin_prefetch(&pairs_[static_cast<std::size_t>(key) & mask_]); }
    SweepLine* find(__m128i key) {
        SweepLine* const e = pairs_[index(key)].e;
        if (__builtin_expect(e[0].is(key), 1)) return e;
        if (!e[1].is(key) || (e[0].state() & SweepLine::kMany)) return nullptr;
        std::swap(e[0], e[1]);
        return e;
    }
    SweepLine* insert(const SweepLine& a, const SweepLine* many) {
        if (++count_ * 2 > pairs_.size() * 3 && pairs_.size() < max_pairs_) grow();
        return place(a, many);
    }

private:
    struct alignas(64) Pair { SweepLine e[2]; };
    static constexpr std::size_t kMinPairs = 512, kMaxPairs = std::size_t{1} << 20;
    std::size_t index(__m128i key) const { return static_cast<std::size_t>(_mm_cvtsi128_si64(key)) & mask_; }
    SweepLine* place(const SweepLine& a, const SweepLine* many) {
        SweepLine* const e = pairs_[index(a.a)].e;
        if (many) e[1] = *many;
        else if (e[0].state() & SweepLine::kMany) e[1] = SweepLine{};
        else e[1] = e[0];
        e[0] = a;
        return e;
    }
    void alloc(std::size_t n) {
        pairs_.assign(n, true, max_pairs_);
        mask_ = n - 1;
    }
    void grow() {
        const std::size_t before = pairs_.size();
        const std::size_t after = before * (before == kMinPairs ? 8 : 2);
        if (pairs_.extend(after)) {
            mask_ = after - 1;
#ifdef __AVX512F__
            if (after == 2 * before) {
                for (std::size_t i = 0; i < before; ++i) part(&pairs_[i], before, pairs_[i].e[0].state() & SweepLine::kMany, &pairs_[i], &pairs_[i + before]);
                return;
            }
#endif
            for (std::size_t i = 0; i < before; ++i) put(std::exchange(pairs_[i], Pair{}));
            return;
        }
        HugeArray<Pair> old;
        old.swap(pairs_);
        alloc(after);
        for (const Pair& p : old) put(p);
    }
    void put(const Pair& p) {
        const bool many = p.e[0].state() & SweepLine::kMany;
        if (!many && !none(p.e[1].a)) place(p.e[1], nullptr);
        if (!none(p.e[0].a)) place(p.e[0], many ? &p.e[1] : nullptr);
    }
    HugeArray<Pair> pairs_;
    std::size_t mask_ = 0, count_ = 0, max_pairs_ = 0;
};

// Cells of a region, by row and by column, whose lines leave them their choices
// whatever its other cells hold: the region's count is the product of its parts',
// though they share lines.
struct RegionPart { Cells<2> cells[2][kMaxFastCells]; int unknown = 0; };

class SweeperBase {
public:
    virtual ~SweeperBase() = default;
    // The current region of the picture becomes the sweep's root.
    virtual void load(const Picture& pic) = 0;
    // The parts of that region, the largest first, or none when it is one.
    virtual std::vector<RegionPart> parts(const Picture& pic) const = 0;
    // Its rows or columns for LayerCount, as far as the region reaches; none when that
    // is too long for it.
    virtual std::vector<LayerCount::Line> lines(int s) const = 0;
    // The table gets that region's count, found otherwise than by run().
    virtual void counted(u128 count, std::uint64_t nodes) = 0;
    // Counts it in the way of state.sweep_way into state.result; false when
    // stopped.
    virtual bool run() = 0;
    // About how many nodes a sweep that goes `way` takes, from `sampled`
    // states of each layer; past `enough` it returns what it has. Each `round`
    // samples others.
    static constexpr std::size_t kSampled = 32;
    virtual double estimate(SweepWay way, double enough, std::size_t sampled = kSampled, int round = 0) = 0;
    // The region's lines that a sweep in direction `dir` crosses.
    virtual int crossed(int dir) const = 0;
    // Swaps each two neighbouring lines that take fewer states the other way
    // round, for every later sweep in direction `dir`. True when it swapped
    // any.
    virtual bool tune(int dir, std::size_t sampled) = 0;
    // Takes over the lines' orders of another sweeper of the same picture.
    virtual void follow(const SweeperBase& other) = 0;
    virtual void untune() = 0;

    // The board to probe on, at a node of this branch depth. `grown`: the
    // node's last board with more cells settled. False when none is: what was
    // probed on it holds.
    virtual bool load_probes(const Picture& pic, int depth, bool grown) = 0;
    // The known cells once (row, col) is FULL and EMPTY with all that follows,
    // -1 for a contradiction. Skipped is the probe of a value that an earlier
    // probe since load_probes settled, itself filling fewer cells than the best
    // of its time: line propagation is monotone, so that value is consistent
    // and fills no more, and any fill below best stands in for it. (next_row,
    // next_col) is the cell probed after this one. agree: see settle_agreed().
    // Not shipped: skipping too where the other value fills less than best or
    // contradicts (easy_large/27174 -0.2% instructions, two others level).
    struct Fills { std::int16_t full, empty; bool agree = false; };
    virtual Fills probe(int row, int col, int next_row, int next_col, int best) = 0;
    virtual Fills probed(int row, int col) const = 0;
    // Settles on the picture the cells that both values of the last probe
    // settled alike: whichever is right, they are.
    virtual void settle_agreed(Picture& pic, Trail& trail) const = 0;
};

template <int W> struct LineWords;
template <> struct LineWords<1> { typedef long long T __attribute__((vector_size(32))); };
template <> struct LineWords<2> { typedef long long T __attribute__((vector_size(64))); };

// W: the words of a set of the region's lines or cells. On a board of more than 64
// lines a sweep numbers both from the region's first, so that nearly all regions
// take one word (hard/3867 -15% instructions); the others go to a sweeper of two.
template <int KW, int W = 1>
class Sweeper final : public SweeperBase {
    static constexpr int LW = (KW + 1) / 2;  // 64-bit words of a set of the board's lines
    using Set = Cells<W>;
    using BoardSet = Cells<LW>;
    static constexpr bool MOVED = W < LW;  // the region's numbers are not the board's
    // base: what the frame's key holds beside the region.
    struct Region { Set lines[2]; __m128i base; bool whole; };
    // A line along the sweep. A cell settles by one xor onto it (see here_),
    // and one onto the hash of the line across.
    struct alignas(32 * W) Line {
        using Words = typename LineWords<W>::T;
        Words v;  // the hash, the unknown cells, the FULL ones
        __m128i hash() const { return load128(this); }
        std::uint64_t word(int k) const { return reinterpret_cast<const std::uint64_t*>(this)[k]; }
        Set open() const { Set c; for (int w = 0; w < W; ++w) c.w[w] = word(2 + w); return c; }
        Set full() const { Set c; for (int w = 0; w < W; ++w) c.w[w] = word(2 + W + w); return c; }
        // By reference, as returning 64 bytes without AVX-512 draws a warning.
        static void put(__m128i hash, Words& v) {
#ifdef __AVX512F__
            if constexpr (W == 2) { v = reinterpret_cast<Words>(_mm512_zextsi128_si512(hash)); return; }
#endif
            if constexpr (W == 1) { v = reinterpret_cast<Words>(_mm256_zextsi128_si256(hash)); return; }
            v = Words{};
            v[0] = _mm_cvtsi128_si64(hash);
            v[1] = _mm_extract_epi64(hash, 1);
        }
        static Line of(__m128i hash, const Set& open, const Set& full) {
            Line l;
            put(hash, l.v);
            for (int w = 0; w < W; ++w) { l.v[2 + w] = static_cast<long long>(open.w[w]); l.v[2 + W + w] = static_cast<long long>(full.w[w]); }
            return l;
        }
    };
    static __m128i low128(const typename Line::Words& v) {
        if constexpr (W == 1) return _mm256_castsi256_si128(reinterpret_cast<__m256i>(v));
        return _mm_set_epi64x(v[1], v[0]);
    }
    struct Head { __m128i key; Set live[2]; };  // live: the lines with unknown cells
    // across: the hashes of the lines the sweep crosses. con: what each row and
    // each column adds to the state key. Not shipped: cells beside every line's
    // hash (3% fewer instructions, but a frame a fifth larger and cycles
    // level); cells alone, hashed at each lookup (a third smaller, 3 to 6% more
    // cycles).
    struct Frame { Head* h; Line* along; __m128i *across, *con[2]; };

public:
    Sweeper(SolveState& st, const std::vector<const LineSpec*>& rows, const std::vector<const LineSpec*>& cols, std::size_t budget)
        : st_(st), specs_{&rows, &cols}, n_{static_cast<int>(rows.size()), static_cast<int>(cols.size())} {
        for (int s = 0; s < 2; ++s) {
            for (int i = 0; i < n_[s]; ++i) {
                const std::uint64_t t = static_cast<std::uint64_t>((*specs_[s])[static_cast<std::size_t>(i)]->id) * 2 + (s == 1 ? g_tag_col_bit : 0);
                const StateTable::Key a = line_seed(t | (1ULL << 42));
                tag_[s][i] = load128(&a);
            }
        }
        budget_ = budget;
    }

    // Apart, as most puzzles that need probes need no sweep.
    __attribute__((noinline)) void init_sweeps() {
        table_.init(budget_);
        ::new (static_cast<void*>(&order_)) Order;
        ::new (static_cast<void*>(settle_)) Settle[2];
        ::new (static_cast<void*>(root_cells_)) LineCells<LW>[2][kMaxFastCells];
        all_ends_ = std::make_unique<Ends[]>(4 * kMaxFastCells);
        unasked_.reset(new Unasked[kUnaskedKept]);  // not zeroed: some pages
        for (int s = 0; s < 2; ++s) {
            for (int i = 0; i < n_[s]; ++i) {
                const StateTable::Key b = line_seed(static_cast<std::uint64_t>(i) | (1ULL << (40 + s)));
                seed_[s][i] = load128(&b);
            }
        }
        for (int p = 0; p < kMaxFastCells; ++p) {
            for (int v = 0; v < 2; ++v) {
                const StateTable::Key z = line_seed(static_cast<std::uint64_t>(2 * p + v) | (1ULL << 43));
                const StateTable::Key y = line_seed(static_cast<std::uint64_t>(2 * p + v) | (1ULL << 44));
                cell_[p][v] = load128(&z);
                place_[v][p] = load128(&y);
            }
        }
        for (int s = 0; s < 2; ++s) clues_alike_[s] = clues_alike(s);
        if (clues_alike_[0] || clues_alike_[1]) turned_.assign(kTurned);
        if (!MOVED) lay_constants(0, 0);
        untune();
        const int most = std::min(std::max(n_[0], n_[1]), 64 * W);
        most_bytes_ = round(sizeof(Head)) + static_cast<std::size_t>((most + 7) & ~7) * sizeof(Line) + 3 * round(static_cast<std::size_t>(most) * sizeof(__m128i));
    }

    void load(const Picture& pic) override {
        if (!all_ends_) init_sweeps();
        BoardSet live[2];
        __m128i key = _mm_setzero_si128();
        int unknown = 0;
        for (int s = 0; s < 2; ++s) {
            const std::vector<char>& in = s == 0 ? st_.region_row : st_.region_col;
            int first = n_[s], end = 0;
            for (int i = 0; i < n_[s]; ++i) {
                __m128i& h = root_hash_[s][i];
                h = root_con_[s][i] = _mm_setzero_si128();
                LineCells<LW> c = line_cells<LW, KW>((s == 0 ? pic.row_keys : pic.col_keys).data() + i * KW);
                if (st_.part != nullptr) c = only_part(s, i, c);
                root_cells_[s][i] = c;
                if (!in.empty() && !in[static_cast<std::size_t>(i)]) continue;
                h = tag_[s][i];
                for (int p = 0; p < n_[1 - s]; ++p)
                    if (!c.unknown.has(p)) h = _mm_xor_si128(h, cell_[p][c.full.has(p)]);
                const SweepLine* e = table_.find(h);
                if (e == nullptr) e = miss(s, i, c, h);
                const __m128i lang = e->lang();
                if (none(lang)) continue;
                root_con_[s][i] = line_share(seed_[s][i], same(lang, unasked()) ? language(s, i, c, h) : lang);
                key = _mm_add_epi64(key, root_con_[s][i]);
                live[s].add(i);
                if (s == 0) unknown += c.unknown.count();
                first = std::min(first, i); end = i + 1;
            }
            base_[s] = !MOVED || end == 0 ? 0 : first;
            span_[s] = end - base_[s];
        }
        if constexpr (W < LW) {
            wide_ = std::max(span_[0], span_[1]) > 64 * W;
            if (wide_) {
                if (!wider_) wider_ = std::make_unique<Sweeper<KW, LW>>(st_, *specs_[0], *specs_[1], budget_);
                wider_->load(pic);
                return;
            }
        }
        for (int s = 0; MOVED && s < 2; ++s) {
            twice_[s] = 0x02020202020202ULL * static_cast<std::uint64_t>(base_[s]);
            lay_constants(s, base_[s]);
            std::copy_n(seed_[s] + base_[s], span_[s], seed_here_[s]);
        }
        root_key_ = key;
        root_ = Region{{window(live[0], 0), window(live[1], 1)}, _mm_setzero_si128(), unknown == pic.unknown_count};
        large_ = unknown > g_sweep_below;
        marks_.clear();
        frames_ = static_cast<std::size_t>(pic.unknown_count) + 3;
    }

    std::vector<RegionPart> parts(const Picture& pic) const override {
        std::vector<int> up;  // a forest over the lines' parts, joined by the unknown cells
        const auto find = [&](int x) {
            while (up[static_cast<std::size_t>(x)] != x) x = up[static_cast<std::size_t>(x)] = up[static_cast<std::size_t>(up[static_cast<std::size_t>(x)])];
            return x;
        };
        int first[2][kMaxFastCells];
        bool cut = false;
        BoardSet cuts[2][kMaxFastCells], open[kMaxFastCells];  // open: by row
        for (int s = 0; s < 2; ++s) {
            const std::vector<char>& in = s == 0 ? st_.region_row : st_.region_col;
            for (int i = 0; i < n_[s]; ++i) {
                if (!in.empty() && !in[static_cast<std::size_t>(i)]) continue;
                const LineCells<LW> c = line_cells<LW, KW>((s == 0 ? pic.row_keys : pic.col_keys).data() + i * KW);
                const BlockSpec& spec = (*specs_[s])[static_cast<std::size_t>(i)]->blocks;
                const int n = n_[1 - s];
                if (s == 0) open[i] = st_.part == nullptr ? c.unknown : c.unknown & part_cells(s, i);
                if (c.unknown.any() && spec.takes(n)) {
                    if (BlockSpec::words(n) == 1) cuts[s][i].w[0] = spec.cuts<1>(n, Cells<1>{{c.unknown.w[0]}}, Cells<1>{{c.full.w[0]}}).w[0];
                    else if constexpr (LW == 2) cuts[s][i] = spec.cuts<2>(n, c.unknown, c.full);
                    for (BoardSet left = cuts[s][i]; left.any() && !cut; left = left.minus(BoardSet::only(left.first()))) {
                        const BoardSet before = c.unknown.below_only(static_cast<unsigned>(left.first()));
                        cut = before.any() && c.unknown.minus(before).any();
                    }
                }
                first[s][i] = static_cast<int>(up.size());
                for (int k = cuts[s][i].count(); k >= 0; --k) up.push_back(static_cast<int>(up.size()));
            }
        }
        const auto part = [&](int s, int i, int p) { return find(first[s][i] + cuts[s][i].below_only(static_cast<unsigned>(p) + 1).count()); };
        const auto each_cell = [&](const auto& f) {
            for (int i = 0; i < n_[0]; ++i)
                for (int w = 0; w < LW; ++w)
                    for (std::uint64_t m = open[i].w[w]; m != 0; m &= m - 1) f(i, 64 * w + __builtin_ctzll(m));
        };
        if (!cut) return {};
        each_cell([&](int row, int col) { up[static_cast<std::size_t>(part(0, row, col))] = part(1, col, row); });
        int last = -1;
        bool one = true;
        each_cell([&](int row, int col) { const int p = part(0, row, col); one = one && (last < 0 || last == p); last = p; });
        std::vector<RegionPart> parts;
        if (one) return parts;
        std::vector<int> number(up.size(), -1);
        each_cell([&](int row, int col) {
            int& k = number[static_cast<std::size_t>(part(0, row, col))];
            if (k < 0) { k = static_cast<int>(parts.size()); parts.emplace_back(); }
            RegionPart& p = parts[static_cast<std::size_t>(k)];
            p.cells[0][row].add(col);
            p.cells[1][col].add(row);
            ++p.unknown;
        });
        std::sort(parts.begin(), parts.end(), [](const RegionPart& a, const RegionPart& b) { return a.unknown > b.unknown; });
        return parts;
    }

    std::vector<LayerCount::Line> lines(int s) const override {
        const auto taken = [&](int side, int i) {
            const std::vector<char>& in = side == 0 ? st_.region_row : st_.region_col;
            return (in.empty() || in[static_cast<std::size_t>(i)]) && root_cells_[side][i].unknown.any();
        };
        int from[2], to[2];  // of each side, the lines between which the region lies
        for (int a = 0; a < 2; ++a) {
            from[a] = 0; to[a] = n_[a];
            while (from[a] < to[a] && !taken(a, from[a])) ++from[a];
            while (from[a] < to[a] && !taken(a, to[a] - 1)) --to[a];
        }
        const int first = from[1 - s], end = to[1 - s], cells = end - first;
        if (cells <= 0 || cells > LayerCount::kMaxCells) return {};
        std::vector<LayerCount::Line> lines(static_cast<std::size_t>(to[s] - from[s]));
        for (int i = from[s]; i < to[s]; ++i) {
            if (!taken(s, i)) continue;
            const BlockSpec& clue = (*specs_[s])[static_cast<std::size_t>(i)]->blocks;
            if (!clue.takes(n_[1 - s])) return {};
            const LineCells<LW>& c = root_cells_[s][i];
            LayerCount::Line& line = lines[static_cast<std::size_t>(i - from[s])];
            for (int p = first; p < end; ++p) {
                line.open |= std::uint64_t{c.unknown.has(p)} << (p - first);
                line.full |= std::uint64_t{c.full.has(p)} << (p - first);
            }
            // The blocks before those cells and behind them are left out, and of one
            // that reaches in, its cells outside.
            line.len.assign(clue.len, clue.len + clue.blocks);
            int block[2] = {0, clue.blocks};  // those that stay
            for (const int step : {1, -1}) {
                int& b = block[step < 0];
                int run = 0;
                for (int p = step > 0 ? 0 : n_[1 - s] - 1; p != (step > 0 ? first : end - 1); p += step) {
                    if (c.full.has(p)) ++run;
                    else if (run > 0) { b += step; run = 0; }
                }
                if (run == 0) continue;
                const int edge = step > 0 ? first : end - 1, k = step > 0 ? b : b - 1;
                if (k < 0 || k >= clue.blocks || c.unknown.has(edge)) return {};
                unsigned char& len = line.len[static_cast<std::size_t>(k)];
                if (!c.full.has(edge)) { b += step; continue; }
                if (len <= run) return {};
                len = static_cast<unsigned char>(len - run);
            }
            if (block[0] > block[1]) return {};
            line.len.assign(line.len.begin() + block[0], line.len.begin() + block[1]);
        }
        return lines;
    }
    void counted(u128 count, std::uint64_t nodes) override {
        st_.state_evictions += st_.state_cache.insert_any(StateTable::normalize(static_cast<std::uint64_t>(_mm_cvtsi128_si64(root_key_)), static_cast<std::uint64_t>(_mm_extract_epi64(root_key_, 1))), count, nodes);
    }

    bool run() override {
        if (wide_) return wider_->run();
        start(st_.sweep_way);
        copy(frame(0), frame(1), root_);
        return st_.crew != nullptr ? node<true>(1, 2, 3, root_) : node<false>(1, 2, 3, root_);
    }

    // A sweep's nodes come in layers, by their first unknown cell. Of each
    // layer `sampled` states at most are kept, each weighted by the number it
    // stands for, and searched one node further (Chen's estimate of a tree, on
    // a graph: sample() joins what meets). A state that the table holds costs
    // its node only.
    double estimate(SweepWay way, double enough, std::size_t sampled, int round) override {
        if (wide_) return wider_->estimate(way, enough, sampled, round);
        const int dir = way.dir;
        start(way);
        sample_root(dir);
        salt_ += static_cast<std::uint64_t>(round) * 0x9E3779B97F4A7C15ULL;
        const double total = advance(dir, kMaxFastCells, enough, sampled);
        drop(layers_);
        return total;
    }

    int crossed(int dir) const override { return wide_ ? wider_->crossed(dir) : root_.lines[1 - (dir >> 1)].count(); }

    bool tune(int dir, std::size_t sampled) override {
        if (wide_) return wider_->tune(dir, sampled);
        start(SweepWay{dir});
        sample_root(dir);
        std::vector<int> places;  // of the region's lines
        for (int k = 0; k < span_[along_]; ++k)
            if (root_.lines[along_].has(order_.line[k])) places.push_back(k);
        // first, second, last: the states where the first line of a pair
        // begins, where it ends, and where both have.
        Layers first = std::exchange(layers_, {}), second = copied(first), last;
        layers_.swap(second);
        double one = advance(dir, places[0] + 1, HUGE_VAL, sampled), two = 0;
        layers_.swap(second);
        bool swapped = false;
        for (std::size_t j = 0; j + 1 < places.size() && !first.empty(); ++j) {
            const int a = places[j], b = places[j + 1];
            layers_ = copied(second);
            two = advance(dir, b + 1, HUGE_VAL, sampled);
            last.swap(layers_);
            swap_lines(dir, a, b);
            layers_ = std::move(first);
            sort_layers(dir);
            const double other = advance(dir, a + 1, HUGE_VAL, sampled);
            Layers middle = copied(layers_);
            const double more = advance(dir, b + 1, HUGE_VAL, sampled);
            if (other + more < kTuneGain * (one + two)) {
                swapped = true;
                drop(second);
                drop(last);
                second = std::move(middle);
                last = std::move(layers_);
                two = more;
            } else {
                swap_lines(dir, a, b);
                drop(middle);
                drop(layers_);
            }
            layers_.clear();
            first = std::move(second);
            second = std::move(last);
            last.clear();
            one = two;
        }
        drop(first);
        drop(second);
        return swapped;
    }
    void follow(const SweeperBase& other) override {
        const Sweeper& o = static_cast<const Sweeper&>(other);
        if (!all_ends_) init_sweeps();
        std::memcpy(orders_, o.orders_, sizeof orders_);
        std::copy_n(o.all_ends_.get(), 4 * kMaxFastCells, all_ends_.get());
        if constexpr (W < LW) {
            if (!o.wider_) return;
            if (!wider_) wider_ = std::make_unique<Sweeper<KW, LW>>(st_, *specs_[0], *specs_[1], budget_);
            wider_->follow(*o.wider_);
        }
    }
    void untune() override {
        for (int dir = 0; dir < 4; ++dir) {
            const int n = n_[dir >> 1];
            for (int k = 0; k < n; ++k) orders_[dir][k] = dir & 1 ? n - 1 - k : k;
        }
        if (wider_) wider_->untune();
    }

    BoardSet part_cells(int s, int i) const {
        BoardSet c;
        for (int w = 0; w < LW; ++w) c.w[w] = st_.part->cells[s][i].w[w];
        return c;
    }
    // Line i of side s with the cells beside the part as in some filling, in a
    // row not always as in the columns.
    LineCells<LW> only_part(int s, int i, LineCells<LW> c) {
        const BoardSet mine = part_cells(s, i);
        if (!mine.any()) return LineCells<LW>{BoardSet{}, c.full};
        while (c.unknown.minus(mine).any()) {
            c.unknown = c.unknown ^ BoardSet::only(c.unknown.minus(mine).first());  // EMPTY
            SolvedLine<LW> e{};
            solve(s, i, c, e);
            c = LineCells<LW>{c.unknown ^ e.settled, c.full | e.full};
        }
        return c;
    }

    void start(const SweepWay& way) {
        const int dir = way.dir;
        along_ = dir >> 1;
        across_last_ = way.last;
        across_first_ = Set{};
        for (Set left = root_.lines[1 - along_]; across_first_.count() < way.across && left.any();) {
            const Set line = Set::only(way.last ? left.last() : left.first());
            across_first_ = across_first_ | line;
            left = left.minus(line);
        }
        ends_ = all_ends_.get() + dir * kMaxFastCells + base_[along_];
        for (int k = 0, at = 0; k < n_[along_]; ++k) {
            const int l = orders_[dir][k] - base_[along_];
            if (l < 0 || l >= span_[along_]) continue;
            order_.place[at] = k;
            order_.line[at++] = l;
        }
        arrange();
        tuned_ = !std::is_sorted(order_.line, order_.line + span_[along_], [dir](int a, int b) { return dir & 1 ? a > b : a < b; });
        lay_out();
        if (frames_ * frame_bytes_ > mem_bytes_) {
            mem_bytes_ = frames_ * frame_bytes_;
            mem_.reset(static_cast<unsigned char*>(std::aligned_alloc(64, mem_bytes_)));
            if (!mem_) throw std::bad_alloc();
        }
        const Frame f = frame(0);
        f.h->key = root_key_;
        for (int s = 0; s < 2; ++s) {
            f.h->live[s] = root_.lines[s];
            std::copy_n(root_con_[s] + base_[s], span_[s], f.con[s]);
        }
        std::copy_n(root_hash_[1 - along_] + base_[1 - along_], span_[1 - along_], f.across);
        for (int i = 0; i < span_[along_]; ++i) {
            const LineCells<LW>& c = root_cells_[along_][base_[along_] + i];
            f.along[i] = Line::of(root_hash_[along_][base_[along_] + i], window(c.unknown, 1 - along_), Set{});  // cells() has the root's FULL ones
        }
    }

    bool load_probes(const Picture& pic, int depth, bool grown) override {
        if (grown && known_ == n_[0] * n_[1] - pic.unknown_count) return false;
        if (fixpoints_.empty()) init_probes();
        for (int s = 0; s < 2; ++s) {
            const std::uint64_t* k = (s == 0 ? pic.row_keys : pic.col_keys).data();
            for (int i = 0; i < n_[s]; ++i)
                for (int w = 0; w < KW; ++w) board_.at(s, w, i) = *k++ ^ blank_.at(s, w, i);
        }
        for (int w = 0; w < kPlanes; ++w) std::fill_n(noted_ + w * kLines, wide(0), 0);
        known_ = n_[0] * n_[1] - pic.unknown_count;
        opened_row_ = -1;
        depth_ = depth;
        if (static_cast<std::size_t>(depth) >= node_at_.size()) node_at_.resize(static_cast<std::size_t>(depth) + 1);
        if (!grown) {
            if (++last_node_ == 0) {  // all numbers used: none of the kept ones holds
                std::fill(fixpoints_.begin(), fixpoints_.end(), Fixpoint{});
                std::fill(node_at_.begin(), node_at_.end(), 0);
                last_node_ = 1;
            }
            node_at_[static_cast<std::size_t>(depth)] = last_node_;
        }
        return true;
    }

    Fills probe(int row, int col, int next_row, int next_col, int best) override {
        __m128i h[4];
        if (row == opened_row_ && col == opened_col_) std::memcpy(h, opened_, sizeof h);
        else open(row, col, h);
        open(next_row, next_col, opened_);
        opened_row_ = next_row;
        opened_col_ = next_col;
        prefetch_fixpoint(fixpoint(next_row, next_col, FULL));
        prefetch_fixpoint(fixpoint(next_row, next_col, EMPTY));
        const std::uint64_t noted = noted_[Board::place(col >> 5, row)] >> (2 * (col & 31));
        int full = known_, empty = known_;
        Probe &x = probes_[0], &y = probes_[1];
        if (noted & 1) { g_stat_probe_skips += g_debug_stats; x.open = false; }
        else full = begin_probe(x, row, col, FULL, h);
        if (noted & 2) { g_stat_probe_skips += g_debug_stats; y.open = false; }
        else empty = begin_probe(y, row, col, EMPTY, h + 2);
        while (x.open || y.open) {
            if (x.open && !go_on(x)) full = end_probe(x, best);
            if (y.open && !go_on(y)) empty = end_probe(y, best);
        }
        Fills f{static_cast<std::int16_t>(full), static_cast<std::int16_t>(empty)};
        if (full > known_ + 1 && empty > known_ + 1 && (noted & 3) == 0) {
            std::uint64_t any = 0;
            for (int w = 0; w < kPlanes; ++w)
                for (int i = 0; i < wide(0); ++i) any |= agreed(w * kLines + i);
            f.agree = any != 0;
        }
        probed_[static_cast<std::size_t>(row * n_[1] + col)] = f;
        return f;
    }
    Fills probed(int row, int col) const override { return probed_[static_cast<std::size_t>(row * n_[1] + col)]; }

    void settle_agreed(Picture& pic, Trail& trail) const override {
        for (int w = 0; w < KW; ++w) {
            for (int i = 0; i < n_[0]; ++i) {
                for (std::uint64_t m = agreed(Board::place(w, i)); m != 0; m &= m - 1) {
                    const int b = __builtin_ctzll(m), col = 32 * w + (b >> 1);
                    pic.set_known(i, col, (probes_[0].board.at(0, w, i) >> (b - 1)) & 1 ? FULL : EMPTY);
                    trail.changed_cell_indices.push_back(trail_pack(i, col));
                    stamp_cell(i, col);
                    pic.mark_row_dirty(i);
                    pic.mark_col_dirty(col);
                }
            }
        }
    }

private:
    // In a word of the rows.
    std::uint64_t agreed(int at) const {
        const std::uint64_t a = probes_[0].board.k[0][at], b = probes_[1].board.k[0][at];
        return a & b & ~board_.k[0][at] & ~((a ^ b) << 1) & kUnknownBits;
    }
    // --- Probes ---
    // A board as cell masks: per side and key word, one word per line with two
    // bits per cell, 0 unknown, 2 EMPTY, 3 FULL (a key xor the key of the
    // line's blank), so the union of two boards is an or. Lines of two words
    // have both side by side, to be hashed and settled as one; of the others
    // the first words of all lines come first, then the second ones.
    static constexpr int kLines = 32 * KW;
    static constexpr bool PAIRS = KW == 2;
    static constexpr int kPlanes = PAIRS ? 1 : KW;
    struct alignas(64) Board {
        std::uint64_t k[2][KW * kLines];
        static int place(int w, int i) { return PAIRS ? 2 * i + w : w * kLines + i; }
        std::uint64_t& at(int s, int w, int i) { return k[s][place(w, i)]; }
        const std::uint64_t& at(int s, int w, int i) const { return k[s][place(w, i)]; }
    };
    int wide(int s) const { return (PAIRS ? 2 : 1) * span(s); }  // the words of a plane
    // Where the last long probe of a cell to a value ended, at which node. What
    // a value implies on a board it implies on every board grown from it, so a
    // probe at that node or below starts from there, and one that settles the
    // cell to the value takes all of it at once. Not shipped: two or four a
    // value by the node's depth (easy_large/27174: 8 and 14% fewer lookups,
    // cycles +1 and +8%); joining the longest one of a cell settled during a
    // probe too (4% fewer lookups, instructions easy_large/27174 +19%,
    // medium/18297 +1%).
    struct Fixpoint { std::uint32_t node = 0; std::int16_t depth = 0, fill = 0; };  // a board has at most 2^14 cells
    static constexpr int kLongProbe = 8;  // lookups from which a probe is kept

    __attribute__((noinline)) void init_probes() {
        probe_table_.init(budget_);
        const std::size_t cells = static_cast<std::size_t>(n_[0]) * static_cast<std::size_t>(n_[1]);
        fixpoints_.resize(2 * cells);
        probed_.resize(cells);
        fixpoint_words_ = static_cast<std::size_t>(KW * (span(0) + span(1)));
        kept_.reset(static_cast<std::uint64_t*>(std::aligned_alloc(64, 2 * cells * fixpoint_words_ * 8)));
        if (!kept_) throw std::bad_alloc();
        for (int s = 0; s < 2; ++s)
            for (int i = 0; i < n_[s]; ++i)
                for (int p = 0; p < n_[1 - s]; ++p) blank_.at(s, p >> 5, i) |= 2ULL << (2 * (p & 31));
        for (int s = 0; PAIRS && s < 2; ++s)
            for (int i = 0; i < n_[s]; ++i) pair_tag_[s][i] = _mm_xor_si128(tag_[s][i], load128(&blank_.at(s, 0, i)));
        for (int p = 0; PAIRS && p < 64; ++p)
            for (int v = 0; v < 2; ++v) pair_[p][v] = p < 32 ? _mm_set_epi64x(0, static_cast<long long>(mask(p, v))) : _mm_set_epi64x(static_cast<long long>(mask(p, v)), 0);
    }
    int span(int s) const { return (n_[s] + 7) & ~7; }
    std::size_t fixpoint(int row, int col, int val) const {
        return 2 * (static_cast<std::size_t>(row) * static_cast<std::size_t>(n_[1]) + static_cast<std::size_t>(col)) + static_cast<std::size_t>(val);
    }
    bool holds(const Fixpoint& f) const { return f.depth <= depth_ && f.node != 0 && node_at_[static_cast<std::size_t>(f.depth)] == f.node; }

    void prefetch_fixpoint(std::size_t i) const {
        if (!holds(fixpoints_[i])) return;
        const std::uint64_t* const k = kept_.get() + i * fixpoint_words_;
        for (std::size_t w = 0; w < fixpoint_words_; w += 8) __builtin_prefetch(k + w);
    }

    static std::uint64_t mask(int p, int val) { return (2ULL | static_cast<std::uint64_t>(val)) << (2 * (p & 31)); }
    void key(const Board& b, int s, int i, std::uint64_t* k) const {
        for (int w = 0; w < KW; ++w) k[w] = b.at(s, w, i) ^ blank_.at(s, w, i);
    }
    // With the cells of `more` settled as well in word mw.
    __m128i hash(const Board& b, int s, int i, int mw = 0, std::uint64_t more = 0) const {
        if constexpr (PAIRS) return hash(pair_tag_[s][i], load128(&b.at(s, 0, i)), _mm_setzero_si128());
        auto word = [&](int w) { return static_cast<long long>(b.at(s, w, i) ^ blank_.at(s, w, i) ^ (w == mw ? more : 0)); };
        return hash(tag_[s][i], KW == 1 ? _mm_cvtsi64_si128(word(0)) : _mm_set_epi64x(word(KW == 1 ? 0 : 1), word(0)),
                    KW <= 2 ? _mm_setzero_si128() : KW == 3 ? _mm_cvtsi64_si128(word(KW - 1)) : _mm_set_epi64x(word(KW - 1), word(KW <= 2 ? 0 : 2)));
    }
    void open(int row, int col, __m128i* h) {
        for (int val = FULL; val >= EMPTY; --val) {
            if constexpr (PAIRS) {
                *h = hash(pair_tag_[0][row], _mm_or_si128(load128(&board_.at(0, 0, row)), pair_[col][val]), _mm_setzero_si128());
                probe_table_.prefetch(*h++);
                *h = hash(pair_tag_[1][col], _mm_or_si128(load128(&board_.at(1, 0, col)), pair_[row][val]), _mm_setzero_si128());
                probe_table_.prefetch(*h++);
                continue;
            }
            *h = hash(board_, 0, row, col >> 5, mask(col, val));
            probe_table_.prefetch(*h++);
            *h = hash(board_, 1, col, row >> 5, mask(row, val));
            probe_table_.prefetch(*h++);
        }
    }

    struct Probe {
        Board board;
        BoardSet dirty[2];
        std::size_t self;  // its fixpoint()
        int row, col, val;
        bool open, dead;
        int s, m, lookups, at[kMaxFastCells];
        __m128i hash[kMaxFastCells];
    };
    // The result, unless x is left open.
    int begin_probe(Probe& x, int row, int col, int val, const __m128i* h) {
        if (g_debug_stats) ++g_stat_probes;
        const std::size_t self = x.self = fixpoint(row, col, val);
        x.row = row; x.col = col; x.val = val;
        BoardSet* const dirty = x.dirty;
        dirty[0] = dirty[1] = BoardSet{};
        x.open = false;
        if (holds(fixpoints_[self])) {
            if (!unite(board_, self, x)) return -1;
        } else {
            alignas(16) std::uint64_t forced[2][KW];
            std::uint64_t any = 0;
            for (int s = 0; s < 2; ++s) {
                const int i = s == 0 ? row : col, p = s == 0 ? col : row;
                const ProbeLine<KW>* e = probe_table_.find(h[s]);
                if (__builtin_expect(e == nullptr, 0)) {
                    std::uint64_t k[KW];
                    key(board_, s, i, k);
                    k[p >> 5] ^= mask(p, val);
                    e = probe_miss(s, i, k, h[s]);
                }
                if (e->delta[0] == kContradiction) return -1;
                for (int w = 0; w < KW; ++w) any |= e->delta[w];
                std::memcpy(forced[s], e->delta, sizeof forced[s]);
            }
            if (any == 0) return known_ + 1;
            for (int s = 0; s < 2; ++s)
                for (int w = 0; w < kPlanes; ++w)
                    copy_lines(board_.k[s] + w * kLines, x.board.k[s] + w * kLines, 0, wide(s));
            if constexpr (PAIRS) {
                add(x.board, 0, row, pair_[col][val]);
                add(x.board, 1, col, pair_[row][val]);
            } else {
                x.board.at(0, col >> 5, row) |= mask(col, val);
                x.board.at(1, row >> 5, col) |= mask(row, val);
            }
            apply(x.board, 0, row, forced[0], dirty[1]);
            apply(x.board, 1, col, forced[1], dirty[0]);
            const Fixpoint* most = nullptr;
            for (int s = 0; s < 2; ++s) {
                for (int w = 0; w < KW; ++w) {
                    const std::uint64_t full = forced[s][w] << 1;
                    std::uint64_t& kept = may_hold_[s][s == 0 ? row : col][w];
                    for (std::uint64_t m = forced[s][w] & kUnknownBits & ((kept & full) | (kept << 1 & ~full)); m != 0; m &= m - 1) {
                        const int b = __builtin_ctzll(m), p = 32 * w + (b >> 1), v = static_cast<int>(forced[s][w] >> (b - 1)) & 1;
                        const Fixpoint& f = fixpoints_[s == 0 ? fixpoint(row, p, v) : fixpoint(p, col, v)];
                        if (!holds(f)) {
                            if (f.depth <= depth_) kept &= ~(1ULL << (b - 1 + v));  // for good: its node is over
                        } else if (most == nullptr || f.fill > most->fill) {
                            most = &f;
                        }
                    }
                }
            }
            if (most != nullptr && !unite(x.board, static_cast<std::size_t>(most - fixpoints_.data()), x)) return -1;
        }
        x.dead = false;
        x.lookups = 0;
        x.m = 0;
        x.s = 1;
        x.open = true;
        ask(x);
        return 0;
    }
    // False when x is at its end, dead or alive.
    bool go_on(Probe& x) {
        const ProbeLine<KW>* e;
        for (int j = 0; j < x.m; ++j) {
            const int i = x.at[j];
            if (__builtin_expect((e = probe_table_.find(x.hash[j])) == nullptr, 0)) {
                std::uint64_t k[KW];
                key(x.board, x.s, i, k);
                e = probe_miss(x.s, i, k, x.hash[j]);
            }
            if (e->delta[0] == kContradiction) {
                x.dead = true;
                return false;
            }
            apply(x.board, x.s, i, e->delta, x.dirty[1 - x.s]);
        }
        return ask(x);
    }
    // False when no line is dirty.
    bool ask(Probe& x) {
        if (!x.dirty[1 - x.s].any()) {
            x.m = 0;
            if (!x.dirty[x.s].any()) return false;
        } else {
            x.s ^= 1;
        }
        const BoardSet d = x.dirty[x.s];
        x.dirty[x.s] = BoardSet{};
        int m = 0;
        for (int b = 0; b < LW; ++b) {
            for (std::uint64_t w = d.w[b]; w != 0; w &= w - 1) {
                const int i = 64 * b + __builtin_ctzll(w);
                x.hash[m] = hash(x.board, x.s, i);
                probe_table_.prefetch(x.hash[m]);
                x.at[m++] = i;
            }
        }
        x.lookups += m;
        x.m = m;
        return true;
    }
    int end_probe(Probe& x, int best) {
        x.open = false;
        if (x.dead) return -1;
        const Board& probed = x.board;
        int filled = 0;
        for (int w = 0; w < kPlanes; ++w)
            for (int i = 0; i < wide(0); ++i) filled += __builtin_popcountll(probed.k[0][w * kLines + i] & kUnknownBits);
        if (filled < best) {
            for (int w = 0; w < kPlanes; ++w) {
                for (int i = 0; i < wide(0); ++i) {
                    const std::uint64_t d = probed.k[0][w * kLines + i];
                    noted_[w * kLines + i] |= d & ~((d & ~kUnknownBits) << 1);
                }
            }
        }
        if (x.lookups >= kLongProbe) {
            may_hold_[0][x.row][x.col >> 5] |= 1ULL << (2 * (x.col & 31) + x.val);
            may_hold_[1][x.col][x.row >> 5] |= 1ULL << (2 * (x.row & 31) + x.val);
            fixpoints_[x.self] = Fixpoint{node_at_[static_cast<std::size_t>(depth_)], static_cast<std::int16_t>(depth_), static_cast<std::int16_t>(filled)};
            std::uint64_t* to = kept_.get() + x.self * fixpoint_words_;
            for (int s = 0; s < 2; ++s)
                for (int w = 0; w < kPlanes; ++w, to += wide(s))
                    copy_lines(probed.k[s] + w * kLines, to, 0, wide(s));
        }
        return filled;
    }

    // x's board becomes `from` and the kept fixpoint together. A line is closed
    // in the fixpoint, and in `from` unless it is dirty there: it is dirty now
    // when it equals neither. False when they contradict each other.
    bool unite(const Board& from, std::size_t kept, Probe& x) {
        Board& probed = x.board;
        BoardSet* const dirty = x.dirty;
        const std::uint64_t* f = kept_.get() + kept * fixpoint_words_;
        std::uint64_t clash = 0;
#pragma GCC unroll 2
        for (int s = 0; s < 2; ++s) {
            const int n = span(s);
            BoardSet d;
            for (int i = 0; i < n; i += 8) {
                unsigned beyond_f, beyond_from;  // lines with cells the other lacks
#ifdef __AVX512F__
                __m512i bf = _mm512_setzero_si512(), bg = bf, c = bf;
                unsigned words_f = 0, words_from = 0;  // of PAIRS, by word
                for (int w = 0; w < KW; ++w) {
                    const int at = PAIRS ? 2 * i + 8 * w : w * n + i, to = PAIRS ? at : w * kLines + i;
                    const __m512i a = _mm512_load_si512(f + at), b = _mm512_load_si512(from.k[s] + to);
                    const __m512i u = _mm512_or_si512(a, b);
                    _mm512_store_si512(probed.k[s] + to, u);
                    if (PAIRS) {
                        words_f |= static_cast<unsigned>(_mm512_cmpneq_epi64_mask(u, a)) << (8 * w);
                        words_from |= static_cast<unsigned>(_mm512_cmpneq_epi64_mask(u, b)) << (8 * w);
                    }
                    bf = _mm512_or_si512(bf, _mm512_xor_si512(u, a));
                    bg = _mm512_or_si512(bg, _mm512_xor_si512(u, b));
                    if (s == 0) c = _mm512_or_si512(c, _mm512_and_si512(_mm512_and_si512(a, b), _mm512_slli_epi64(_mm512_xor_si512(a, b), 1)));
                }
                beyond_f = PAIRS ? _pext_u32(words_f | words_f >> 1, 0x5555) : _mm512_test_epi64_mask(bf, bf);
                beyond_from = PAIRS ? _pext_u32(words_from | words_from >> 1, 0x5555) : _mm512_test_epi64_mask(bg, bg);
                if (s == 0) clash |= _mm512_test_epi64_mask(c, _mm512_set1_epi64(static_cast<long long>(kUnknownBits)));
#else
                beyond_f = beyond_from = 0;
                for (int j = 0; j < 8; ++j) {
                    std::uint64_t bf = 0, bg = 0;
                    for (int w = 0; w < KW; ++w) {
                        const std::uint64_t a = f[PAIRS ? 2 * (i + j) + w : w * n + i + j], b = from.at(s, w, i + j), u = a | b;
                        probed.at(s, w, i + j) = u;
                        bf |= u ^ a;
                        bg |= u ^ b;
                        if (s == 0) clash |= a & b & ((a ^ b) << 1) & kUnknownBits;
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
            if (clash != 0) return false;  // a cell lies in its row and in its column
        }
        return true;
    }

    static void add(Board& b, int s, int i, __m128i cells) {
        __m128i* const line = reinterpret_cast<__m128i*>(&b.at(s, 0, i));
        _mm_store_si128(line, _mm_or_si128(_mm_load_si128(line), cells));
    }
    void apply(Board& probed, int s, int i, const std::uint64_t* delta, BoardSet& cross) const {
        if constexpr (PAIRS) {
            const std::uint64_t d[2] = {delta[0], delta[1]};
            if ((d[0] | d[1]) == 0) return;
            add(probed, s, i, load128(delta));
            std::uint64_t cells = _pext_u64(d[0], kUnknownBits) | _pext_u64(d[1], kUnknownBits) << 32;
            const std::uint64_t full = _pext_u64(d[0], ~kUnknownBits) | _pext_u64(d[1], ~kUnknownBits) << 32;
            cross.w[0] |= cells;
            for (; cells != 0; cells &= cells - 1) {
                const int p = __builtin_ctzll(cells);
                add(probed, 1 - s, p, pair_[i][(full >> p) & 1]);
            }
            return;
        }
        std::uint64_t* const other = probed.k[1 - s] + (KW == 1 ? 0 : i >> 5) * kLines;
        const int shift = 2 * (i & 31);
        for (int w = 0; w < KW; ++w) {
            const std::uint64_t d = delta[w];
            if (d == 0) continue;
            probed.at(s, w, i) |= d;
            std::uint64_t cells = _pext_u64(d, kUnknownBits);
            const std::uint64_t full = _pext_u64(d, ~kUnknownBits);
            cross.w[LW == 1 ? 0 : w >> 1] |= cells << (32 * (w & 1));
            for (; cells != 0; cells &= cells - 1) {
                const int p = __builtin_ctzll(cells);
                other[32 * w + p] |= (2 | ((full >> p) & 1)) << shift;
            }
        }
    }

    // --- Sweeps ---
    // What a cell known to be v adds to a line that line i of side s crosses
    // there.
    __attribute__((always_inline)) const typename Line::Words& constant(int s, int i, std::uint64_t v) const { return here_[MOVED ? s : 0][i][v].v; }
    void lay_constants(int s, int base) {
        for (int i = 0; i < std::min(64 * W, kMaxFastCells - base); ++i)
            for (int v = 0; v < 2; ++v) here_[s][i][v] = Line::of(cell_[base + i][v], Set::only(i), v == FULL ? Set::only(i) : Set{});
    }
    Set window(const BoardSet& c, int s) const {
        if constexpr (!MOVED) return c;
        else return Set{{static_cast<std::uint64_t>((static_cast<u128>(c.w[1]) << 64 | c.w[0]) >> base_[s])}};
    }
    BoardSet widen(const Set& c, int s) const {
        if constexpr (!MOVED) return c;
        const u128 x = static_cast<u128>(c.w[0]) << base_[s];
        BoardSet r;
        for (int w = 0; w < LW; ++w) r.w[w] = static_cast<std::uint64_t>(x >> (64 * w));
        return r;
    }
    void lay_out() {
        off_[0] = round(sizeof(Head));
        off_[1] = off_[0] + static_cast<std::size_t>((span_[along_] + 7) & ~7) * sizeof(Line);  // by eight lines, as component() reads them
        off_[2] = off_[1] + round(static_cast<std::size_t>(span_[1 - along_]) * sizeof(__m128i));
        off_[3] = off_[2] + round(static_cast<std::size_t>(span_[0]) * sizeof(__m128i));
        frame_bytes_ = off_[3] + round(static_cast<std::size_t>(span_[1]) * sizeof(__m128i));
    }
    // Not shipped: several searches of one sweep in turn on stacks of their
    // own, each handing over once it has asked for memory (hard/3867: 2 of them
    // +11% cycles, 3 +20%).
    static std::size_t round(std::size_t n) { return (n + 63) & ~std::size_t{63}; }
    Frame frame(int d) const { return frame_at(mem_.get() + static_cast<std::size_t>(d) * frame_bytes_); }
    Frame frame_at(unsigned char* p) const {
        return Frame{reinterpret_cast<Head*>(p), reinterpret_cast<Line*>(p + off_[0]), reinterpret_cast<__m128i*>(p + off_[1]),
                     {reinterpret_cast<__m128i*>(p + off_[2]), reinterpret_cast<__m128i*>(p + off_[3])}};
    }
    template <class T>
    static void copy_lines(const T* from, T* to, int lo, int hi) {
        const char* const a = reinterpret_cast<const char*>(from);
        char* const b = reinterpret_cast<char*>(to);
        const std::size_t end = static_cast<std::size_t>(hi) * sizeof(T);
        for (std::size_t i = (static_cast<std::size_t>(lo) * sizeof(T)) & ~std::size_t{63}; i < end; i += 64) std::memcpy(b + i, a + i, 64);
    }
    // A solved line is not looked up again, so its hash is not copied, but
    // cells() takes its cells for the lines crossing it. Not shipped: `con`
    // copied only once a settle has ended well (hard/3867 +4% cycles, others
    // level); only the lines the last two settles changed copied once a value
    // was dead (medium/18297 -1% cycles, hard/3867 level).
    __attribute__((always_inline)) void copy(const Frame& a, const Frame& b, const Region& rg) const {
        b.h->key = a.h->key;  // in the pieces it was written in, as copy_words()
        for (int s = 0; s < 2; ++s) b.h->live[s] = a.h->live[s];
        for (int s = 0; s < 2; ++s) {
            const Set open = a.h->live[s] & rg.lines[s];
            if (s == along_) copy_lines(a.along, b.along, 0, span_[s]);
            if (!open.any()) continue;
            if (s != along_) copy_lines(a.across, b.across, open.first(), open.last() + 1);
            copy_lines(a.con[s], b.con[s], open.first(), open.last() + 1);
        }
    }

    // Of a probe's line. Four AES rounds between the first and the second pair
    // of words: two contents collide with probability 2^-113 at most, and
    // contents of up to two words not at all. A sweep's line has its tag xor a
    // random value for each known cell instead, kept up cell by cell: 2^-96 in
    // its table.
    static __m128i hash(__m128i t, __m128i k01, __m128i k23) {
        __m128i x = _mm_xor_si128(k01, t);
        x = _mm_aesenc_si128(_mm_aesenc_si128(x, t), t);
        if (KW > 2) {
            x = _mm_aesenc_si128(_mm_aesenc_si128(x, t), k23);
            x = _mm_aesenc_si128(_mm_aesenc_si128(x, t), t);
        }
        return x;
    }

    static void unpack(const std::uint64_t* k, std::size_t n, std::int8_t* cells) {
        for (std::size_t p = 0; p < n; p += 8) {
            const std::uint64_t b = _pdep_u64(k[p >> 5] >> (2 * (p & 31)), 0x0303030303030303ULL);
            std::memcpy(cells + p, &b, 8);
        }
    }
    // Solves key words k into e.
    template <int L>
    __attribute__((always_inline)) void solve_blocks(const BlockSpec& spec, int n, const std::uint64_t* k, ProbeLine<KW>& e) {
        const LineCells<L> c = line_cells<L, KW>(k);
        BlockSpec::Left<L> left;
        if (!spec.solve<false>(n, c.unknown, c.full, left)) {
            e.delta[0] = kContradiction;
            return;
        }
        const Cells<L> settled = c.unknown ^ left.open;
        for (int w = 0; w < std::min(KW, 2 * L); ++w) {
            const int s = 32 * (w & 1);
            e.delta[w] = _pdep_u64(settled.w[w / 2] >> s, kUnknownBits) | _pdep_u64((settled.w[w / 2] & left.full.w[w / 2]) >> s, ~kUnknownBits);
        }
    }
    // The line of a sweep with cells c, its language hash left to language().
    template <int L>
    __attribute__((always_inline)) void solve_blocks(const BlockSpec& spec, int n, const LineCells<LW>& c, SolvedLine<LW>& e) {
        constexpr int both = std::min(L, LW);  // a line of 63 or 64 cells has boundaries for two words
        LineCells<L> its;
        for (int w = 0; w < both; ++w) { its.unknown.w[w] = c.unknown.w[w]; its.full.w[w] = c.full.w[w]; }
        BlockSpec::Left<L> left;
        Unasked& u = unasked_[(last_unasked_ + 1) % kUnaskedKept];
        e.fits = spec.solve<true>(n, its.unknown, its.full, left, &u.later);
        if (!e.fits) return;
        for (int w = 0; w < both; ++w) {
            e.settled.w[w] = its.unknown.w[w] ^ left.open.w[w];
            e.full.w[w] = e.settled.w[w] & left.full.w[w];
        }
        if (!left.open.any()) return;
        e.lang = unasked();
        u.open = c.unknown ^ e.settled;
        unasked_key_[++last_unasked_ % kUnaskedKept] = e.key;
    }
    // By its automaton, a line that BlockSpec does not take: into res_ and `cells`.
    void solve_cells(int s, int i, const std::uint64_t* k, std::int8_t* cells) {
        const std::size_t n = static_cast<std::size_t>(n_[1 - s]);
        std::uint64_t unknown = 0;
        for (int w = 0; w < KW; ++w) unknown |= k[w] & kUnknownBits;
        unpack(k, n, cells);
        solve_line_batch(cells, 1, n, k, *(*specs_[s])[static_cast<std::size_t>(i)]->automaton, res_, unknown != 0, &st_.line_memo[s == 0 ? i : n_[0] + i]);
    }
    __attribute__((always_inline)) void solve(int s, int i, const std::uint64_t* k, ProbeLine<KW>& e) {
        const int n = n_[1 - s];
        const BlockSpec& spec = (*specs_[s])[static_cast<std::size_t>(i)]->blocks;
        if (spec.takes(n)) {
            if (BlockSpec::words(n) == 1) solve_blocks<1>(spec, n, k, e);
            else solve_blocks<2>(spec, n, k, e);
            return;
        }
        std::int8_t cells[kMaxFastCells + 8];
        solve_cells(s, i, k, cells);
        for (const int enc : res_.deductions) {
            const int p = deduce_pos(enc);
            e.delta[p >> 5] ^= static_cast<std::uint64_t>(UNKNOWN ^ deduce_val(enc)) << (2 * (p & 31));
        }
        if (res_.total == 0) e.delta[0] = kContradiction;
    }
    __attribute__((always_inline)) void solve(int s, int i, const LineCells<LW>& c, SolvedLine<LW>& e) {
        const int n = n_[1 - s];
        const LineSpec& spec = *(*specs_[s])[static_cast<std::size_t>(i)];
        if (spec.blocks.takes(n)) {
            if (BlockSpec::words(n) == 1) solve_blocks<1>(spec.blocks, n, c, e);
            else solve_blocks<2>(spec.blocks, n, c, e);
            return;
        }
        std::int8_t cells[kMaxFastCells + 8];
        std::uint64_t k[KW];
        key(c, k);
        solve_cells(s, i, k, cells);
        for (const int enc : res_.deductions) {
            const int p = deduce_pos(enc);
            cells[p] = deduce_val(enc);
            e.settled.add(p);
            if (cells[p] == FULL) e.full.add(p);
        }
        e.fits = res_.total != 0;
        if (!e.fits || !(c.unknown ^ e.settled).any()) return;
        key(LineCells<LW>{c.unknown ^ e.settled, c.full | e.full}, k);
        e.lang = residual_key_miss<KW>(spec, cells, 1, static_cast<std::size_t>(n), k);
    }
    __attribute__((noinline)) const ProbeLine<KW>* probe_miss(int s, int i, const std::uint64_t* k, __m128i h) {
        ProbeLine<KW>* const e = probe_table_.insert(h);
        solve(s, i, k, *e);
        return e;
    }
    static void key(const LineCells<LW>& c, std::uint64_t* k) {
        for (int w = 0; w < KW; ++w)
            k[w] = _pdep_u64(c.unknown.w[w / 2] >> (32 * (w & 1)), kUnknownBits) | _pdep_u64(c.full.w[w / 2] >> (32 * (w & 1)), ~kUnknownBits);
    }
    // The language hash of a line that the table holds without, by the hash `h`
    // of its content.
    __attribute__((noinline)) __m128i language(int s, int i, const LineCells<LW>& c, __m128i h) {
        // Not the oldest slot: each solve writes it over, and the key stays when no cell is open.
        const std::uint64_t oldest = last_unasked_ + 1 - kUnaskedKept;
        std::uint64_t u = last_unasked_;
        while (u > oldest && !same(unasked_key_[u % kUnaskedKept], h)) --u;
        if (u == oldest) {
            SolvedLine<LW> e{};
            e.key = h;
            solve(s, i, c, e);
            u = last_unasked_;
        }
        const Unasked& a = unasked_[u % kUnaskedKept];
        const __m128i lang = high96(with_unknowns<KW>(a.later.language(), a.open));
        if (SweepLine* const e = table_.find(h)) e->b = _mm_or_si128(_mm_andnot_si128(high96(_mm_set1_epi8(-1)), e->b), lang);
        return lang;
    }
    __attribute__((noinline)) const SweepLine* miss(int s, int i, const LineCells<LW>& c, __m128i h) {
        SolvedLine<LW> e{};
        e.key = h;
        solve(s, i, c, e);
        std::uint64_t cells = 0;
        SweepLine line, rest;
        if (!e.fits) {
            cells = std::uint64_t{SweepLine::kDead} << 56;
        } else if (const int n = e.settled.count(); n > SweepLine::kFew) {
            rest.a = _mm_set_epi64x(static_cast<long long>(LW > 1 ? e.settled.w[LW - 1] : 0), static_cast<long long>(e.settled.w[0]));
            rest.b = _mm_set_epi64x(static_cast<long long>(LW > 1 ? e.full.w[LW - 1] : 0), static_cast<long long>(e.full.w[0]));
            cells = std::uint64_t{SweepLine::kMany} << 56;
        } else {
            int at = 0;
            for (int w = 0; w < LW; ++w)
                for (std::uint64_t m = e.settled.w[w]; m != 0; m &= m - 1, at += 8) {
                    const int b = __builtin_ctzll(m);
                    cells |= static_cast<std::uint64_t>(2 * (64 * w + b) + static_cast<int>((e.full.w[w] >> b) & 1)) << at;
                }
            cells |= static_cast<std::uint64_t>(n) << 56;
        }
        line.a = _mm_or_si128(low96(h), _mm_slli_si128(_mm_cvtsi64_si128(static_cast<long long>(cells)), 12));
        line.b = _mm_or_si128(high96(e.lang), _mm_cvtsi64_si128(static_cast<long long>(cells >> 32)));
        return table_.insert(line, cells >> 56 == SweepLine::kMany ? &rest : nullptr);
    }

    // The cells of a region's line in a frame. Those beside the region are the
    // root's.
    LineCells<LW> cells(const Frame& f, int s, int i) const {
        Set open, full;
        if (s == along_) {
            open = f.along[i].open();
            full = f.along[i].full();
        } else {
#ifdef __AVX512F__
            if constexpr (W == 1) {
                const __m512i cell = _mm512_set1_epi64(static_cast<long long>(1ULL << i)), words = _mm512_set_epi64(15, 11, 7, 3, 14, 10, 6, 2);
                for (int p = 0; p < span_[along_]; p += 4) {
                    const std::uint64_t four = _mm512_test_epi64_mask(_mm512_permutex2var_epi64(_mm512_load_si512(f.along + p), words, _mm512_load_si512(f.along + p + 2)), cell);
                    open.w[0] |= (four & 15) << p;
                    full.w[0] |= (four >> 4) << p;
                }
                const Set lines = Set::below(span_[along_]);
                open = open & lines;
                full = full & lines;
            } else
#endif
            for (int p = 0; p < span_[along_]; ++p) {
                const Line& l = f.along[p];
                open.w[W == 1 ? 0 : p >> 6] |= ((l.word(2 + (W == 1 ? 0 : i >> 6)) >> (i & 63)) & 1) << (p & 63);
                full.w[W == 1 ? 0 : p >> 6] |= ((l.word(2 + W + (W == 1 ? 0 : i >> 6)) >> (i & 63)) & 1) << (p & 63);
            }
        }
        LineCells<LW> c;
        c.unknown = widen(open, 1 - s);
        c.full = widen(full, 1 - s) | root_cells_[s][base_[s] + i].full;
        return c;
    }

    struct Asked { __m128i key, lang; };
    // A settle under way in frame f. A line is fetched from the table as soon
    // as a cell of it is settled; with one more settled in the same turn that
    // was in vain, which is cheap: 10M more of them from memory cost hard/3867
    // and medium/18297 0.5%. Fetched instead in a loop over the dirty lines,
    // whose end is mispredicted, hard/3867 took 10% more cycles and
    // medium/18297 3%; in groups of four or eight medium/18297 18 to 25% and
    // medium/38332 9 to 13%.
    struct Settle {
        Frame f;
        Set dirty[2], touched[2];  // touched: the lines looked up so far
        alignas(64) Asked asked[2][kMaxFastCells];
    };
    // Settles what the dirty lines of side s force and flags the lines crossing
    // it. False on a contradiction. ALONG: the sweep goes along the lines of
    // side s. Not shipped: taking first the lines with two or more new cells
    // (medium/18297 -7% lookups, cycles level), or those in their key's first
    // slot (level); a memo of the cells that force nothing in a line as it was
    // before the settle (answers 36 to 60% of the lookups, cycles +7 to +24% on
    // four puzzles); settling a line's first cell without a branch (a seventh
    // fewer mispredicted branches, cycles medium/18297 +5%, hard/3867 +8%);
    // listing what all lines of a turn force before settling any of it (a
    // quarter fewer mispredicted, medium/18297 +3% cycles, hard/3867 level);
    // taking first the lines within two or four of the sweep's own
    // (medium/18297 -16% lookups, cycles level, hard/3867 +6 to +12%), or
    // leaving the others until its line is done (medium/38332 +50% lookups); a
    // function of its own for each side (+1 to +5% instructions, cycles level).
    template <bool ALONG>
    __attribute__((always_inline)) bool answer(Settle& x, int s) {
        const Frame f = x.f;
        const Set dirty = x.dirty[s];
        asked_ += static_cast<unsigned>(dirty.count());
        x.dirty[s] = Set{};
        x.touched[s] = x.touched[s] | dirty;
        typename Line::Words changed{};
        for (int b = 0; b < W; ++b)
        for (std::uint64_t d = dirty.w[b]; d != 0; d &= d - 1) {
            const int i = 64 * b + __builtin_ctzll(d);
            const __m128i hash = ALONG ? f.along[i].hash() : f.across[i];
            const SweepLine* e = table_.find(hash);
            if (__builtin_expect(e == nullptr, 0)) e = miss(s, base_[s] + i, cells(f, s, i), hash);
            const std::uint64_t cells = e->cells();
            const unsigned state = static_cast<unsigned>(cells >> 56);
            if (state == SweepLine::kDead) return false;
            x.asked[s][i] = Asked{hash, e->lang()};
            if (state == 0) continue;
            // Of a line across the sweep its hash and, from none on, the cells
            // settled here.
            typename Line::Words before;
            if (ALONG) before = f.along[i].v;
            else Line::put(hash, before);
            typename Line::Words h = before;
            const auto take = [&](int p, std::uint64_t v) __attribute__((always_inline)) {
                h ^= constant(1 - s, p, v);
                if (ALONG) {
                    const __m128i crossing = _mm_xor_si128(f.across[p], load128(&constant(s, i, v)));
                    f.across[p] = crossing;
                    table_.prefetch(crossing);
                } else {
                    const typename Line::Words crossing = f.along[p].v ^ constant(s, i, v);
                    f.along[p].v = crossing;
                    table_.prefetch(static_cast<std::uint64_t>(crossing[0]));
                }
            };
            if (__builtin_expect(state == SweepLine::kMany, 0)) {
                BoardSet cells, full;
                for (int w = 0; w < LW; ++w) { cells.w[w] = e->many()[w]; full.w[w] = e->many()[2 + w]; }
                const Set cells_here = window(cells, 1 - s), full_here = window(full, 1 - s);
#pragma GCC unroll 2
                for (int w = 0; w < W; ++w) {
                    for (std::uint64_t m = cells_here.w[w]; m != 0; m &= m - 1) {
                        const int b = __builtin_ctzll(m);
                        take(64 * w + b, (full_here.w[w] >> b) & 1);
                    }
                }
            } else {
                std::uint64_t c = MOVED ? cells - twice_[1 - s] : cells;  // each lies in the region
                unsigned n = state;
                do {
                    const int p = static_cast<int>(c & 0xFF) >> 1;
                    const std::uint64_t v = c & 1;
                    c >>= 8;
                    take(p, v);
                } while (--n != 0);
            }
            changed |= before ^ h;
            if (ALONG) f.along[i].v = h;
            else f.across[i] = low128(h);
        }
        for (int w = 0; w < W; ++w) x.dirty[1 - s].w[w] |= static_cast<std::uint64_t>(changed[2 + w]);
        return true;
    }
    // Apart from settle(), as half of medium/18297's end in a contradiction,
    // with 3 in 4 of the lookups.
    __attribute__((always_inline)) void update_key(const Settle& x) {
        const Frame f = x.f;
        __m128i key = f.h->key;
        for (int s = 0; s < 2; ++s) {
            __m128i* const con = f.con[s];
            Set live = f.h->live[s];
#pragma GCC unroll 2
            for (int b = 0; b < W; ++b) {
                std::uint64_t closed = 0;
                for (std::uint64_t d = x.touched[s].w[b]; d != 0; d &= d - 1) {
                    const int i = 64 * b + __builtin_ctzll(d);
                    __m128i lang = x.asked[s][i].lang;
                    if (__builtin_expect(same(lang, unasked()), 0)) lang = language(s, base_[s] + i, cells(f, s, i), x.asked[s][i].key);
                    const std::uint64_t alive = !_mm_testz_si128(lang, lang);
                    const __m128i c = _mm_and_si128(line_share(MOVED ? seed_here_[s][i] : seed_[s][i], lang), _mm_set1_epi64x(-static_cast<long long>(alive)));
                    key = _mm_add_epi64(key, _mm_sub_epi64(c, con[i]));
                    con[i] = c;
                    closed |= (alive ^ 1) << (i & 63);
                }
                live.w[b] &= ~closed;
            }
            f.h->live[s] = live;
        }
        f.h->key = key;
    }

    // Up to update_key(). False on a contradiction. Not shipped: looking up
    // first the lines that led to the cell's last contradiction (medium/18297
    // 18 lookups instead of 31 for one, but in the nearest cache: cycles -2%,
    // hard/3867 +3%).
    bool settle(Settle& x, const Frame& f, int row, int col, std::int8_t val) {
        begin(x, f, row, col, val);
        for (int s = 0; s == along_ ? answer<true>(x, s) : answer<false>(x, s); ) {
            s = 1 - s;
            if (!x.dirty[s].any()) return true;
        }
        return false;
    }
    // FULL in x and EMPTY in y, turn by turn: what one has asked for arrives
    // while the other goes on. Bits 0 and 1 of the result: whether x and y end
    // without a contradiction, with update_key() done. FULL is searched first,
    // so its entry of the state table is fetched as soon as its key is known.
    __attribute__((always_inline)) unsigned settle_both(Settle& x, const Frame& full, Settle& y, const Frame& empty, int row, int col, const Region& rg) {
        return along_ == 0 ? settle_both<0>(x, full, y, empty, row, col, rg) : settle_both<1>(x, full, y, empty, row, col, rg);
    }
    template <int ALONG>
    unsigned settle_both(Settle& x, const Frame& full, Settle& y, const Frame& empty, int row, int col, const Region& rg) {
        begin(x, full, row, col, FULL);
        begin(y, empty, row, col, EMPTY);
        // Both begin with their row, so they stay on the same side.
        unsigned open = 3, ok = 0;
        for (;;) {
            if (!turn<ALONG == 0>(x, y, 0, rg, open, ok)) return ok;
            if (!turn<ALONG == 1>(x, y, 1, rg, open, ok)) return ok;
        }
    }
    template <bool ALONG>
    __attribute__((always_inline)) bool turn(Settle& x, Settle& y, int s, const Region& rg, unsigned& open, unsigned& ok) {
        for (unsigned bit = 1; bit <= 2; ++bit) {
            if (!(open & bit)) continue;
            Settle& z = bit == 1 ? x : y;
            if (!answer<ALONG>(z, s)) {
                open ^= bit;
                if (bit == 1 && (ok & 2)) prefetch_next(y.f, rg);
            } else if (!z.dirty[1 - s].any()) {
                open ^= bit;
                ok |= bit;
                update_key(z);
                if (bit == 1) prefetch_state(z.f, rg);
                if (bit == 1 || !((open | ok) & 1)) prefetch_next(z.f, rg);
            }
        }
        return open != 0;
    }
    void begin(Settle& x, const Frame& f, int row, int col, std::int8_t val) const {
        const int i = along_ == 0 ? row : col, p = along_ == 0 ? col : row;
        const typename Line::Words own = f.along[i].v ^ constant(1 - along_, p, static_cast<std::uint64_t>(val));
        const __m128i crossing = _mm_xor_si128(f.across[p], load128(&constant(along_, i, static_cast<std::uint64_t>(val))));
        f.along[i].v = own;
        f.across[p] = crossing;
        x.f = f;
        x.touched[0] = x.touched[1] = Set{};
        x.dirty[0] = Set::only(row);
        x.dirty[1] = Set::only(col);
        table_.prefetch(crossing);
        table_.prefetch(static_cast<std::uint64_t>(own[0]));
    }

    Set open_cells(const Frame& f, int i) const { return f.along[i].open(); }

    // Not shipped: first the cells of the line that last had a dead value
    // (lookups: medium/18297 +7%, hard/3867 level); the cell or the line whose
    // lines ended the most settles lately (instructions 1.8 to 6.7 times).
    int first_line(int dir, const Set& lines) const {
        const int next = dir & 1 ? lines.last() : lines.first();
        return __builtin_expect(tuned_, 0) ? soonest(lines, next) : next;
    }
    // The crossing line to take next (see SweepWay), -1 once the sweep goes along.
    int crossing(const Frame& f, const Region& rg) const {
        const Set lines = f.h->live[1 - along_] & rg.lines[1 - along_] & across_first_;
        return __builtin_expect(lines.any(), 0) ? (across_last_ ? lines.last() : lines.first()) : -1;
    }
    // The first line of `left` on which `cell` is open.
    int first_open(const Frame& f, Set left, int cell) const {
        while (!open_cells(f, left.first()).has(cell)) left = left.minus(Set::only(left.first()));
        return left.first();
    }
    // A number for the line that the sweep takes next.
    int next_line(const Frame& f, const Region& rg, const Set& left) const {
        const int across = crossing(f, rg);
        return across >= 0 ? kMaxFastCells + across : first_line(st_.sweep_way.dir, left);
    }
    // The region's lines in the order the sweep takes them. place: where they
    // are in orders_. before: the lines taken before a line.
    struct Order { int line[kMaxFastCells], place[kMaxFastCells], rank[kMaxFastCells]; Set before[kMaxFastCells]; };
    __attribute__((noinline)) int soonest(const Set& lines, int best) const {
        for (Set sooner = lines & order_.before[best]; sooner.any(); sooner = lines & order_.before[best]) best = sooner.first();
        return best;
    }
    // Brings rank and before up to date with line.
    void arrange() {
        Order& o = order_;
        Set taken;
        for (int k = 0; k < span_[along_]; ++k) {
            const int l = o.line[k];
            o.rank[l] = k;
            o.before[l] = taken;
            taken.add(l);
        }
    }
    void swap_lines(int dir, int a, int b) {
        std::swap(orders_[dir][order_.place[a]], orders_[dir][order_.place[b]]);
        std::swap(order_.line[a], order_.line[b]);
        arrange();
        tuned_ = true;
    }
    // Whichever end of a line a sweep begins at, it comes to the same states
    // behind the line, so only the lookups up to there differ. Each line tries
    // both for kTries searches each, then takes the one cheaper so far. Over
    // sampling seeds, instructions against always the first cell:
    // easy_large/7382 -23%, hard/23210 -15%, medium/18297 -7%, insane/7785 -9%,
    // extreme/30254 -3%. Not shipped: trying the other end again for an eighth
    // or a sixteenth of the searches (medium/38332 +10% to +20%, as states
    // inside a line are not met again from there); four and eight orders to
    // choose from, by the crossing lines' slack or from the middle out (no
    // better).
    struct Ends { double cost[2] = {}, searches[2] = {}; bool last = false; };
    static constexpr double kTries = 32;
    int first_cell(const Frame& f, int line) const {
        const Set open = open_cells(f, line);
        return ends_[line].last ? open.last() : open.first();
    }
    // The place of a cell in the order its line takes them, and back.
    int mirrored(int line, int cell) const { return ends_[line].last ? kMaxFastCells - 1 - cell : cell; }
    void enter(int line) {
        Ends& e = ends_[line];
        if (e.searches[0] < kTries) e.last = false;
        else if (e.searches[1] < kTries) e.last = true;
        else e.last = e.cost[1] * e.searches[0] < e.cost[0] * e.searches[1];
        ++e.searches[e.last];
    }

    // Splits off `left`, lines of region rg that the sweep goes along, their
    // first independent region. Not shipped: beginning at the line with the
    // most open cells; not looking for a split until the sweep is through with
    // a line (instructions and cycles level).
    Region component(const Frame& f, Set& left, [[maybe_unused]] const Region& rg) {
        const int first = left.first();
        const Set start = Set::only(first), start_cross = open_cells(f, first);
#ifdef __AVX512F__
        // All lines a pass, as whether one is joined is hard to predict.
        // Against one by one, cycles hard/3867 -3%, medium/18297, hard/23210
        // and easy_large/7382 -3 to +1%.
        if constexpr (W == 1) {
            const int from = first & ~7, to = left.last() + 1;
            const Line* const lines = f.along;
            const __m512i odd = _mm512_set_epi64(0, 0, 0, 0, 14, 10, 6, 2);
            for (int i = from; i < to; i += 8) {
                const __m512i a = _mm512_permutex2var_epi64(_mm512_load_si512(lines + i), odd, _mm512_load_si512(lines + i + 2));
                const __m512i b = _mm512_permutex2var_epi64(_mm512_load_si512(lines + i + 4), odd, _mm512_load_si512(lines + i + 6));
                _mm512_store_si512(open_ + i, _mm512_maskz_mov_epi64(static_cast<__mmask8>(left.w[0] >> i), _mm512_inserti64x4(a, _mm512_castsi512_si256(b), 1)));
            }
            const std::uint64_t all = f.h->live[1 - along_].w[0] & rg.lines[1 - along_].w[0];
            std::uint64_t reached = start_cross.w[0];
            while (reached != all) {
                const __m512i joined = _mm512_set1_epi64(static_cast<long long>(reached));
                __m512i more = _mm512_setzero_si512();
                for (int i = from; i < to; i += 8) {
                    const __m512i open = _mm512_load_si512(open_ + i);
                    more = _mm512_mask_or_epi64(more, _mm512_test_epi64_mask(open, joined), more, open);
                }
                const std::uint64_t next = static_cast<std::uint64_t>(_mm512_reduce_or_epi64(more));
                if (next == reached) break;
                reached = next;
            }
            Region c{};
            c.lines[1 - along_].w[0] = reached;
            if (reached == all) {
                c.lines[along_] = left;
                left = Set{};
                return c;
            }
            const __m512i joined = _mm512_set1_epi64(static_cast<long long>(reached));
            std::uint64_t own = 0;
            for (int i = from; i < to; i += 8) own |= static_cast<std::uint64_t>(_mm512_test_epi64_mask(_mm512_load_si512(open_ + i), joined)) << i;
            c.lines[along_].w[0] = own & left.w[0];
            left.w[0] &= ~own;
            return c;
        }
#endif
        // In registers, as Set::only().
        std::uint64_t own[W], rest[W], cross[W];
#pragma GCC unroll 2
        for (int w = 0; w < W; ++w) { own[w] = start.w[w]; rest[w] = left.w[w] ^ start.w[w]; cross[w] = start_cross.w[w]; }
        for (bool grew = true; grew;) {
            grew = false;
#pragma GCC unroll 2
            for (int b = 0; b < W; ++b) {
                for (std::uint64_t m = rest[b]; m != 0; m &= m - 1) {
                    const Set open = open_cells(f, 64 * b + __builtin_ctzll(m));
                    std::uint64_t common = 0;
#pragma GCC unroll 2
                    for (int w = 0; w < W; ++w) common |= open.w[w] & cross[w];
                    if (common == 0) continue;
#pragma GCC unroll 2
                    for (int w = 0; w < W; ++w) cross[w] |= open.w[w];
                    own[b] |= m & -m;
                    rest[b] ^= m & -m;
                    grew = true;
                }
            }
        }
        Region c{};
#pragma GCC unroll 2
        for (int w = 0; w < W; ++w) { c.lines[along_].w[w] = own[w]; c.lines[1 - along_].w[w] = cross[w]; left.w[w] = rest[w]; }
        return c;
    }

    static void explored(int depth) { g_explored_mass += half_pow(static_cast<std::uint64_t>(depth)) * g_mass_scale; }

    // Counts the region in frame `at`, reached by a branch on a cell of line
    // `from` if any; frame `spare` and those from `free` on are not in use. A
    // node with one value dead is no branch (98% of medium/18297's and 59% of
    // hard/3867's): the search goes on with the other value in place. Of the
    // states in such a row the table gets the first few and, by their key, one
    // in 16 of the rest: with none of them hard/3867 has 22% more nodes, with
    // all of them medium/18297 takes 6% more cycles, with one in 4 three puzzles
    // -5 to +7%.
    //
    // Not shipped:
    // - states of one node left out of the table: medium/38332 +22% nodes, hard/23210 +14%,
    //   easy_large/7382 +12%, medium/18297 level;
    // - a state looked up after the first turns of its settles, while its entry arrives:
    //   medium/38332 +2 to +21% cycles, four others level or slower; the second value's
    //   before the first is searched: medium/38332 +13%;
    // - the next two to six cells of a row with one value dead proved from the same state,
    //   then settled together: 97 in 100 are dead there too, but by a longer proof
    //   (medium/18297 +41% lookups, hard/3867 +31%);
    // - going on with the living value while the other's proof runs: hard/3867 +5 to +25%
    //   cycles;
    // - the 1 to 16 cells after a branch's tested before it, to settle the forced ones once:
    //   medium/18297 up to 40% fewer nodes but +17 to +60% instructions, hard/3867 and
    //   hard/23210 +60% and more;
    // - giving a state up when the FULL cells of its first rows and columns cannot be as
    //   many: 0.4% of medium/18297's states, 3% of hard/23210's;
    // - the lines a dead state's proof needs, to know others by them: 9% of medium/18297's
    //   states found, at best 10% fewer nodes for +59% instructions; skipping a branch's
    //   other value when the first died without its cell: 1% fewer nodes;
    // - the lines the last four proofs of a value's death went by: 18% of medium/18297's
    //   dead values known again and 6% of hard/3867's, for +1% and +9% instructions;
    // - clauses learned from dead values: two thirds of them known again, but by settles in
    //   the nearest cache, and learning takes 12k cycles (medium/18297, hard/3867 and
    //   hard/23210 +40 to +70%; from one in 16 or 64 level); for whole dead subtrees,
    //   resolved back to the branch: nodes level.
    //
    // What is left behind a line often comes to a subproblem counted before on
    // other lines, so there a state also goes by its shape_key(), some 540
    // instructions for 14 lines. Over eight sampling seeds, instructions:
    // hard/3867 -15%, easy_large/36950 -32%, hard/23210 -10%, medium/38332 -5%,
    // medium/18297 level, easy_large/40244 +3%. A table that evicts takes none,
    // as a state has two entries there and the work of an entry, which each hit
    // raises, tells shapes_ nothing (medium/38332 with 4 MB: cycles +4%).
    // Not shipped: states of up to 48 lines (hard/3867 +1%); the shape alone
    // where a line begins (easy_large/36950 +37%, medium/38332 +16%); also
    // within a row of values that leave one alive (level); mirrored shapes too,
    // counted alone (easy_medium/12130 19% of its nodes, medium/38332 7%,
    // others none).
    static constexpr int kShapeLines = 32;
    // A second key that states go by: shape_key() or mirror_key(). While the keys cost more
    // than they save, only one number of lines along the sweep in so many is tried: twins
    // have the same.
    struct SecondKey {
        static constexpr double kWorth = 64;  // lines of a key that one branch node saved pays for
        static constexpr double kWindow = 1 << 17;
        int step = 1;
        double lines = 0, saved = 0;
        void asked(int n) {
            lines += n;
            if (lines < kWindow) return;
            const double pays = saved * kWorth / lines;
            if (pays < 1) step = std::min(2 * step, 16);
            else if (pays > 3) step = std::max(step / 2, 1);
            lines = saved = 0;
        }
    };
    template <bool CREW>
    bool node(int at, int spare, int free, const Region& rg, int from = -1) {
        Frame f = frame(at), g = frame(spare);
        Set left = f.h->live[along_] & rg.lines[along_];
        if (!left.any()) {
            if (rg.whole) st_.solution_found();
            st_.result = 1;
            return true;
        }
        const StateTable::Key key = state_key(f, rg);
        const std::uint64_t nodes_at_entry = st_.branch_nodes;
        const int depth_at_entry = st_.branch_depth;
        const std::size_t path_at_entry = st_.path_len, marks_at_entry = marks_.size();
        const bool latched = st_.skip_probing;
        ++st_.state_lookups;
        if (const StateTable::Slot* const hit = CREW ? st_.state_cache.find_shared(key) : st_.state_cache.find(key)) {
            ++st_.state_hits;
            st_.state_cache.used(hit);
            st_.result = st_.state_cache.count(hit);
            return true;
        }
        u128 total = 0;
        Set rest = left;
        const Region first = component(f, rest, rg);
        const int lines = left.count() + (f.h->live[1 - along_] & rg.lines[1 - along_]).count();
        const auto begins = [&] { return next_line(f, rg, left) != from; };
        // By its mirror image, where the clues have one. Over eight sampling seeds,
        // instructions: easy_large/10810 -37%, easy_medium/8424 -34%, easy_large/12534 +5%.
        // With a window of 2^14 or 2^16 lines easy_large/10810 stops asking before it pays.
        if (clues_alike_[along_] && (left.count() & (mirrors_.step - 1)) == 0 && begins()) {
            const StateTable::Key mirror = mirror_key(f, rg);
            mirrors_.asked(lines);
            if (const StateTable::Slot* const hit = CREW ? st_.state_cache.find_shared(mirror) : st_.state_cache.find(mirror)) {
                ++st_.state_hits;
                st_.state_cache.used(hit);
                mirrors_.saved += static_cast<double>(StateTable::decode_work(StateTable::work(hit)));
                st_.result = st_.state_cache.count(hit);
                return true;
            }
        }
        const bool shaped = lines <= kShapeLines && !st_.state_cache.crowded() && !rest.any() && (left.count() & (shapes_.step - 1)) == 0 && begins();
        StateTable::Key shape{};
        if (shaped) {
            shape = shape_key(f, rg);
            shapes_.asked(lines);
            if (const StateTable::Slot* const hit = CREW ? st_.state_cache.find_shared(shape) : st_.state_cache.find(shape)) {
                st_.state_cache.used(hit);
                const std::uint64_t work = StateTable::decode_work(StateTable::work(hit));
                shapes_.saved += static_cast<double>(work);
                st_.result = st_.state_cache.count(hit);
                st_.state_evictions += insert<CREW>(key, st_.result, work);
                return true;
            }
        }
        if (rest.any()) {
            if (!split<CREW>(at, spare, free, first, rest, total, rg)) return false;
        } else {
            bool open = outlives_last_end(f, g, at, spare, rg);
            if (open) {
                left = f.h->live[along_] & rg.lines[along_];
                if (!left.any()) {
                    if (rg.whole) st_.solution_found();
                    total = 1;
                    open = false;
                }
            }
            if (!open) explored(st_.branch_depth);
            while (open) {
                if (st_.node_limit && ++st_.nodes > st_.node_limit) return false;
                if (g_stop_requested) {
                    if (!CREW || st_.helper == 0) g_stop_path = st_.path_string();
                    return false;
                }
                if (st_.branch_nodes > st_.race_limit.load(std::memory_order_relaxed) && !(CREW && goes_on(st_))) {
                    st_.race_abort = true;
                    return false;
                }
                const int across = crossing(f, rg);
                int line, cell;
                if (__builtin_expect(across >= 0, 0)) {
                    cell = across;
                    line = first_open(f, left, cell);
                    from = kMaxFastCells + cell;
                } else {
                    line = first_line(st_.sweep_way.dir, left);
                    if (line != from) enter(line);
                    from = line;
                    cell = first_cell(f, line);
                }
                const int row = along_ == 0 ? line : cell, col = along_ == 0 ? cell : line;
                if (g_debug_stats) ++g_stat_nodes;
                if ((++st_.branch_nodes & 0xFFFF) == 0 && g_progress_interval > 0.0 && !(CREW && st_.helper != 0)) maybe_print_progress();
                // Both values are settled before either is searched, the second
                // in this node's frame: their entries of the state table arrive
                // meanwhile.
                copy(f, g, rg);
                const std::uint64_t asked = asked_;
                const unsigned ok = settle_both(settle_[0], g, settle_[1], f, row, col, rg);
                if (across < 0) ends_[line].cost[ends_[line].last] += static_cast<double>(asked_ - asked);
                const bool full = ok & 1, empty = ok & 2;
                if (full && empty) {
                    prefetch_state(f, rg);
                    if (!branch<CREW>(spare, at, free, rg, total, from)) return false;
                    break;
                }
                if (!full && !empty) {
                    last_end_ = End{base_[0] + row, base_[1] + col, FULL};
                    explored(st_.branch_depth);
                    break;
                }
                ++st_.branch_depth;
                st_.path_push(full ? '0' : '1');
                explored(st_.branch_depth);
                if (full) {
                    std::swap(f, g);
                    std::swap(at, spare);
                }
                left = f.h->live[along_] & rg.lines[along_];
                if (!left.any()) {
                    if (rg.whole) st_.solution_found();
                    explored(st_.branch_depth);
                    total = 1;
                    break;
                }
                const StateTable::Key k = state_key(f, rg);
                if (st_.branch_depth - depth_at_entry > 3 && (k.b >> 32 & 15) != 0) continue;
                ++st_.state_lookups;
                if (const StateTable::Slot* const hit = CREW ? st_.state_cache.find_shared(k) : st_.state_cache.find(k)) {
                    ++st_.state_hits;
                    st_.state_cache.used(hit);
                    explored(st_.branch_depth);
                    total = st_.state_cache.count(hit);
                    break;
                }
                marks_.push_back(Mark{k, st_.branch_nodes});
            }
            for (; marks_.size() > marks_at_entry; marks_.pop_back())
                st_.state_evictions += insert<CREW>(marks_.back().key, total, st_.branch_nodes - marks_.back().nodes);
            if (latched) {
                for (std::uint64_t n = st_.branch_depth - depth_at_entry; ; --n) {
                    st_.note_latched_subtree(total == 0);
                    // The watchdog wants probing back: a large region is given
                    // back to it.
                    if (!st_.skip_probing && large_ && !st_.on_trial) {
                        st_.race_abort = true;
                        return false;
                    }
                    if (n == 0) break;
                }
            }
            st_.branch_depth = depth_at_entry;
            st_.path_len = path_at_entry;
        }
        copy_words(st_.result, total);
        st_.state_evictions += insert<CREW>(key, total, st_.branch_nodes - nodes_at_entry);
        if (shaped) st_.state_evictions += insert<CREW>(shape, total, st_.branch_nodes - nodes_at_entry);
        return true;
    }
    template <bool CREW>
    bool insert(StateTable::Key k, u128 count, std::uint64_t nodes) { return CREW ? st_.state_cache.insert_shared(k, count, nodes) : st_.state_cache.insert(k, count, nodes); }
    // The cell where a search last ended, both its values dead, often ends the
    // next one too, before the sweep gets there. False when it ends the search
    // of frame f; with one value dead f goes on with the other. An end pays for
    // kEndPays tests, and out of credit one node in 64 has one. Over sampling
    // seeds, instructions: medium/18297 -15%, hard/3867 and medium/38332 level,
    // which without the credit take 12% and 24% more. Not shipped: the last 2,
    // 4 or 8 such cells (medium/18297 -14%, -11%, -7%); branching on the cell
    // instead (hard/3867 seven times the instructions).
    static constexpr int kEndPays = 5;
    __attribute__((always_inline)) bool outlives_last_end(Frame& f, Frame& g, int& at, int& spare, const Region& rg) {
        if (credit_ < 0 && (++untested_ & 63) != 0) return true;
        const End e{last_end_.row - base_[0], last_end_.col - base_[1], last_end_.likely};
        if (e.row < 0 || e.col < 0 || e.row >= span_[0] || e.col >= span_[1]) return true;
        const int i = along_ == 0 ? e.row : e.col, p = along_ == 0 ? e.col : e.row;
        if (!(f.h->live[along_] & rg.lines[along_]).has(i) || !open_cells(f, i).has(p)) return true;
        credit_ = std::max(credit_ - 1, -1);
        copy(f, g, rg);
        if (settle(settle_[0], g, e.row, e.col, e.likely)) return true;
        copy(f, g, rg);
        if (settle(settle_[0], g, e.row, e.col, e.likely ^ 1)) {
            update_key(settle_[0]);
            last_end_.likely ^= 1;
            std::swap(f, g);
            std::swap(at, spare);
            return true;
        }
        credit_ = std::min(std::max(credit_, 0) + kEndPays, 1000);
        return false;
    }

    // `line`: next_line() of the cell branched on, for frames `full` and `empty`. The
    // threads of a crew part here, each taking the values its own way round.
    template <bool CREW>
    bool branch(int full, int empty, int free, const Region& rg, u128& total, int line) {
        int first = 0;
        if (CREW && st_.helper != 0) {
            first = st_.helper == 1 ? 1 : static_cast<int>(_mm_cvtsi128_si64(frame(full).h->key) >> st_.helper) & 1;
            if (first == 1) std::swap(full, empty);
        }
        for (int i = 0; i < 2; ++i) {
            const double mass = g_explored_mass;
            ++st_.branch_depth;
            st_.path_push(i == first ? '0' : '1');
            if (!(i == 0 ? node<CREW>(full, free, free + 1, rg, line) : node<CREW>(empty, full, free, rg, line))) return false;
            st_.path_pop();
            if (g_explored_mass == mass) explored(st_.branch_depth);
            --st_.branch_depth;
            total += st_.result;
            g_counted_so_far += st_.result;
        }
        g_counted_so_far -= total;
        return true;
    }

    // `first`, and the regions of the rows in `rest`.
    template <bool CREW>
    __attribute__((noinline)) bool split(int at, int spare, int free, const Region& first, Set rest, u128& total, const Region& rg) {
        const Frame f = frame(at);
        ++st_.regions_split;
        std::vector<Region> parts{first};
        while (rest.any()) parts.push_back(component(f, rest, rg));
        const double mass = g_explored_mass, scale = g_mass_scale;
        g_mass_scale = scale / static_cast<double>(parts.size());
        total = 1;
        if (CREW && st_.helper != 0) std::rotate(parts.begin(), parts.begin() + st_.helper % static_cast<int>(parts.size()), parts.end());
        for (std::size_t i = 0; i < parts.size() && total != 0; ++i) {
            ++st_.region_calls;
            st_.path_push(static_cast<char>('a' + (i & 15)));
            // The regions share no line, so each goes on in the frame the one
            // before it left.
            parts[i].base = _mm_sub_epi64(f.h->key, region_key(f, parts[i]));
            if (!node<CREW>(at, spare, free, parts[i])) return false;
            st_.path_pop();
            total *= st_.result;
        }
        g_mass_scale = scale;
        g_explored_mass = mass;
        explored(st_.branch_depth);
        return true;
    }

    // --- Estimates ---
    static constexpr double kNear = 16, kApart = 6;
    static constexpr double kTuneGain = 0.95;  // a swap leaves at most this share of the states
    static constexpr std::size_t kPartners = 32;
    // jump: an ancestor further up, so that few steps lead to any (Myers'
    // skew-binary list).
    struct Ancestor { int parent, jump, depth; double weight; };
    int descend(int parent, double weight) {
        const Ancestor& p = lineage_[static_cast<std::size_t>(parent)];
        const Ancestor& q = lineage_[static_cast<std::size_t>(p.jump)];
        const int jump = p.depth - q.depth == q.depth - lineage_[static_cast<std::size_t>(q.jump)].depth ? q.jump : parent;
        lineage_.push_back(Ancestor{parent, jump, p.depth + 1, weight});
        return static_cast<int>(lineage_.size()) - 1;
    }
    int common_ancestor(int a, int b) const {
        const Ancestor* const l = lineage_.data();
        if (l[a].depth < l[b].depth) std::swap(a, b);
        while (l[a].depth > l[b].depth) a = l[l[a].jump].depth >= l[b].depth ? l[a].jump : l[a].parent;
        while (a != b) {
            const bool far = l[a].jump != l[b].jump;
            a = far ? l[a].jump : l[a].parent;
            b = far ? l[b].jump : l[b].parent;
        }
        return a;
    }
    struct Sample { StateTable::Key key; double weight; int parent; unsigned char* frame; Region rg; StateTable::Key own; };  // key: either_key()

    using Layers = std::map<int, std::vector<Sample>>;  // by first unknown cell, in the sweep's order
    // The crossing lines taken first have the layers before the others'.
    int layer_of(int dir, const Frame& f, const Region& rg) const {
        const Set left = f.h->live[along_] & rg.lines[along_];
        const int across = crossing(f, rg);
        if (across >= 0) return (across_last_ ? kMaxFastCells - 1 - across : across) * kMaxFastCells + first_open(f, left, across);
        const int line = first_line(dir, left);
        return (kMaxFastCells + order_.rank[line]) * kMaxFastCells + mirrored(line, first_cell(f, line));
    }
    void sample_root(int dir) {
        salt_ = static_cast<std::uint64_t>(_mm_cvtsi128_si64(frame(0).h->key)) * 0xD6E8FEB86659FD93ULL;
        unsigned char* const root = slot();
        copy(frame(0), frame_at(root), root_);
        lineage_.assign(1, Ancestor{0, 0, 0, 1});
        put(dir, root, root_, 1, 0);
    }
    __attribute__((noinline)) void put(int dir, unsigned char* m, const Region& rg, double weight, int parent) {
        const Frame f = frame_at(m);
        Set left = f.h->live[along_] & rg.lines[along_];
        for (bool whole = true; left.any(); whole = false) {
            Region part = component(f, left, rg);
            unsigned char* to = m;
            if (whole && !left.any()) {
                part = rg;
            } else {
                part.base = _mm_sub_epi64(f.h->key, region_key(f, part));
                to = slot();
                copy(f, frame_at(to), part);
            }
            layers_[layer_of(dir, f, part)].push_back(Sample{either_key(dir, f, part), weight, parent, to, part, state_key(f, part)});
            if (to == m) return;
        }
        free_.push_back(m);
    }
    // The states thought to be in the layers of the lines up to the `stop`th,
    // which it searches, or `enough` of them. Not shipped: fetching the next
    // sample's frame and state while one settles (level, though estimates take
    // 15% of hard/3867's cycles).
    double advance(int dir, int stop, double enough, std::size_t sampled) {
        double total = 0;
        while (!layers_.empty() && total <= enough && layers_.begin()->first / kMaxFastCells - kMaxFastCells < stop && !g_stop_requested) {
            const auto [at, layer] = std::move(*layers_.begin());
            layers_.erase(layers_.begin());
            std::vector<Sample> states = sample(layer, total, sampled);
            const int place = at / kMaxFastCells - kMaxFastCells;  // below 0 a crossing line's
            const int line = place < 0 ? at % kMaxFastCells : order_.line[place];
            const int cell = place >= 0 ? mirrored(line, at % kMaxFastCells) : across_last_ ? -1 - place : kMaxFastCells + place;
            const int row = along_ == 0 ? line : cell, col = along_ == 0 ? cell : line;
            st_.branch_nodes += states.size();
            if (g_debug_stats) g_stat_nodes += states.size();
            for (const Sample& s : states) {
                if (st_.state_cache.find_any(s.own)) {
                    free_.push_back(s.frame);
                    continue;
                }
                const int id = descend(s.parent, s.weight);
                unsigned char* const other = slot();
                copy(frame_at(s.frame), frame_at(other), s.rg);
                const unsigned ok = settle_both(settle_[0], frame_at(other), settle_[1], frame_at(s.frame), row, col, s.rg);
                for (const int val : {FULL, EMPTY}) {
                    unsigned char* const to = val == FULL ? other : s.frame;
                    if (ok >> (val == EMPTY) & 1) put(dir, to, s.rg, s.weight, id);
                    else free_.push_back(to);
                }
            }
        }
        return total;
    }
    __attribute__((noinline)) Layers copied(const Layers& from) {
        Layers to = from;
        for (auto& l : to) {
            for (Sample& s : l.second) {
                const Frame f = frame_at(s.frame);
                s.frame = slot();
                copy(f, frame_at(s.frame), s.rg);
            }
        }
        return to;
    }
    void sort_layers(int dir) {
        Layers to;
        for (const auto& l : layers_) {
            for (const Sample& s : l.second) {
                const Frame f = frame_at(s.frame);
                to[layer_of(dir, f, s.rg)].push_back(s);
            }
        }
        layers_.swap(to);
    }
    void drop(Layers& layers) {
        for (const auto& l : layers)
            for (const Sample& s : l.second) free_.push_back(s.frame);
        layers.clear();
    }

    unsigned char* slot() {
        if (free_.empty()) {
            slots_.emplace_back(static_cast<unsigned char*>(std::aligned_alloc(64, most_bytes_)), std::free);
            if (!slots_.back()) throw std::bad_alloc();
            return slots_.back().get();
        }
        unsigned char* const m = free_.back();
        free_.pop_back();
        return m;
    }
    // Joins the equal states of a layer, adds the number of states it is
    // thought to have to `total` and keeps `sampled` of them at most, each with
    // a chance by its weight. Two samples of weights a and b whose last common
    // ancestor has weight c are both there with a chance of c / ab, so where
    // they meet they stand for ab / c such meetings. Near relatives meet all
    // over a layer, and all its states shrink by them; far ones meet in a state
    // that many paths lead to, and only that state does. With every meeting
    // taken for a chance one hard/3867 was estimated 10 to 20 times too short
    // in one direction. With more samples near relatives shrink their own state
    // only, which matters where few states have most of the paths: log2 of the
    // error from 256 samples 1.7 to 1.0 on insane/7785's regions. Not shipped:
    // kApart growing with the samples, to 9 at 2048 (extreme/2712 +18%
    // instructions over three sampling seeds).
    std::vector<Sample> sample(std::vector<Sample> in, double& total, std::size_t sampled) {
        std::sort(in.begin(), in.end(), [](const Sample& a, const Sample& b) { return a.key.a != b.key.a ? a.key.a < b.key.a : a.key.b < b.key.b; });
        std::vector<Sample> out;
        double paths = 0, meetings = 0, states = 0;
        const double near = sampled > kSampled ? kApart : 0;
        for (std::size_t i = 0, end; i < in.size(); i = end) {
            for (end = i + 1; end < in.size() && in[end].key.a == in[i].key.a && in[end].key.b == in[i].key.b; ++end) free_.push_back(in[end].frame);
            Sample s = in[i];
            s.weight = 0;
            for (std::size_t j = i; j < end; ++j) {
                double popular = 1;
                const std::size_t others = end - i - 1, asked = std::min(others, kPartners);
                const double each = asked == 0 ? 0 : static_cast<double>(others) / static_cast<double>(asked);
                for (std::size_t t = 0; t < asked; ++t) {
                    std::size_t k = j + 1 + t * others / asked;
                    if (k >= end) k -= others + 1;
                    const double from = lineage_[static_cast<std::size_t>(common_ancestor(in[j].parent, in[k].parent))].weight;
                    const double most = std::max(in[j].weight, in[k].weight);
                    if (most > kNear * from || most < near * from) popular += each * in[k].weight / from;
                    else meetings += each * in[j].weight * in[k].weight / from;
                }
                paths += in[j].weight;
                s.weight += in[j].weight / popular;
            }
            states += s.weight;
            out.push_back(s);
        }
        const double shrink = std::max(static_cast<double>(out.size()) / states, 1 / (1 + meetings / paths));
        total += states * shrink;
        for (Sample& s : out) s.weight = std::max(1.0, s.weight * shrink);
        if (out.size() > sampled) {
            const auto rank = [this](const Sample& s) { return s.weight / (static_cast<double>((s.key.a ^ s.key.b ^ salt_) * 0x9E3779B97F4A7C15ULL >> 11) + 1) * 0x1p53; };
            std::nth_element(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(sampled), out.end(), [&](const Sample& a, const Sample& b) { return rank(a) > rank(b); });
            const double least = rank(out[sampled]);
            for (std::size_t i = sampled; i < out.size(); ++i) free_.push_back(out[i].frame);
            out.erase(out.begin() + static_cast<std::ptrdiff_t>(sampled), out.end());
            for (Sample& s : out) s.weight = std::max(s.weight, least);
        }
        return out;
    }

    // Lines and open cells go by their places among each other alone, so that
    // the key is the same wherever on the board they lie. component() has just
    // gone over the frame.
    StateTable::Key shape_key(const Frame& f, const Region& rg) const {
        const Set lines[2] = {f.h->live[0] & rg.lines[0], f.h->live[1] & rg.lines[1]};
        __m128i sum = _mm_setzero_si128();
        for (int s = 0; s < 2; ++s) {
            const __m128i* place = place_[s];
            for (int b = 0; b < W; ++b) {
                for (std::uint64_t m = lines[s].w[b]; m != 0; m &= m - 1, ++place) {
                    const int i = 64 * b + __builtin_ctzll(m);
                    const Set open = s == along_ ? open_cells(f, i) : open_across(f, i, lines[along_]);
                    const Set cells = BlockSpec::ranks(open, lines[1 - s]);
                    const BoardSet there = widen(open, 1 - s);
                    __m128i x = _mm_xor_si128(unshared(MOVED ? seed_here_[s][i] : seed_[s][i], f.con[s][i]), high96(cells_hash(there.w[0], LW == 2 ? there.w[LW - 1] : 0)));
                    x = _mm_aesenc_si128(x, W == 1 ? _mm_cvtsi64_si128(static_cast<long long>(cells.w[0])) : _mm_set_epi64x(static_cast<long long>(cells.w[W - 1]), static_cast<long long>(cells.w[0])));
                    x = _mm_aesenc_si128(_mm_aesenc_si128(_mm_aesenc_si128(x, *place), *place), *place);
                    sum = _mm_add_epi64(sum, x);
                }
            }
        }
        return StateTable::normalize(static_cast<std::uint64_t>(_mm_cvtsi128_si64(sum)), static_cast<std::uint64_t>(_mm_extract_epi64(sum, 1)));
    }
    Set open_across(const Frame& f, int i, const Set& lines) const {
        Set open;
#ifdef __AVX512F__
        if constexpr (W == 1) {
            const __m512i cell = _mm512_set1_epi64(static_cast<long long>(1ULL << i));
            for (int p = lines.first() & ~7, last = lines.last(); p <= last; p += 8)
                open.w[0] |= static_cast<std::uint64_t>(_mm512_test_epi64_mask(_mm512_load_si512(open_ + p), cell)) << p;
            return open;
        }
#endif
        for (int b = 0; b < W; ++b)
            for (std::uint64_t m = lines.w[b]; m != 0; m &= m - 1)
                if (open_cells(f, 64 * b + __builtin_ctzll(m)).has(i)) open.w[b] |= m & -m;
        return open;
    }

    // Whether each clue along side s is the same from both ends, and so are those across it
    // as a whole: what is left behind a line then has a mirror image that the sweep comes to
    // as well.
    bool clues_alike(int s) const {
        const std::vector<const LineSpec*>& across = *specs_[1 - s];
        return std::equal(across.begin(), across.end(), across.rbegin()) && std::all_of(specs_[s]->begin(), specs_[s]->end(), [&](const LineSpec* spec) {
            const BlockSpec& clue = spec->blocks;
            return clue.takes(n_[1 - s]) && std::equal(clue.len, clue.len + clue.blocks / 2, std::reverse_iterator(clue.len + clue.blocks));
        });
    }
    // state_key() of the mirror image. Right on any board, as it goes by the choices that the
    // lines have left. Those of the lines across the sweep change places, and those along it
    // turn about, which turned_ remembers.
    __attribute__((noinline)) StateTable::Key mirror_key(const Frame& f, const Region& rg) {
        __m128i sum = _mm_setzero_si128();
        const int a = 1 - along_, last = n_[a] - 1 - base_[a];
        const Set lines[2] = {f.h->live[0] & rg.lines[0], f.h->live[1] & rg.lines[1]};
        for (int b = 0; b < W; ++b)
            for (std::uint64_t m = lines[a].w[b]; m != 0; m &= m - 1) {
                const int i = 64 * b + __builtin_ctzll(m);
                sum = _mm_add_epi64(sum, line_share(seed_[a][last - i], unshared(seed_[a][base_[a] + i], f.con[a][i])));
            }
        for (int b = 0; b < W; ++b)
            for (std::uint64_t m = lines[along_].w[b]; m != 0; m &= m - 1) {
                const int i = 64 * b + __builtin_ctzll(m);
                const __m128i con = f.con[along_][i];
                const Turned& e = turned(con);
                sum = _mm_add_epi64(sum, same(e.con, con) ? e.other : turn_about(f, i));
            }
        return StateTable::normalize(static_cast<std::uint64_t>(_mm_cvtsi128_si64(sum)), static_cast<std::uint64_t>(_mm_extract_epi64(sum, 1)));
    }
    // What a line along the sweep and the same turned about add to the state key.
    struct Turned { __m128i con, other; };
    static constexpr std::size_t kTurned = 1 << 12;
    Turned& turned(__m128i con) { return turned_[static_cast<std::size_t>(_mm_cvtsi128_si64(con)) % kTurned]; }
    __attribute__((noinline)) __m128i turn_about(const Frame& f, int i) {
        const int n = n_[1 - along_], line = base_[along_] + i;
        LineCells<LW> c = cells(f, along_, i);
        c.unknown = BlockSpec::turned_about(c.unknown, n);
        c.full = BlockSpec::turned_about(c.full, n);
        std::uint64_t k[KW];
        key(c, k);
        const __m128i con = f.con[along_][i];
        const __m128i other = line_share(seed_[along_][line], high96(residual_key_miss<KW>(*(*specs_[along_])[static_cast<std::size_t>(line)], nullptr, 1, static_cast<std::size_t>(n), k)));
        turned(con) = Turned{con, other};
        turned(other) = Turned{other, con};
        return other;
    }
    // The key by which an estimate joins states: that of a state or of its mirror image,
    // where the two can be in one layer, with as many cells settled at either end of the next
    // line.
    StateTable::Key either_key(int dir, const Frame& f, const Region& rg) {
        const StateTable::Key k = state_key(f, rg);
        if (!clues_alike_[along_] || crossing(f, rg) >= 0) return k;
        const Set open = open_cells(f, first_line(dir, f.h->live[along_] & rg.lines[along_])) & rg.lines[1 - along_];
        if (open.first() + open.last() != n_[1 - along_] - 1 - 2 * base_[1 - along_]) return k;
        const StateTable::Key m = mirror_key(f, rg);
        return m.a != k.a ? (m.a < k.a ? m : k) : m.b < k.b ? m : k;
    }

    static StateTable::Key state_key(const Frame& f, const Region& rg) {
        const __m128i k = _mm_sub_epi64(f.h->key, rg.base);
        return StateTable::normalize(static_cast<std::uint64_t>(_mm_cvtsi128_si64(k)), static_cast<std::uint64_t>(_mm_extract_epi64(k, 1)));
    }
    __attribute__((always_inline)) void prefetch_next(const Frame& f, const Region& rg) const {
        const Set left = f.h->live[along_] & rg.lines[along_];
        if (!left.any()) return;
        const int over = crossing(f, rg);
        const int line = over < 0 ? first_line(st_.sweep_way.dir, left) : first_open(f, left, over), cell = over < 0 ? first_cell(f, line) : over;
        const std::uint64_t own = f.along[line].word(0), across = static_cast<std::uint64_t>(_mm_cvtsi128_si64(f.across[cell]));
#pragma GCC unroll 2
        for (int val = 0; val < 2; ++val) {
            table_.prefetch(own ^ static_cast<std::uint64_t>(constant(1 - along_, cell, static_cast<std::uint64_t>(val))[0]));
            table_.prefetch(across ^ static_cast<std::uint64_t>(constant(along_, line, static_cast<std::uint64_t>(val))[0]));
        }
    }
    __attribute__((always_inline)) void prefetch_state(const Frame& f, const Region& rg) const { st_.state_cache.prefetch(state_key(f, rg)); }

    static __m128i region_key(const Frame& f, const Region& rg) {
        __m128i sum = _mm_setzero_si128();
        for (int s = 0; s < 2; ++s)
            for (int b = 0; b < W; ++b)
                for (std::uint64_t m = rg.lines[s].w[b]; m != 0; m &= m - 1) sum = _mm_add_epi64(sum, f.con[s][64 * b + __builtin_ctzll(m)]);
        return sum;
    }

    struct End { int row, col; std::int8_t likely; };  // likely: the value that lived last
    std::unique_ptr<Ends[]> all_ends_;  // by direction and line
    Ends* ends_ = nullptr;              // of the direction under way
    Set across_first_;                  // the crossing lines it takes before all others,
    bool across_last_ = false;          // from the last one on
    bool tuned_ = false;                // whether that is not the lines as they lie
    std::uint64_t asked_ = 0;          // the lines looked up in settles
    End last_end_{-1, -1, FULL};  // by the board's lines
    int credit_ = 0;
    unsigned untested_ = 0;

    SecondKey shapes_, mirrors_;
    bool clues_alike_[2] = {};
    HugeArray<Turned> turned_;  // by a part of con

    // The last lines solved, for their languages.
    static constexpr std::uint64_t kUnaskedKept = 8;
    struct Unasked { BoardSet open; BlockSpec::Later later; };
    std::unique_ptr<Unasked[]> unasked_;
    std::uint64_t last_unasked_ = kUnaskedKept;
    static __m128i unasked() { return _mm_set_epi32(0, 0, 1, 0); }
    static bool same(__m128i a, __m128i b) { const __m128i d = _mm_xor_si128(a, b); return _mm_testz_si128(d, d); }

    struct Mark { StateTable::Key key; std::uint64_t nodes; };

    SolveState& st_;
    std::vector<Mark> marks_;  // the states passed on the path that the table gets once counted
    const std::vector<const LineSpec*>* specs_[2];
    int n_[2], base_[2] = {}, span_[2] = {};  // the region's numbers begin at line base_ of the board, its lines are below span_
    __m128i tag_[2][kMaxFastCells];
    std::uint64_t twice_[2] = {};                 // 2 * base_ in each byte of SweepLine::cells()
    int along_ = 0;  // along_: the sweep goes along rows (0) or columns (1)
    // The root, by the board's lines, to be laid out for a direction.
    __m128i root_key_;
    std::size_t frames_ = 0;
    std::size_t off_[4] = {}, frame_bytes_ = 0, most_bytes_ = 0, mem_bytes_ = 0;  // most_bytes_: the largest frame's
    std::unique_ptr<unsigned char, void (*)(void*)> mem_{nullptr, std::free};
    std::vector<std::unique_ptr<unsigned char, void (*)(void*)>> slots_;  // the frames of estimates
    std::vector<unsigned char*> free_;                                    // those not in use
    std::uint64_t salt_ = 0;
    std::vector<Ancestor> lineage_;              // of the states searched
    Layers layers_;
    Region root_{};
    bool wide_ = false;  // the region is wider_'s
    std::unique_ptr<SweeperBase> wider_;
    std::size_t budget_ = 0;
    bool large_ = false;  // past kSweepBelow
    SweepTable table_;
    SweepLineTable<ProbeLine<KW>> probe_table_;  // apart, or the probes' lines spread out those a sweep meets again
    LineSolveResult res_;

    // The board probes start from, the one a probe is played on, and per cell
    // the values that need no probe (bit 0 FULL, bit 1 EMPTY).
    Board blank_{}, board_{};
    Probe probes_[2];  // a cell's, FULL and EMPTY
    alignas(64) std::uint64_t noted_[KW * kLines] = {};
    __m128i pair_tag_[2][PAIRS ? kLines : 1];     // of PAIRS: a line's tag xor its blank
    alignas(64) __m128i pair_[PAIRS ? 64 : 1][2];  // and a cell settled so, on its line
    // Per line and cell of it, bit 1 for FULL and 0 for EMPTY: a fixpoint is kept,
    // or was and may be over.
    std::uint64_t may_hold_[2][32 * KW][KW] = {};
    __m128i opened_[4];  // open() of (opened_row_, opened_col_)
    int opened_row_ = -1, opened_col_ = -1, known_ = 0;
    int depth_ = 0;
    std::vector<Fills> probed_;  // by cell
    std::uint32_t last_node_ = 0;
    std::vector<std::uint32_t> node_at_;  // by depth, on the path to this node
    std::vector<Fixpoint> fixpoints_;     // by fixpoint()
    std::unique_ptr<std::uint64_t[], FreeDeleter> kept_;  // their boards, fixpoint_words_ each
    std::size_t fixpoint_words_ = 0;

    // What sweeps alone use, behind the rest: puzzles that never sweep take no
    // pages for it. In a union, what init_sweeps() makes.
    int orders_[4][kMaxFastCells];     // the board's lines by direction, as a sweep takes them
    union { Order order_; };                      // of the direction under way
    alignas(64) std::uint64_t open_[64];  // the lines component() has gone over, by their open cells (AVX-512 alone)
    __m128i place_[2][kMaxFastCells];     // a line's part in shape_key(), by its place
    union { Settle settle_[2]; };
    __m128i unasked_key_[kUnaskedKept] = {};
    alignas(64) __m128i cell_[kMaxFastCells][2];  // by position and value
    Line here_[MOVED ? 2 : 1][64 * W][2];         // what a cell settled so xors onto its line, from the region's first on
    __m128i seed_here_[2][MOVED ? 64 * W : 1];
    union { LineCells<LW> root_cells_[2][kMaxFastCells]; };
    __m128i seed_[2][kMaxFastCells];
    __m128i root_hash_[2][kMaxFastCells], root_con_[2][kMaxFastCells];
};
