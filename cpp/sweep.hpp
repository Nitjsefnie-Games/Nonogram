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
    __m128i lang;             // zero: no unknown cell left; all ones: contradiction
    std::uint64_t delta[4];   // xor onto the content's key words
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
    const SweepLine* find(__m128i key) const {
        for (std::size_t i = index(key);; i = (i + 1) & mask_) {
            const __m128i k = slots_[i].key;
            const __m128i d = _mm_xor_si128(k, key);
            if (_mm_testz_si128(d, d)) return &slots_[i];
            if (_mm_testz_si128(k, k)) return nullptr;
        }
    }
    const SweepLine* insert(const SweepLine& e) {
        if (++count_ * 4 > slots()) {
            if (slots() < max_slots_) grow();
            else if (count_ * 2 > slots()) alloc(slots());  // full: everything goes
        }
        return place(e);
    }

private:
    static constexpr std::size_t kMinSlots = 4096;
    std::size_t index(__m128i key) const { return static_cast<std::size_t>(_mm_cvtsi128_si64(key)) & mask_; }
    const SweepLine* place(const SweepLine& e) {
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
        if (depth > depth_) {
            mem_.reset(static_cast<unsigned char*>(std::aligned_alloc(64, depth * frame_bytes_)));
            if (!mem_) throw std::bad_alloc();
            depth_ = depth;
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
                const SweepLine& e = *lookup(s, i, f.s[s].k + i * KW, hash(s, i, f.s[s].k + i * KW));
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

private:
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
        const __m128i t = tag_[s][i];
        __m128i x = _mm_xor_si128(KW == 1 ? _mm_cvtsi64_si128(static_cast<long long>(k[0])) : load128(k), t);
        x = _mm_aesenc_si128(_mm_aesenc_si128(x, t), t);
        if (KW > 2) {
            x = _mm_aesenc_si128(_mm_aesenc_si128(x, t), KW == 3 ? _mm_cvtsi64_si128(static_cast<long long>(k[2])) : load128(k + 2));
            x = _mm_aesenc_si128(_mm_aesenc_si128(x, t), t);
        }
        return x;
    }
    __m128i contribution(int s, int i, __m128i lang) const {
        return line_share(seed_[s][i], lang);
    }

    const SweepLine* lookup(int s, int i, const std::uint64_t* k, __m128i h) {
        const SweepLine* e = table_.find(h);
        return __builtin_expect(e != nullptr, 1) ? e : miss(s, i, k, h);
    }
    __attribute__((noinline)) const SweepLine* miss(int s, int i, const std::uint64_t* k, __m128i h) {
        const std::size_t n = static_cast<std::size_t>(n_[1 - s]);
        const LineSpec& spec = *(*specs_[s])[static_cast<std::size_t>(i)];
        std::int8_t cells[kMaxFastCells + 8];
        std::uint64_t unknown = 0;
        for (int w = 0; w < KW; ++w) unknown |= k[w] & kUnknownBits;
        for (std::size_t p = 0; p < n; p += 8) {
            const std::uint64_t b = _pdep_u64(k[p >> 5] >> (2 * (p & 31)), 0x0303030303030303ULL);
            std::memcpy(cells + p, &b, 8);
        }
        SweepLine e{};
        e.key = h;
        solve_line_batch(cells, 1, n, k, spec, res_, unknown != 0, &g_line_memo[static_cast<std::size_t>(s == 0 ? i : n_[0] + i)]);
        if (res_.total == 0) {
            e.lang = _mm_set1_epi8(-1);
            return table_.insert(e);
        }
        std::uint64_t closed[KW];
        for (int w = 0; w < KW; ++w) closed[w] = k[w];
        for (const int enc : res_.deductions) {
            const int p = deduce_pos(enc);
            const std::uint64_t x = static_cast<std::uint64_t>(UNKNOWN ^ deduce_val(enc)) << (2 * (p & 31));
            e.delta[p >> 5] ^= x;
            closed[p >> 5] ^= x;
            cells[p] = deduce_val(enc);
        }
        unknown = 0;
        for (int w = 0; w < KW; ++w) unknown |= closed[w] & kUnknownBits;
        if (unknown != 0) {
            e.lang = residual_key_miss<KW>(spec, cells, 1, n, closed);
        }
        return table_.insert(e);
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
            const SweepLine& e = *lookup(s, i, own + i * KW, hs[j]);
            const __m128i lang = e.lang;
            if (_mm_test_all_ones(lang)) return false;
            const std::uint64_t alive = !_mm_testz_si128(lang, lang);
            const __m128i c = _mm_and_si128(contribution(s, i, lang), _mm_set1_epi64x(-static_cast<long long>(alive)));
            key = _mm_add_epi64(key, _mm_sub_epi64(c, f.s[s].con[i]));
            f.s[s].con[i] = c;
            f.h->live[s].w[LW == 1 ? 0 : i >> 6] &= ~((alive ^ 1) << (i & 63));
            const int cw = KW == 1 ? 0 : i >> 5;
            const int shift = 2 * (i & 31);
            for (int w = 0; w < KW; ++w) {
                const std::uint64_t d = e.delta[w];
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
    std::size_t off_[4] = {}, frame_bytes_ = 0, depth_ = 0;
    std::unique_ptr<unsigned char, void (*)(void*)> mem_{nullptr, std::free};
    Region root_{};
    bool large_ = false;  // past kSweepBelow
    SweepLineTable table_;
    LineSolveResult res_;
};
