#pragma once
// Counts the fillings of a small region line by line, from one end to the other.
// What the lines taken so far leave is, for each line they cross, one of a few
// states, its next cells' choices. All of them together are a key of at most 64
// bits with the number of ways there, and each line turns the keys before it into
// those behind it, one for each of its fillings. Nothing is propagated, so many
// keys may lead nowhere, but a filling takes some 60 cycles against a sweep node's
// 1300 to 3500.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

class LayerCount {
public:
    static constexpr int kMaxCells = 62;  // of a line: its clue's automaton then has 64 states at most
    // By cycles over four sampling seeds medium/38332 (bounds of 0.7M and 1.5M)
    // takes a ninth, easy_medium/38583 (11M) half and easy_medium/12130 (9M) as
    // many as with sweeps alone. Not shipped: 100M (hard/23210 +12%,
    // easy_small/4774 +15%).
    static constexpr double kMostKeys = 2e7;

    // A line of the board: its clue, its unknown cells and its FULL ones.
    struct Line { std::vector<unsigned char> len; std::uint64_t open = 0, full = 0; };

    // Takes the lines `along` in turn, `cross` being those they cross. Lines without
    // an unknown cell are as good as filled.
    LayerCount(const std::vector<Line>& along, const std::vector<Line>& cross) {
        const int n = static_cast<int>(along.size());
        for (int i = 0; i < n; ++i)
            if (along[static_cast<std::size_t>(i)].open != 0) lines_.push_back(i);
        for (std::size_t c = 0; c < cross.size(); ++c) {
            if (cross[c].open == 0) continue;
            for (const int i : lines_) fits_ = fits_ && (along[static_cast<std::size_t>(i)].open >> c & 1) == (cross[c].open >> i & 1);
            for (Side& s : sides_) s.crossings.push_back(crossing(cross[c], static_cast<int>(c), n, along, &s == &sides_[1]));
        }
        bound_ = fits_ ? most_keys(along, lines_, sides_[0].crossings) : HUGE_VAL;
        if (bound_ > kMostKeys) return;
        for (Side& s : sides_) {
            s.layers.reserve(lines_.size());
            for (std::size_t t = 0; t < lines_.size(); ++t) {
                const int i = lines_[&s == &sides_[1] ? lines_.size() - 1 - t : t];
                s.layers.push_back(layer(along[static_cast<std::size_t>(i)], static_cast<int>(cross.size()), s.crossings, t));
            }
            s.from.reset(kMinSlots);
            s.from.slots[0].ways = 1;  // the one key 0
            s.from.used = 1;
        }
        to_.reset(kMinSlots);
    }

    // No fewer keys than it can meet: those whose crossing lines have as many of
    // their unknown cells FULL as the clues of the lines taken ask for. Past
    // kMostKeys there is nothing to run.
    double bound() const { return fits_ ? bound_ : HUGE_VAL; }
    std::uint64_t fillings() const { return fillings_; }
    std::uint64_t keys() const { return keys_; }  // met so far

    // Goes on until `most` fillings are made in all. True when the ends have met.
    // The end with fewer keys takes the next line.
    bool run(std::uint64_t most) {
        while (sides_[0].at + sides_[1].at < lines_.size()) {
            if (next_ == 0) on_ = sides_[1].from.used < sides_[0].from.used;
            Side& side = sides_[on_];
            const Layer& layer = side.layers[side.at];
            for (const std::size_t n = side.from.slots.size(); next_ < n; ++next_) {
                const Slot s = side.from.slots[next_];
                if (s.ways == 0) continue;
                if (fillings_ > most) return false;
                ++keys_;
                fill(layer, s);
            }
            for (Slot& s : waiting_) {
                if (s.ways != 0) put(s);
                s.ways = 0;
            }
            std::swap(side.from, to_);
            to_.reset(kMinSlots);
            ++side.at;
            next_ = 0;
        }
        return true;
    }
    // Once run() is through: each key of one end with those of the other that go on
    // where it stops. False when a count does not fit.
    bool count(unsigned __int128& ways) const {
        ways = 0;
        if (overflown_) return false;
        std::vector<Joint> joints[2];
        if (!join(joints)) return false;
        const int fewer = sides_[1].from.used < sides_[0].from.used;
        const std::vector<Half> few = halves(sides_[fewer], joints[fewer]), many = halves(sides_[1 - fewer], joints[1 - fewer]);
        int shift = 63;
        while (shift > 1 && few.size() >> (64 - shift) != 0) --shift;
        std::vector<std::uint32_t> begin((1ULL << (64 - shift)) + 1);
        for (const Half& h : few) ++begin[(mix(h.key) >> shift) + 1];
        for (std::size_t b = 1; b < begin.size(); ++b) begin[b] += begin[b - 1];
        std::vector<Half> sorted(few.size());
        std::vector<std::uint32_t> at(begin.begin(), begin.end() - 1);
        for (const Half& h : few) sorted[at[mix(h.key) >> shift]++] = h;
        for (const Half& h : many) {
            const std::size_t b = mix(h.key) >> shift;
            unsigned __int128 others = 0;
            for (std::uint32_t k = begin[b]; k < begin[b + 1]; ++k)
                if (sorted[k].key == h.key && (sorted[k].bars & h.bars) == 0) others += sorted[k].ways;
            if (others > ~static_cast<unsigned __int128>(0) / h.ways || __builtin_add_overflow(ways, others * h.ways, &ways)) return false;
        }
        return true;
    }

private:
    // A clue read cell by cell is in a gap, which goes on with an EMPTY cell and
    // ends with a FULL one, or in a block. Each state is followed by the next one
    // or, a gap, by itself.
    struct Clue {
        std::uint64_t gaps = 1, ends = 0, inside = 0;  // ends: a block's last cell
        int states = 1;
        Clue(const Line& l, bool back) {
            for (std::size_t j = 0; j < l.len.size(); ++j) {
                const int n = l.len[back ? l.len.size() - 1 - j : j];
                inside |= ((1ULL << (n - 1)) - 1) << states;
                states += n;
                ends |= 1ULL << (states - 1);
                gaps |= 1ULL << states++;
            }
        }
        std::uint64_t accepting() const { return 3ULL << (states - 2 + (states == 1)) & ((2ULL << (states - 1)) - 1); }
        std::uint64_t filled() const { return (gaps | inside) & ((1ULL << (states - 1)) - 1); }  // states with a FULL cell next
    };
    // A state of a crossing line before a line is taken: those behind the line's
    // cell, -1 for none, and the unknown cells among the lines taken before that
    // it has FULL.
    struct Step { int empty = -1, full = -1, before = -1; };
    struct Crossing { int cell = 0; std::vector<std::vector<Step>> steps; std::vector<bool> open; };  // cell: its place on the lines taken; open: whether it is unknown there

    // States that leave the same choices are one.
    static Crossing crossing(const Line& l, int cell, int n, const std::vector<Line>& along, bool back) {
        const Clue clue(l, back);
        const auto place = [&](int k) { return back ? n - 1 - k : k; };
        const auto may = [&](int k, bool full) { const int p = place(k); return (l.open >> p & 1) != 0 || ((l.full >> p & 1) != 0) == full; };
        std::uint64_t reached[kMaxCells + 1] = {1};
        for (int k = 0; k < n; ++k) {
            const std::uint64_t r = reached[k];
            reached[k + 1] = (may(k, false) ? (r & clue.gaps) | (r & clue.ends) << 1 : 0) | (may(k, true) ? (r & clue.filled()) << 1 : 0);
        }
        Crossing c;
        c.cell = cell;
        int after[64], state[64];
        for (int s = 0; s < clue.states; ++s) after[s] = (clue.accepting() >> s & 1) != 0 ? 0 : -1;
        for (int k = n - 1; k >= 0; --k) {
            std::fill_n(state, clue.states, -1);
            std::vector<Step> steps;
            const bool taken = along[static_cast<std::size_t>(place(k))].open != 0;
            for (std::uint64_t m = reached[k]; m != 0; m &= m - 1) {
                const int s = __builtin_ctzll(m);
                Step step;
                if (may(k, false) && ((clue.gaps | clue.ends) >> s & 1) != 0) step.empty = after[(clue.gaps >> s & 1) != 0 ? s : s + 1];
                if (may(k, true) && (clue.filled() >> s & 1) != 0) step.full = after[s + 1];
                if (step.empty < 0 && step.full < 0) continue;
                if (!taken) {
                    state[s] = std::max(step.empty, step.full);
                    continue;
                }
                const auto same = std::find_if(steps.begin(), steps.end(), [&](const Step& o) { return o.empty == step.empty && o.full == step.full; });
                state[s] = static_cast<int>(same - steps.begin());
                if (same == steps.end()) steps.push_back(step);
            }
            std::copy_n(state, clue.states, after);
            if (!taken) continue;
            c.steps.push_back(std::move(steps));
            c.open.push_back((l.open >> place(k) & 1) != 0);
        }
        std::reverse(c.steps.begin(), c.steps.end());
        std::reverse(c.open.begin(), c.open.end());
        if (!c.steps.empty() && !c.steps[0].empty()) c.steps[0][0].before = 0;
        for (std::size_t t = 0; t + 1 < c.steps.size(); ++t) {
            for (const Step& s : c.steps[t]) {
                if (s.before < 0) continue;
                if (s.empty >= 0) c.steps[t + 1][static_cast<std::size_t>(s.empty)].before = s.before;
                if (s.full >= 0) c.steps[t + 1][static_cast<std::size_t>(s.full)].before = s.before + c.open[t];
            }
        }
        return c;
    }
    static double most_keys(const std::vector<Line>& along, const std::vector<int>& lines, const std::vector<Crossing>& crossings) {
        double all = 0;
        std::size_t filled = 0;
        std::vector<double> keys, more;  // by those FULL so far
        for (std::size_t t = 0; t < lines.size(); ++t) {
            keys.assign(1, 1.0);
            for (const Crossing& c : crossings) {
                more.assign(keys.size() + t, 0.0);
                for (const Step& s : c.steps[t])
                    if (s.before >= 0)
                        for (std::size_t k = 0; k < keys.size(); ++k) more[k + static_cast<std::size_t>(s.before)] += keys[k];
                keys.swap(more);
            }
            if (filled < keys.size()) all += keys[filled];
            if (all > kMostKeys) return HUGE_VAL;
            const Line& l = along[static_cast<std::size_t>(lines[t])];
            for (const unsigned char b : l.len) filled += b;
            filled -= static_cast<std::size_t>(__builtin_popcountll(l.full));
        }
        return all;
    }

    // What a crossing line in some state adds to the key behind the line: with its
    // cell EMPTY, and how much more with it FULL. Then that cell, where it may be
    // EMPTY and where FULL. Sums of them are the sets of such cells.
    struct Choice { std::uint64_t empty = 0, more = 0, may_empty = 0, may_full = 0; };
    struct Field { const Choice* choices; std::uint64_t mask = 0; int shift = 0; };  // of a cell of the line, its crossing line's state in the key
    struct Layer { Line line; int cells; std::uint64_t empty, full; std::vector<Field> fields; std::vector<Choice> choices; };  // empty, full: its known cells

    // The bits that the states before line t take in a key.
    static int width(const Crossing& c, std::size_t t) { return t >= c.steps.size() || c.steps[t].size() < 2 ? 0 : 64 - __builtin_clzll(c.steps[t].size() - 1); }
    Layer layer(const Line& l, int cells, const std::vector<Crossing>& crossings, std::size_t t) {
        static constexpr Choice kNothing{};
        Layer y{l, cells, ((1ULL << cells) - 1) & ~l.full & ~l.open, l.full, std::vector<Field>(static_cast<std::size_t>(cells), Field{&kNothing}), {}};
        std::size_t room = 0;
        for (const Crossing& c : crossings) room += c.steps[t].size();
        y.choices.reserve(room);
        int shift = 0, next = 0;
        for (const Crossing& c : crossings) {
            const int bits = width(c, t), more = width(c, t + 1);
            if (shift + bits > 64 || next + more > 64) {
                fits_ = false;
                return y;
            }
            y.fields[static_cast<std::size_t>(c.cell)] = Field{y.choices.data() + y.choices.size(), (1ULL << bits) - 1, bits > 0 ? shift : 0};
            for (const Step& s : c.steps[t]) {
                const auto behind = [&](int state) { return state <= 0 ? 0 : static_cast<std::uint64_t>(state) << next; };
                // A cell beside a region's part is known, but not always alike to
                // both of its lines.
                if ((l.open >> c.cell & 1) == 0) y.choices.push_back(Choice{behind(std::max(s.empty, s.full)), 0, 0, 0});
                else y.choices.push_back(Choice{behind(s.empty), behind(s.full) - behind(s.empty), std::uint64_t{s.empty >= 0} << c.cell, std::uint64_t{s.full >= 0} << c.cell});
            }
            shift += bits;
            next += more;
        }
        return y;
    }

    static std::uint64_t mix(std::uint64_t key) {
        key *= 0x9E3779B97F4A7C15ULL;
        return (key ^ key >> 32) * 0xD6E8FEB86659FD93ULL;
    }
    struct Slot { std::uint64_t key = 0, ways = 0; };  // ways: 0 in an empty one
    struct Table {
        std::vector<Slot> slots;
        int shift = 64;
        std::size_t used = 0;
        void reset(std::size_t n) {
            slots.assign(n, Slot{});
            shift = 64 - __builtin_ctzll(n);
            used = 0;
        }
        std::size_t place(std::uint64_t key) const { return static_cast<std::size_t>(mix(key) >> shift); }
        Slot& find(std::uint64_t key) {
            std::size_t i = place(key);
            while (slots[i].ways != 0 && slots[i].key != key) i = (i + 1) & (slots.size() - 1);
            return slots[i];
        }
    };
    static constexpr std::size_t kMinSlots = 1024;
    static constexpr unsigned kWaiting = 32;

    void put(const Slot& s) {
        Slot& to = to_.find(s.key);
        if (to.ways != 0) {
            overflown_ |= __builtin_add_overflow(to.ways, s.ways, &to.ways);
            return;
        }
        to = s;
        if (++to_.used * 2 <= to_.slots.size()) return;
        std::swap(spare_, to_);  // all three keep their memory
        to_.reset(4 * spare_.slots.size());
        to_.used = spare_.used;
        for (const Slot& o : spare_.slots) if (o.ways != 0) to_.find(o.key) = o;
    }
    // Its place in the table arrives while others are made.
    __attribute__((always_inline)) void add(std::uint64_t key, std::uint64_t ways) {
        ++fillings_;
        Slot& s = waiting_[turn_++ % kWaiting];
        if (s.ways != 0) put(s);
        s = Slot{key, ways};
        __builtin_prefetch(&to_.slots[to_.place(key)]);
    }

    // Every filling of the line behind key s.
    void fill(const Layer& y, const Slot& s) {
        // more[p]: what the cells before p add, FULL instead of EMPTY.
        std::uint64_t more[kMaxCells + 2];
        __m256i sum = _mm256_set_epi64x(static_cast<long long>(y.full), static_cast<long long>(y.empty), 0, 0);
        for (int p = 0; p < y.cells; ++p) {
            const Field& f = y.fields[static_cast<std::size_t>(p)];
            more[p] = static_cast<std::uint64_t>(_mm256_extract_epi64(sum, 1));
            sum = _mm256_add_epi64(sum, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(f.choices + ((s.key >> f.shift) & f.mask))));
        }
        more[y.cells] = static_cast<std::uint64_t>(_mm256_extract_epi64(sum, 1));
        const std::uint64_t key = static_cast<std::uint64_t>(_mm256_extract_epi64(sum, 0));
        const std::uint64_t full = static_cast<std::uint64_t>(_mm256_extract_epi64(sum, 3));
        const std::uint64_t must = ((1ULL << y.cells) - 1) & ~static_cast<std::uint64_t>(_mm256_extract_epi64(sum, 2));  // be FULL
        const int blocks = static_cast<int>(y.line.len.size());
        const unsigned char* const len = y.line.len.data();
        if (blocks == 0) {
            if (must == 0) add(key, s.ways);
            return;
        }
        // Where each block can begin, the later ones then having room.
        std::uint64_t begins[kMaxCells];
        for (int j = blocks - 1; j >= 0; --j) {
            const int n = len[j];
            std::uint64_t b = full;
            for (int left = n; left > 1;) {
                const int half = left / 2;
                b &= b >> half;
                left -= half;
            }
            b &= ~(must << 1) & ~(must >> n);
            if (j == blocks - 1) {
                const int last = 64 - (must != 0 ? __builtin_clzll(must) : 64) - n;
                if (last > 0) b &= ~0ULL << last;
            } else {
                // From the cell behind this block over cells that may be EMPTY
                // to the one before the next.
                std::uint64_t gap = begins[j + 1] >> 1, over = ~must;
                for (int far = 1; far < y.cells; far *= 2) {
                    gap |= over & gap >> far;
                    over &= over >> far;
                }
                b &= gap >> n;
            }
            if (b == 0) return;
            begins[j] = b;
        }
        std::uint64_t left[kMaxCells], keys[kMaxCells];
        left[0] = begins[0] & (must ^ (must - 1));  // up to the first that must be FULL
        keys[0] = key;
        if (left[0] == 0) return;
        for (int j = 0;;) {
            if (j == blocks - 1) {
                const int n = len[j];
                const std::uint64_t before = keys[j];
                for (std::uint64_t m = left[j]; m != 0; m &= m - 1) {
                    const int b = __builtin_ctzll(m);
                    add(before + more[b + n] - more[b], s.ways);
                }
                do if (--j < 0) return; while (left[j] == 0);
            }
            const int b = __builtin_ctzll(left[j]), end = b + len[j];
            left[j] &= left[j] - 1;
            const std::uint64_t ahead = must & ~0ULL << end;
            keys[j + 1] = keys[j] + more[end] - more[b];
            ++j;
            left[j] = begins[j] & ~0ULL << (end + 1) & (ahead ^ (ahead - 1));
        }
    }

    // What the lines taken from one end leave, and the way on from there.
    struct Side { std::vector<Crossing> crossings; std::vector<Layer> layers; Table from; std::size_t at = 0; };  // from: the keys before line `at`

    // Where the ends have met a crossing line's state is a place in its clue, and
    // those of both ends there go together but for one case: between two blocks the
    // cell before may end a block and the cell behind begin the next one, not both.
    // place: -1 for none; bars: what the other end may not have.
    struct Joint { int place = -1; bool bars = false; };  // of a state; 64 to a crossing line
    struct Half { std::uint64_t key = 0, bars = 0, ways = 0; };  // a key with places in place of states

    bool join(std::vector<Joint>* joints) const {
        const std::size_t n = lines_.size(), met = sides_[0].at, count = sides_[0].crossings.size();
        for (int e = 0; e < 2; ++e) joints[e].assign(64 * count, Joint{});
        for (std::size_t c = 0; c < count; ++c) {
            const std::vector<std::vector<Step>>&there = sides_[0].crossings[c].steps, &back = sides_[1].crossings[c].steps;
            std::vector<std::uint64_t> with{1}, before;  // the states of the other end that go with each
            for (std::size_t t = n; t-- > met; with.swap(before)) {
                before.assign(there[t].size(), 0);
                for (std::size_t s = 0; s < there[t].size(); ++s) {
                    for (const int Step::*cell : {&Step::empty, &Step::full}) {
                        if (there[t][s].*cell < 0) continue;
                        for (std::uint64_t m = with[static_cast<std::size_t>(there[t][s].*cell)]; m != 0; m &= m - 1) {
                            const int b = back[n - 1 - t][static_cast<std::size_t>(__builtin_ctzll(m))].*cell;
                            if (b >= 0) before[s] |= 1ULL << b;
                        }
                    }
                }
            }
            std::vector<std::uint64_t> places;
            Joint *const a = &joints[0][64 * c], *const b = &joints[1][64 * c];
            for (std::size_t s = 0; s < with.size(); ++s) {
                if (with[s] == 0) continue;
                std::size_t p = 0;
                while (p < places.size() && (places[p] & with[s]) == 0) ++p;
                if (p == places.size()) places.push_back(0);
                places[p] |= with[s];
                a[s].place = static_cast<int>(p);
            }
            for (std::size_t s = 0; s < with.size(); ++s) {
                if (with[s] == 0) continue;
                const std::uint64_t all = places[static_cast<std::size_t>(a[s].place)];
                a[s].bars = with[s] != all;
                for (std::uint64_t m = all; m != 0; m &= m - 1) {
                    Joint& o = b[__builtin_ctzll(m)];
                    o.place = a[s].place;
                    o.bars |= (with[s] & m & -m) == 0;
                }
            }
            for (std::size_t s = 0; s < with.size(); ++s)
                for (int o = 0; o < 64; ++o)
                    if ((with[s] >> o & 1) != (a[s].place >= 0 && a[s].place == b[o].place && !(a[s].bars && b[o].bars))) return false;
        }
        return true;
    }
    std::vector<Half> halves(const Side& side, const std::vector<Joint>& joints) const {
        std::vector<Half> halves;
        halves.reserve(side.from.used);
        const std::size_t count = side.crossings.size();
        std::vector<int> bits(count), places(count);
        for (std::size_t c = 0; c < count; ++c) {
            bits[c] = width(side.crossings[c], side.at);
            places[c] = width(sides_[0].crossings[c], sides_[0].at);
        }
        for (const Slot& s : side.from.slots) {
            if (s.ways == 0) continue;
            Half h{0, 0, s.ways};
            std::uint64_t key = s.key;
            bool living = true;
            for (std::size_t c = 0; c < count; ++c) {
                const Joint& j = joints[64 * c + (key & ((1ULL << bits[c]) - 1))];
                key >>= bits[c];
                living &= j.place >= 0;
                h.key = h.key << places[c] | static_cast<std::uint64_t>(j.place & 63);
                h.bars |= std::uint64_t{j.bars} << c;
            }
            if (living) halves.push_back(h);
        }
        return halves;
    }

    std::vector<int> lines_;  // those with unknown cells
    Side sides_[2];  // from the first line, and from the last
    double bound_ = 0;
    bool fits_ = true, overflown_ = false;
    int on_ = 0;  // the end that takes a line, and the slot it has come to
    std::size_t next_ = 0;
    std::uint64_t fillings_ = 0, keys_ = 0;
    Table to_, spare_;  // the keys behind that line
    Slot waiting_[kWaiting];
    unsigned turn_ = 0;
};
