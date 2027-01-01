#pragma once
// Counts the fillings of a small region line by line, from both ends to where they
// meet. What the lines taken from an end leave is, for each line they cross, one of
// a few states, its next cells' choices. All of them together are a key of at most
// 64 bits with the number of ways there, and each line turns the keys before it into
// those behind it, one for each of its fillings. Nothing is propagated, so most keys
// may lead nowhere, more of them the farther from their end (from one end alone two
// to three times the fillings on eight regions of five puzzles), but a filling takes
// some 60 to 100 cycles against a sweep node's 1300 to 3500.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

class LayerCount {
public:
    static constexpr int kMaxCells = 62;  // of a line: its clue's automaton then has 64 states at most

    // A line of the board: its clue, its unknown cells and its FULL ones.
    struct Line { std::vector<unsigned char> len; std::uint64_t open = 0, full = 0; };

    // Takes the lines `along` in turn, `cross` being those they cross. Lines without
    // an unknown cell are as good as filled. Past `most` keys by the bound there is
    // nothing to run.
    LayerCount(const std::vector<Line>& along, const std::vector<Line>& cross, double most) : along_(along), cells_(static_cast<int>(cross.size())) {
        const int n = static_cast<int>(along.size());
        for (int i = 0; i < n; ++i)
            if (along[static_cast<std::size_t>(i)].open != 0) lines_.push_back(i);
        for (std::size_t c = 0; c < cross.size(); ++c) {
            if (cross[c].open == 0) continue;
            for (const int i : lines_) fits_ = fits_ && (along[static_cast<std::size_t>(i)].open >> c & 1) == (cross[c].open >> i & 1);
            sides_[0].crossings.push_back(crossing(cross[c], static_cast<int>(c), n, along, false));
        }
        bound_ = fits_ ? most_keys(along, lines_, sides_[0].crossings, most) : HUGE_VAL;
        if (bound_ > most) return;
        for (std::size_t c = 0; c < cross.size(); ++c)
            if (cross[c].open != 0) sides_[1].crossings.push_back(crossing(cross[c], static_cast<int>(c), n, along, true));
        for (Side& s : sides_) {
            for (std::size_t t = 0; t < lines_.size(); ++t) {
                int bits = 0;
                for (const Crossing& c : s.crossings) bits += width(c, t);
                fits_ = fits_ && bits <= 64;
            }
            s.from.reset(kMinSlots);
            s.from.slots[0].ways = 1;  // the one key 0
            s.from.used = 1;
        }
        to_.reset(kMinSlots);
        ways_ = lines_.empty();
    }

    // No fewer keys than it can meet: those whose crossing lines have as many of
    // their unknown cells FULL as the clues of the lines taken ask for.
    double bound() const { return fits_ ? bound_ : HUGE_VAL; }
    std::uint64_t fillings() const { return fillings_; }
    std::uint64_t keys() const { return keys_; }  // met so far

    // Goes on until `most` fillings are made in all. True when the ends have met, false
    // too when a table gets too large.
    // The end that is thought to have the less to do takes the next line. The fillings
    // of the last one are only looked up among the other end's keys, as most go with
    // none of them.
    bool run(std::uint64_t most) {
        while (sides_[0].at + sides_[1].at < lines_.size()) {
            const bool last = sides_[0].at + sides_[1].at + 1 == lines_.size();
            if (next_ == 0) {
                Layer next[2] = {layer(0, nullptr), layer(1, nullptr)};
                on_ = work(sides_[1], next[1]) < work(sides_[0], next[0]);
                factor_ *= 0x9E3779B97F4A7C15ULL;
                layer_ = last ? layer(on_, meet().data()) : std::move(next[on_]);
            }
            Side& side = sides_[on_];
            for (const std::size_t n = side.from.slots.size(); next_ < n; ++next_) {
                const Slot s = side.from.slots[next_];
                if (s.ways == 0) continue;
                if (fillings_ > most || too_many_) return false;
                ++keys_;
                if (last) fill<LOOK_UP>(layer_, s);
                else fill<STORE>(layer_, s);
            }
            for (Made& h : waiting_) {
                if (h.ways != 0) last ? look_up(h) : put(h);
                h.ways = 0;
            }
            if (!last) std::swap(side.from, to_);
            to_.reset(kMinSlots);
            ++side.at;
            next_ = 0;
        }
        return true;
    }
    // Once run() is through. False when the count does not fit.
    bool count(unsigned __int128& ways) const {
        ways = ways_;
        return !overflown_;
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
    static double most_keys(const std::vector<Line>& along, const std::vector<int>& lines, const std::vector<Crossing>& crossings, double most) {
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
            if (all > most) return HUGE_VAL;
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
    // Up to four neighbouring cells of a line by the states of their crossing lines,
    // which are neighbours in the key too: all their choices together, and what those
    // before each cell add.
    struct alignas(64) Few { Choice all; std::uint64_t more[4] = {}; };
    static constexpr int kFewBits = 8;  // of the key at most, unless one cell alone has more
    struct Fields { int cell = 0, shift = 0; std::uint64_t mask = 0; std::size_t few = 0; };
    struct Layer { Line line; int cells; std::uint64_t empty, full; std::vector<Fields> fields; std::vector<Few> few; };  // empty, full: its known cells

    // The bits that the states before line t take in a key.
    static int width(const Crossing& c, std::size_t t) { return t >= c.steps.size() || c.steps[t].size() < 2 ? 0 : 64 - __builtin_clzll(c.steps[t].size() - 1); }
    // Another hash for each line: the keys before it are read in the order of theirs,
    // and those behind it, each one of them plus one of a few sums, would fill the
    // table from a few places on (hard/3867: 35 to 90 slots passed for each key in
    // tables of 2^14 and 2^16, instead of a third of one).
    std::uint64_t mix(std::uint64_t key) const { return key * factor_; }
    struct Slot { std::uint64_t key = 0, ways = 0; };  // ways: 0 in an empty one
    struct Made { std::uint64_t key = 0, full = 0, ways = 0, hash = 0; };  // a line's filling; full: its FULL cells, of the last line only
    struct Table {
        std::vector<Slot> slots;
        int shift = 64;
        std::size_t used = 0;
        void reset(std::size_t n) {
            slots.assign(n, Slot{});
            shift = 64 - __builtin_ctzll(n);
            used = 0;
        }
        Slot& find(std::uint64_t key, std::uint64_t hash) {
            std::size_t i = hash >> shift;
            while (slots[i].ways != 0 && slots[i].key != key) i = (i + 1) & (slots.size() - 1);
            return slots[i];
        }
    };
    // What the lines taken from one end leave, and the way on from there.
    struct Side { std::vector<Crossing> crossings; Table from; std::size_t at = 0; };  // from: the keys before line `at`

    // The next line for an end to take. places: see meet(), for the last one.
    Layer layer(int end, const int* places) const {
        const Side& side = sides_[end];
        const int cells = cells_;
        const std::size_t t = side.at;
        const Line& l = along_[static_cast<std::size_t>(lines_[end == 0 ? t : lines_.size() - 1 - t])];
        int most = kFewBits;  // of a table: with few keys a large one does not pay
        while (most > 2 && side.from.used >> most == 0) --most;
        Layer y{l, cells, ((1ULL << cells) - 1) & ~l.full & ~l.open, l.full, {}, {}};
        std::vector<Choice> choices[kMaxCells];
        int widths[kMaxCells] = {}, next = 0;
        for (const Crossing& c : side.crossings) {
            widths[c.cell] = width(c, t);
            for (const Step& s : c.steps[t]) {
                const auto behind = [&](int state) { return state < 0 ? 0 : static_cast<std::uint64_t>(places != nullptr ? places[state] : state) << next; };
                // A cell beside a region's part is known, but not always alike to
                // both of its lines.
                if ((l.open >> c.cell & 1) == 0) choices[c.cell].push_back(Choice{behind(std::max(s.empty, s.full)), 0, 0, 0});
                else choices[c.cell].push_back(Choice{behind(s.empty), behind(s.full) - behind(s.empty), std::uint64_t{s.empty >= 0} << c.cell, std::uint64_t{s.full >= 0} << c.cell});
            }
            next += width(c, t + 1);
            if (places != nullptr) places += 64;
        }
        for (int cell = 0, shift = 0; cell < cells;) {
            int bits = widths[cell], end = cell + 1;
            while (end < cells && end < cell + 4 && bits + widths[end] <= most) bits += widths[end++];
            const std::size_t first = y.few.size();
            y.fields.push_back(Fields{cell, shift & 63, (1ULL << bits) - 1, first});
            y.few.resize(first + (1ULL << bits));
            Few* const few = &y.few[first];
            for (int p = cell, low = 0; p < end; low += widths[p++]) {
                const std::vector<Choice>& its = choices[p];
                for (std::size_t s = std::max<std::size_t>(its.size(), 1); s-- > 0;) {
                    const Choice o = its.empty() ? Choice{} : its[s];
                    for (std::size_t k = 0; k < 1ULL << low; ++k) {
                        Few f = few[k];
                        f.more[p - cell] = f.all.more;
                        f.all = Choice{f.all.empty + o.empty, f.all.more + o.more, f.all.may_empty | o.may_empty, f.all.may_full | o.may_full};
                        few[s << low | k] = f;
                    }
                }
            }
            shift += bits;
            cell = end;
        }
        return y;
    }

    static constexpr std::size_t kMinSlots = 1024, kMostSlots = 1 << 24;  // 256 MiB, of at most three tables and a smaller one
    static constexpr unsigned kWaiting = 32;

    void put(const Made& s) {
        Slot& to = to_.find(s.key, s.hash);
        if (to.ways != 0) {
            overflown_ |= __builtin_add_overflow(to.ways, s.ways, &to.ways);
            return;
        }
        to = Slot{s.key, s.ways};
        if (++to_.used * 2 <= to_.slots.size()) return;
        if (to_.slots.size() >= kMostSlots) {
            too_many_ = true;
            return;
        }
        std::swap(spare_, to_);  // all three keep their memory
        to_.reset(4 * spare_.slots.size());
        to_.used = spare_.used;
        for (const Slot& o : spare_.slots) if (o.ways != 0) to_.find(o.key, mix(o.key)) = o;
    }
    // About how long the end takes for its next line, in fillings: by those of a few
    // of its keys. By the number of keys alone hard/3867 takes 15% more instructions
    // and easy_medium/38583 29%. Not shipped: 64 and 200 keys, up to 9% more on
    // easy_medium/108, trivial/35648 and easy_small/30983.
    double work(const Side& side, const Layer& next) {
        static constexpr int kTried = 16;
        static constexpr double kKeyFillings = 3;  // what a key takes beside them
        int keys = 0;
        tried_ = 0;
        for (std::size_t k = 0; keys < kTried && k < side.from.slots.size(); ++k) {
            if (side.from.slots[k].ways == 0) continue;
            ++keys;
            fill<TRY>(next, side.from.slots[k]);
        }
        return (kKeyFillings + static_cast<double>(tried_) / std::max(keys, 1)) * static_cast<double>(side.from.used);
    }

    enum Use { TRY, STORE, LOOK_UP };  // of a filling: only counted, for the next line, or the last line's
    // Its place in the table arrives while others are made.
    template <Use USE>
    __attribute__((always_inline)) void add(std::uint64_t key, std::uint64_t full, std::uint64_t ways) {
        if (USE == TRY) { ++tried_; return; }
        ++fillings_;
        Made& h = waiting_[turn_++ % kWaiting];
        if (h.ways != 0) USE == LOOK_UP ? look_up(h) : put(h);
        h = Made{key, full, ways, mix(key)};
        if (USE == LOOK_UP) __builtin_prefetch(&begins_[h.hash >> shift_]);
        else __builtin_prefetch(&to_.slots[h.hash >> to_.shift]);
    }

    // Every filling of the line behind key s.
    template <Use USE>
    void fill(const Layer& y, const Slot& s) {
        // more[p]: what the cells before p add, FULL instead of EMPTY.
        std::uint64_t more[kMaxCells + 4];
        __m256i sum = _mm256_set_epi64x(static_cast<long long>(y.full), static_cast<long long>(y.empty), 0, 0);
        for (const Fields& f : y.fields) {
            const Few& few = y.few[f.few + (s.key >> f.shift & f.mask)];
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(more + f.cell), _mm256_add_epi64(_mm256_permute4x64_epi64(sum, 0x55), _mm256_load_si256(reinterpret_cast<const __m256i*>(few.more))));
            sum = _mm256_add_epi64(sum, _mm256_load_si256(reinterpret_cast<const __m256i*>(&few.all)));
        }
        more[y.cells] = static_cast<std::uint64_t>(_mm256_extract_epi64(sum, 1));
        const std::uint64_t key = static_cast<std::uint64_t>(_mm256_extract_epi64(sum, 0));
        const std::uint64_t full = static_cast<std::uint64_t>(_mm256_extract_epi64(sum, 3));
        const std::uint64_t may = static_cast<std::uint64_t>(_mm256_extract_epi64(sum, 2)) | ~0ULL << y.cells;  // be EMPTY
        const int blocks = static_cast<int>(y.line.len.size());
        const unsigned char* const len = y.line.len.data();
        if (blocks == 0) {
            if (~may == 0) add<USE>(key, 0, s.ways);
            return;
        }
        // The cells each block can end on, the earlier ones then having room.
        std::uint64_t ends[kMaxCells];
        std::uint64_t begins = ~may ^ (~may - 1);  // up to the first that must be FULL
        for (int j = 0; j < blocks; ++j) {
            const int n = len[j];
            std::uint64_t b = full;
            for (int left = n; left > 1;) {
                const int half = left / 2;
                b &= b << half;
                left -= half;
            }
            b &= begins << (n - 1) & may >> 1 & ~(~may << n);
            if (b == 0) return;
            ends[j] = b;
            // From the cell behind it over those that may be EMPTY, by the carry,
            // to the one before the next block.
            b <<= 1;
            begins = ((((may + b) ^ may) | b) & may) << 1;
        }
        // From the last block back to the first.
        std::uint64_t left[kMaxCells], keys[kMaxCells], fulls[kMaxCells];
        const auto behind = [](std::uint64_t must) { return ~0ULL << (63 - __builtin_clzll(must | 1)); };  // from the last of them on
        int j = blocks - 1;
        left[j] = ends[j] & behind(~may);
        keys[j] = key;
        fulls[j] = 0;
        if (left[j] == 0) return;
        for (;;) {
            if (j == 0) {
                const int n = len[0];
                const std::uint64_t others = fulls[0], before = keys[0];
                for (std::uint64_t m = left[0]; m != 0; m &= m - 1) {
                    const int e = __builtin_ctzll(m) + 1;
                    add<USE>(before + more[e] - more[e - n], USE == LOOK_UP ? others | ((1ULL << e) - (1ULL << (e - n))) : 0, s.ways);
                }
                do if (++j == blocks) return; while (left[j] == 0);
            }
            const int e = __builtin_ctzll(left[j]) + 1, b = e - len[j];
            left[j] &= left[j] - 1;
            keys[j - 1] = keys[j] + more[e] - more[b];
            if (USE == LOOK_UP) fulls[j - 1] = fulls[j] | ((1ULL << e) - (1ULL << b));
            if (USE == LOOK_UP && gate_[b] != nullptr && !gate_[b]->lets(keys[j - 1])) {
                while (left[j] == 0) if (++j == blocks) return;
                continue;
            }
            --j;
            left[j] = ends[j] & ((1ULL << (b - 1)) - 1) & behind(~may & ((1ULL << b) - 1));
        }
    }

    // A key as it meets those of the other end. There a crossing line's state is a
    // place in its clue, and the same place from both ends goes together but for one
    // case: between two blocks the cell before may end one and the cell behind begin
    // the next, not both.
    // full: the cells FULL in the last line; of the other end's keys, those which may not be.
    struct Half { std::uint64_t key = 0, full = 0, ways = 0; };

    // The other end's keys from some cell of the last line on, a bit for each by its
    // hash: what a filling has come to from there on is looked up before the rest of
    // it is made (hard/3867: a third of the fillings are left).
    struct Gate {
        int cell, shift, hash;
        std::vector<std::uint64_t> bits;
        std::uint64_t place(std::uint64_t key) const { return (key >> shift) * 0x9E3779B97F4A7C15ULL >> hash; }
        bool lets(std::uint64_t key) const { const std::uint64_t p = place(key); return (bits[p >> 6] >> (p & 63) & 1) != 0; }
    };
    static constexpr int kGates = 2;  // three and five save a few fillings more, and no instructions

    // Makes the other end's keys ready for the last line, which the end on_ takes:
    // what its states are in a Half, 64 to a crossing line.
    std::vector<int> meet() {
        const Side &side = sides_[on_], &other = sides_[1 - on_];
        const std::size_t n = lines_.size(), count = side.crossings.size();
        std::vector<int> places(64 * count);
        std::vector<Half> parts(64 * count);  // what each state of the other end is in a Half
        int next = 0;
        for (std::size_t c = 0; c < count; ++c) {
            const std::vector<std::vector<Step>>&ahead = side.crossings[c].steps, &back = other.crossings[c].steps;
            std::vector<std::uint64_t> with{1}, before;  // the other end's states that go with each
            for (std::size_t t = n; --t > side.at; with.swap(before)) {
                before.assign(ahead[t].size(), 0);
                for (std::size_t s = 0; s < ahead[t].size(); ++s) {
                    for (const int Step::*cell : {&Step::empty, &Step::full}) {
                        if (ahead[t][s].*cell < 0) continue;
                        for (std::uint64_t m = with[static_cast<std::size_t>(ahead[t][s].*cell)]; m != 0; m &= m - 1) {
                            const int b = back[n - 1 - t][static_cast<std::size_t>(__builtin_ctzll(m))].*cell;
                            if (b >= 0) before[s] |= 1ULL << b;
                        }
                    }
                }
            }
            std::vector<std::uint64_t> sets;  // by place: the other end's states
            for (std::size_t s = 0; s < with.size(); ++s) {
                std::size_t p = 0;
                while (p < sets.size() && (sets[p] & with[s]) == 0) ++p;
                if (p == sets.size()) sets.push_back(0);
                sets[p] |= with[s];
                places[64 * c + s] = static_cast<int>(p);
            }
            for (std::size_t s = 0; s < with.size(); ++s) {
                const int p = places[64 * c + s];
                for (std::uint64_t m = sets[static_cast<std::size_t>(p)]; m != 0; m &= m - 1) {
                    Half& h = parts[64 * c + static_cast<std::size_t>(__builtin_ctzll(m))];
                    h.key = static_cast<std::uint64_t>(p) << next;
                    if ((with[s] & m & -m) == 0) h.full = 1ULL << side.crossings[c].cell;
                }
            }
            next += width(side.crossings[c], side.at + 1);
        }
        std::vector<Half> halves;
        std::uint64_t all = 0;  // that look_up() can add in one word
        halves.reserve(other.from.used);
        for (const Slot& s : other.from.slots) {
            if (s.ways == 0) continue;
            Half h{0, 0, s.ways};
            overflown_ |= __builtin_add_overflow(all, s.ways, &all);
            std::uint64_t key = s.key;
            for (std::size_t c = 0; c < count; ++c) {
                const int bits = width(other.crossings[c], other.at);
                const Half& part = parts[64 * c + (key & ((1ULL << bits) - 1))];
                key >>= bits;
                h.key += part.key;
                h.full |= part.full;
            }
            halves.push_back(h);
        }
        for (int g = 1, low = 0; g <= kGates; ++g) {
            std::size_t c = 0;  // the first of the crossing lines that the gate is for
            for (low = 0; c < count && low * (kGates + 1) < g * next; ++c) low += width(side.crossings[c], side.at + 1);
            if (c == count) break;
            Gate gate{side.crossings[c].cell, low, 58, {}};
            while (1ULL << (64 - gate.hash) < 8 * halves.size() && 64 - gate.hash < next - low) --gate.hash;
            gate.bits.resize(1ULL << (58 - gate.hash));
            for (const Half& h : halves) gate.bits[gate.place(h.key) >> 6] |= 1ULL << (gate.place(h.key) & 63);
            gates_.push_back(std::move(gate));
        }
        for (int b = cells_; b >= 0; --b)
            for (std::size_t g = gates_.size(); g-- > 0;)
                if (gates_[g].cell >= b - 1) gate_[b] = &gates_[g];
        shift_ = 62;
        while (halves.size() >> (63 - shift_) != 0) --shift_;
        begins_.assign((1ULL << (64 - shift_)) + 1, 0);
        for (const Half& h : halves) ++begins_[(mix(h.key) >> shift_) + 1];
        for (std::size_t b = 1; b < begins_.size(); ++b) begins_[b] += begins_[b - 1];
        halves_.resize(halves.size());
        for (std::size_t k = halves.size(); k-- > 0;) halves_[--begins_[(mix(halves[k].key) >> shift_) + 1]] = halves[k];
        begins_.erase(begins_.begin());
        begins_.push_back(static_cast<std::uint32_t>(halves.size()));
        return places;
    }
    void look_up(const Made& h) {
        const std::size_t b = h.hash >> shift_;
        std::uint64_t ways = 0;  // no branch: whether one goes with it is hard to foresee
        for (std::uint32_t k = begins_[b]; k < begins_[b + 1]; ++k) {
            const Half& o = halves_[k];
            ways += ((o.key ^ h.key) | (o.full & h.full)) == 0 ? o.ways : 0;
        }
        overflown_ |= __builtin_add_overflow(ways_, static_cast<unsigned __int128>(ways) * h.ways, &ways_);
    }

    std::vector<Line> along_;
    int cells_;
    std::vector<int> lines_;  // those with unknown cells
    Side sides_[2];  // from the first line, and from the last
    double bound_ = 0;
    bool fits_ = true, overflown_ = false, too_many_ = false;
    int on_ = 0;  // the end that takes a line, and the slot it has come to
    std::size_t next_ = 0;
    std::uint64_t fillings_ = 0, keys_ = 0, tried_ = 0;
    Table to_, spare_;  // the keys behind that line
    Made waiting_[kWaiting];
    unsigned turn_ = 0;
    std::uint64_t factor_ = 1;
    Layer layer_;  // the line that is taken
    std::vector<Half> halves_;  // the other end's keys, by their hash's first bits
    std::vector<std::uint32_t> begins_;  // where those begin
    int shift_ = 0;
    std::vector<Gate> gates_;
    const Gate* gate_[kMaxCells + 1] = {};  // for a filling made from the cell before this one on
    unsigned __int128 ways_ = 0;
};
