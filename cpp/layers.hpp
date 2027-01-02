#pragma once
// Counts the fillings of a small region line by line, from both ends to where they
// meet. What the lines taken from an end leave is, for each line they cross, one of
// a few states, its next cells' choices. All of them together are a key of at most
// 8 bytes with the number of ways there, and each line turns the keys before it into
// those behind it, one for each of its fillings. Nothing is propagated, so most keys
// may lead nowhere, more of them the farther from their end (from one end alone two
// to three times the fillings on eight regions of five puzzles), but a filling takes
// some 60 cycles against a sweep node's 1300 to 3500: keys with the same fillings are
// taken together, 64 at a time. One key after the other, each with its own fillings,
// hard/3867's regions take 2.4 times the instructions and twice the cycles.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "planes.hpp"

class LayerCount {
public:
    static inline std::size_t near = 1 << 16;  // keys in a part, below which 16 bits say where one is; less only in a test
    static inline double few = 1 << 16;  // fillings of the last line, below which each meets the other end's keys at once where those are laid out, and after which join() knows how many do; less only in a test
    static inline std::uint64_t most_sums = 16;  // words a key of the other end, above which a group of them lies as it is; less only in a test
    static inline double wait_below = 2;  // fillings of the last line for a key of the other end, below which they are made before its keys are laid out; other only in a test
    static constexpr int kMaxCells = 62;  // of a line: its clue's automaton then has 64 states at most

    // A line of the board: its clue, its unknown cells and its FULL ones.
    struct Line {
        std::vector<unsigned char> len;
        std::uint64_t open = 0, full = 0;
        bool operator==(const Line& o) const { return len == o.len && open == o.open && full == o.full; }
    };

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
        mirrored_ = mirrored(along, cross);
        bound_ = fits_ ? most_keys(along, lines_, sides_[0].crossings, mirrored_ ? 2 * most : most) : HUGE_VAL;
        if (mirrored_) bound_ /= 2;
        if (bound_ <= most) cross_ = cross;
    }

    // No fewer keys than it can meet, or of a region that is its own mirror image half
    // of that, where most pairs are of two (see set_mirror()): those whose crossing lines have as many of
    // their unknown cells FULL as the clues of the lines taken ask for.
    double bound() const { return fits_ ? bound_ : HUGE_VAL; }
    // What the crossing lines still ask for, number by number: with the same of the
    // lines taken, which a LayerCount the other way round has, all that the count
    // hangs on. Cells that are known, and where on the board it lies, are not in it.
    template <class Add>
    void shape(const Add& add) const {
        for (const Crossing& c : sides_[0].crossings) {
            for (std::size_t t = 0; t < c.steps.size(); ++t) {
                const std::uint64_t open = c.open >> t & 1;
                add(c.steps[t].size() << 1 | open);
                for (const Step& s : c.steps[t]) add(open != 0 ? static_cast<std::uint64_t>(s.empty + 1) << 8 | static_cast<std::uint64_t>(s.full + 1) : static_cast<std::uint64_t>(std::max(s.empty, s.full)));
            }
        }
    }
    std::uint64_t fillings() const { return fillings_; }
    std::uint64_t keys() const { return keys_; }  // met so far

    // Where bound() is not past `most`. False when it takes more than `most` fillings,
    // or a key or a table gets too large, or once stopped() says so, which is asked every
    // few thousand keys. goes_on() says whether run() can then be called again, for as
    // many fillings more from the last whole line on.
    // The end that is thought to have the less to do takes the next line. The fillings
    // of the last one are only looked up among the other end's keys, as most go with
    // none of them.
    bool run(std::uint64_t most, bool (*stopped)() = [] { return false; }) {
        stopped_ = stopped;
        most_ = fillings_ + std::min(most, ~fillings_);
        if (!std::exchange(goes_on_, false) && !begin()) return false;
        bool last = false;
        while (sides_[0].at + sides_[1].at < lines_.size()) {
            last = sides_[0].at + sides_[1].at + 1 == lines_.size();
            on_ = sides_[1].at < sides_[0].at;
            if (!last && sides_[on_].at < alike_ && sides_[on_].at != sides_[1 - on_].at) {
                sides_[on_].from = sides_[1 - on_].from;
                ++sides_[on_].at;
                look_ahead();
                continue;
            }
            on_ = sides_[1].work < sides_[0].work;
            Side& side = sides_[on_];
            // A line that is thought to take too many is not begun.
            if (side.made > static_cast<double>(most_ - fillings_)) return give_up();
            if (last) {
                if (stopped_()) return false;
                pool_ = Keys();  // its memory is for what meet() makes
                const std::vector<int> as = meet(side.made);
                set_layer(as.data());
            } else {
                begin_parts(side.made);
                if (mirrored_) set_mirror(side.crossings, side.at + 1);
            }
            if (!(last ? take<true>(side.next, side.from) : take<false>(side.next, side.from))) return !last && fillings_ > most_ && !too_many_ && give_up();
            keys_ += side.from.size();
            if (last) {
                if (stores_) meet_parts();
            } else {
                side.from.clear();
                end_parts(side.from);
                if (too_many_) return false;
            }
            ++side.at;
            if (!last) look_ahead();
        }
        return true;
    }
    bool goes_on() const { return goes_on_; }
    // Once run() is through. False when the count does not fit.
    bool count(unsigned __int128& ways) const {
        ways = ways_;
        return !overflown_;
    }

    // Whether each of the lines `along` is its own mirror image, and the lines `cross`
    // are each other's.
    static __attribute__((noinline)) bool mirrored(const std::vector<Line>& along, const std::vector<Line>& cross) {
        return std::equal(cross.begin(), cross.end(), cross.rbegin()) && own_images(along, static_cast<int>(cross.size()));
    }

private:
    static bool own_images(const std::vector<Line>& lines, int cells) {
        return std::all_of(lines.begin(), lines.end(), [&](const Line& l) { return l == turned(l, cells); });
    }
    bool begin() {
        for (std::size_t c = 0; c < cross_.size(); ++c)
            if (cross_[c].open != 0) sides_[1].crossings.push_back(crossing(cross_[c], static_cast<int>(c), static_cast<int>(along_.size()), along_, true));
        for (Side& s : sides_) {
            for (std::size_t t = 0; t < lines_.size(); ++t)
                if (places(s.crossings, t).back().byte >= kPlanes) return false;
            s.from.push_back(Key{0, 1});
        }
        ways_ = lines_.empty();
        if (own_images(cross_, static_cast<int>(along_.size())))
            while (alike_ < lines_.size() / 2 && along_[static_cast<std::size_t>(lines_[alike_])] == along_[static_cast<std::size_t>(lines_[lines_.size() - 1 - alike_])]) ++alike_;
        for (on_ = 0; !lines_.empty() && on_ < 2; ++on_) look_ahead();
        return true;
    }
    // Of what it has, only the keys before the next lines are kept.
    bool give_up() {
        pool_ = Keys();
        goes_on_ = true;
        return false;
    }
    static Line turned(const Line& l, int cells) {
        Line m{std::vector<unsigned char>(l.len.rbegin(), l.len.rend()), 0, 0};
        for (int c = 0; c < cells; ++c) {
            m.open |= (l.open >> c & 1) << (cells - 1 - c);
            m.full |= (l.full >> c & 1) << (cells - 1 - c);
        }
        return m;
    }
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
    // Those of each line taken, one after the other from the last line on.
    class Steps {
    public:
        struct Of {
            Step *first, *last;
            Step* begin() const { return first; }
            Step* end() const { return last; }
            std::size_t size() const { return static_cast<std::size_t>(last - first); }
            bool empty() const { return first == last; }
            Step& operator[](std::size_t s) const { return first[s]; }
        };
        explicit Steps(std::size_t lines = 0) { begins_.reserve(lines + 1); all_.reserve(8 * lines); }
        std::size_t size() const { return begins_.size() - 1; }
        bool empty() const { return size() == 0; }
        Of operator[](std::size_t t) { return {all_.data() + begins_[size() - 1 - t], all_.data() + begins_[size() - t]}; }
        Of operator[](std::size_t t) const { return const_cast<Steps&>(*this)[t]; }
        // To the line before the others, its place among its own.
        int add(const Step& step) {
            const std::size_t first = static_cast<std::size_t>(begins_.back());
            std::size_t s = first;
            while (s < all_.size() && (all_[s].empty != step.empty || all_[s].full != step.full)) ++s;
            if (s == all_.size()) all_.push_back(step);
            return static_cast<int>(s - first);
        }
        void close() { begins_.push_back(static_cast<int>(all_.size())); }
    private:
        std::vector<Step> all_;
        std::vector<int> begins_{0};
    };
    struct Crossing { int cell = 0; Steps steps; std::uint64_t open = 0; };  // cell: its place on the lines taken; open: whether it is unknown there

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
        Crossing c{cell, Steps(static_cast<std::size_t>(n)), 0};
        int after[64], state[64];
        for (int s = 0; s < clue.states; ++s) after[s] = (clue.accepting() >> s & 1) != 0 ? 0 : -1;
        for (int k = n - 1; k >= 0; --k) {
            std::fill_n(state, clue.states, -1);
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
                state[s] = c.steps.add(step);
            }
            std::copy_n(state, clue.states, after);
            if (!taken) continue;
            c.steps.close();
            c.open = c.open << 1 | (l.open >> place(k) & 1);
        }
        if (!c.steps.empty() && !c.steps[0].empty()) c.steps[0][0].before = 0;
        for (std::size_t t = 0; t + 1 < c.steps.size(); ++t) {
            for (const Step& s : c.steps[t]) {
                if (s.before < 0) continue;
                if (s.empty >= 0) c.steps[t + 1][static_cast<std::size_t>(s.empty)].before = s.before;
                if (s.full >= 0) c.steps[t + 1][static_cast<std::size_t>(s.full)].before = s.before + static_cast<int>(c.open >> t & 1);
            }
        }
        return c;
    }
    static double most_keys(const std::vector<Line>& along, const std::vector<int>& lines, const std::vector<Crossing>& crossings, double most) {
        double all = 0;
        std::size_t filled = 0;
        std::vector<double> keys, more;  // by those FULL so far, of which more than `filled` are not asked for
        for (std::size_t t = 0; t < lines.size(); ++t) {
            keys.assign(1, 1.0);
            for (const Crossing& c : crossings) {
                more.assign(std::min(keys.size() + t, filled + 1), 0.0);
                for (const Step& s : c.steps[t]) {
                    const std::size_t by = s.before < 0 ? more.size() : static_cast<std::size_t>(s.before);
                    for (std::size_t k = by; k < std::min(keys.size() + by, more.size()); ++k) more[k] += keys[k - by];
                }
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

    template <class T>
    struct Raw : std::allocator<T> {  // leaves what resize() adds as it is
        template <class U> struct rebind { using other = Raw<U>; };
        template <class U> void construct(U*) noexcept {}
        template <class U, class... A> void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
    };
    struct Key { std::uint64_t key, ways; };
    using Keys = std::vector<Key, Raw<Key>>;
    // The states before line t lie in a key as the digits of a number in each byte:
    // a crossing line's state times `scale`, below it those of the lines before.
    static int states(const Crossing& c, std::size_t t) { return t >= c.steps.size() || c.steps[t].empty() ? 1 : static_cast<int>(c.steps[t].size()); }
    struct Place { int byte = 0, scale = 1; };
    static std::vector<Place> places(const std::vector<Crossing>& crossings, std::size_t t) {  // one more: the end
        std::vector<Place> places;
        Place p;
        for (const Crossing& c : crossings) {
            const int n = states(c, t);
            if (p.scale * n > 256) p = Place{p.byte + 1, 1};
            places.push_back(p);
            p.scale *= n;
        }
        places.push_back(p);
        return places;
    }

    // What each state of a crossing line adds to a byte.
    struct alignas(64) Adds { unsigned char of[64]; };
    struct Cross { int states = 1; std::uint64_t cell = 0; Adds turn[2] = {}, may[2] = {}; };  // turn: with its cell EMPTY, and FULL; may: whether it may be
    // From byte `in` of a key to byte `out` of what is made of it, by the crossing
    // lines from `first` to before `end`. `cells`: the unknown cells of the line that
    // this turns on, with a map for each of their fillings.
    struct Way { int in = 0, out = 0; std::size_t first = 0, end = 0; std::uint64_t cells = 0; std::size_t maps = 0; };
    static Way& way(std::vector<Way>& ways, int in, int out, std::size_t c) {
        if (ways.empty() || ways.back().in != in || ways.back().out != out) ways.push_back(Way{in, out, c, c, 0, 0});
        ways.back().end = c + 1;
        return ways.back();
    }
    struct Turn { const Map* map; int in, out; };
    // Where the crossing lines of each byte of a key begin.
    static std::vector<std::size_t> begins(const std::vector<Place>& places) {
        std::vector<std::size_t> bytes{0};
        for (std::size_t c = 0; c + 1 < places.size(); ++c)
            if (places[c].byte == static_cast<int>(bytes.size())) bytes.push_back(c);
        bytes.push_back(places.size() - 1);
        return bytes;
    }
    // of(c): how many states line c has, and what they add.
    template <class Of>
    static void fill_map(Map& m, const std::vector<std::size_t>& bytes, const Way& w, const Of& of) {
        m = Map{};
        int size = 1;
        for (std::size_t c = bytes[static_cast<std::size_t>(w.in)]; c < bytes[static_cast<std::size_t>(w.in) + 1]; ++c) {
            const auto [n, adds] = of(c);
            const Map before = m;
            for (int s = 0; s < n; ++s) {
                const unsigned char add = c >= w.first && c < w.end ? adds->of[s] : 0;
                for (int k = 0; k < size; k += 64) {
#if defined(__AVX512VBMI__)
                    _mm512_storeu_si512(m.to + s * size + k, _mm512_add_epi8(_mm512_load_si512(before.to + k), _mm512_set1_epi8(static_cast<char>(add))));
#else
                    for (int i = 0; i < 64; ++i) m.to[s * size + k + i] = static_cast<unsigned char>(before.to[k + i] + add);
#endif
                }
            }
            size *= n;
        }
    }
    struct Layer {
        Line line;
        int cells = 0;
        std::uint64_t empty = 0, full = 0;  // its known cells
        std::vector<Cross> crossings;
        std::vector<std::size_t> bytes;     // where those of each byte of a key begin
        std::vector<Way> may[2], keys;      // may: which cells may be EMPTY, and FULL
        std::vector<Map> maps;              // of may
        std::vector<Map> turns;             // of keys, each made when it is asked for
        std::vector<char> made;
    };
    // What the lines taken from one end leave, and the way on from there.
    struct Side {
        std::vector<Crossing> crossings;
        Keys from;  // the keys before line `at`
        std::size_t at = 0;
        Layer next;
        double made = 0, work = 0;  // what that is thought to make, and to take
    };

    // The next line for the end on_ to take. as: see meet(), for the last one.
    void set_layer(const int* as) {
        Side& side = sides_[on_];
        const std::size_t t = side.at, count = side.crossings.size();
        Layer& y = side.next;
        y.line = along_[static_cast<std::size_t>(lines_[on_ == 0 ? t : lines_.size() - 1 - t])];
        y.cells = cells_;
        y.empty = ((1ULL << cells_) - 1) & ~y.line.full & ~y.line.open;
        y.full = y.line.full;
        y.crossings.resize(count);
        y.maps.clear();
        y.keys.clear();
        for (std::vector<Way>& may : y.may) may.clear();
        const std::vector<Place> from = places(side.crossings, t), to = places(side.crossings, t + 1);
        y.bytes = begins(from);
        for (std::size_t c = 0; c < count; ++c) {
            const Crossing& x = side.crossings[c];
            Cross& its = y.crossings[c];
            const bool open = (y.line.open >> x.cell & 1) != 0;
            its = Cross{states(x, t), std::uint64_t{open} << x.cell};
            for (std::size_t s = 0; s < x.steps[t].size(); ++s) {
                const Step& step = x.steps[t][s];
                const auto state = [&](int k) { return static_cast<unsigned char>((k < 0 ? 0 : as != nullptr ? as[64 * c + static_cast<std::size_t>(k)] : k) * to[c].scale); };
                // A cell beside a region's part is known, but not always alike to
                // both of its lines.
                its.turn[0].of[s] = state(open ? step.empty : std::max(step.empty, step.full));
                its.turn[1].of[s] = state(open ? step.full : std::max(step.empty, step.full));
                its.may[0].of[s] = static_cast<unsigned char>(open && step.empty >= 0 ? 1 << (x.cell & 7) : 0);
                its.may[1].of[s] = static_cast<unsigned char>(open && step.full >= 0 ? 1 << (x.cell & 7) : 0);
            }
            if (open)
                for (std::vector<Way>& may : y.may) way(may, from[c].byte, x.cell >> 3, c);
            if (states(x, t + 1) > 1) way(y.keys, from[c].byte, to[c].byte, c).cells |= its.cell;
        }
        for (int f = 0; f < 2; ++f)
            for (Way& w : y.may[f]) {
                w.maps = y.maps.size();
                y.maps.emplace_back();
                fill_map(y.maps.back(), y.bytes, w, [&](std::size_t c) { return std::pair(y.crossings[c].states, &y.crossings[c].may[f]); });
            }
        std::size_t turns = 0;
        for (Way& w : y.keys) {
            w.maps = turns;
            turns += std::size_t{1} << __builtin_popcountll(w.cells);
        }
        y.turns.reserve(turns);
        y.made.assign(turns, 0);
    }
    // Where every line taken is its own mirror image and the lines crossing them are
    // each other's, a key and its mirror image have as many ways there and on. So
    // the lesser of them stands for both, with the ways of the two together: half the
    // fillings on medium/38309.
    __attribute__((noinline)) void set_mirror(const std::vector<Crossing>& crossings, std::size_t t) {
        const std::vector<Place> at = places(crossings, t);
        const std::vector<std::size_t> bytes = begins(at);
        std::vector<Cross> its(crossings.size());
        std::vector<Way> ways;
        for (std::size_t c = 0; c < its.size(); ++c) {
            const Place& to = at[its.size() - 1 - c];
            its[c].states = states(crossings[c], t);
            for (int s = 0; s < its[c].states; ++s) its[c].turn[0].of[s] = static_cast<unsigned char>(s * to.scale);
            if (its[c].states > 1) way(ways, at[c].byte, to.byte, c);
        }
        mirror_maps_.assign(ways.size(), Map{});
        mirror_.clear();
        for (const Way& w : ways) {
            Map& m = mirror_maps_[mirror_.size()];
            fill_map(m, bytes, w, [&](std::size_t c) { return std::pair(its[c].states, &its[c].turn[0]); });
            mirror_.push_back(Turn{&m, w.in, w.out});
        }
    }
    // The mirror images of 64 keys.
    void mirror(const std::uint64_t* keys, std::uint64_t* images) const {
        Plane in[kPlanes], out[kPlanes];
        to_planes(keys, in);
        for (Plane& p : out) p = nothing();
        for (const Turn& t : mirror_) out[t.out] = both(out[t.out], look_up(*t.map, in[t.in]));
        from_planes(out, images);
    }
    __attribute__((noinline)) void fold(std::uint64_t* keys) const {
        std::uint64_t images[64];
        mirror(keys, images);
        for (int i = 0; i < 64; ++i) keys[i] = std::min(keys[i], images[i]);
    }
    // What the cells of w make of its byte where those in `full` are FULL.
    static const Map& turn(Layer& y, const Way& w, std::uint64_t full) {
        const std::size_t k = w.maps + _pext_u64(full, w.cells);
        Map& m = y.turns.data()[k];  // within what is reserved
        if (__builtin_expect(y.made[k] == 0, 0)) {
            y.made[k] = 1;
            fill_map(m, y.bytes, w, [&](std::size_t c) { return std::pair(y.crossings[c].states, &y.crossings[c].turn[(full & y.crossings[c].cell) != 0]); });
        }
        return m;
    }

    // Every filling of a line whose cells in `may` may be EMPTY and those in `full`
    // FULL, from the last block back to the first: goes_on(j, b, cells) once block j
    // lies from cell b on, with the FULL cells so far, and made(cells) for a whole
    // one.
    template <class On, class Made>
    static __attribute__((always_inline)) void each_filling(const Line& line, std::uint64_t may, std::uint64_t full, const On& goes_on, const Made& made) {
        const int blocks = static_cast<int>(line.len.size());
        const unsigned char* const len = line.len.data();
        if (blocks == 0) {
            if (~may == 0) made(std::uint64_t{0});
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
        std::uint64_t left[kMaxCells], cells[kMaxCells + 1];
        const auto behind = [](std::uint64_t must) { return ~0ULL << (63 - __builtin_clzll(must | 1)); };  // from the last of them on
        int j = blocks - 1;
        left[j] = ends[j] & behind(~may);
        cells[blocks] = 0;
        for (;;) {
            if (j == 0) {
                for (std::uint64_t m = left[0]; m != 0; m &= m - 1) {
                    const int e = __builtin_ctzll(m) + 1;
                    made(cells[1] | ((1ULL << e) - (1ULL << (e - len[0]))));
                }
                ++j;
            }
            while (j < blocks && left[j] == 0) ++j;
            if (j >= blocks) return;
            const int e = __builtin_ctzll(left[j]) + 1, b = e - len[j];
            left[j] &= left[j] - 1;
            cells[j] = cells[j + 1] | ((1ULL << e) - (1ULL << b));
            if (!goes_on(j, b, cells[j])) continue;
            --j;
            left[j] = ends[j] & ((1ULL << (b - 1)) - 1) & behind(~may & ((1ULL << b) - 1));
        }
    }

    // The next line of the end on_, and how many fillings that has, by those of a few
    // of its keys. By the number of keys alone hard/3867 takes 15% more instructions
    // and easy_medium/38583 29%. Not shipped: 64 and 200 keys, up to 9% more on
    // easy_medium/108, trivial/35648 and easy_small/30983.
    void look_ahead() {
        set_layer(nullptr);
        Side& side = sides_[on_];
        const Layer& y = side.next;
        static constexpr double kKeyFillings = 3;  // what a key takes beside them: at 1 level, at 8 +2.5% instructions on ten small puzzles
        static constexpr int kTried = 16;
        const std::size_t n = side.from.size(), keys = std::min<std::size_t>(kTried, n);
        std::uint64_t tried = 0;
        // Anywhere in the list: at equal steps, which meet keys that are alike,
        // easy_small/4774 takes 20% more instructions.
        for (std::size_t k = 0; k < keys; ++k) {
            const std::uint64_t key = side.from[static_cast<std::size_t>(static_cast<unsigned __int128>(mix(k + 1)) * n >> 64)].key;
            std::uint64_t cells[2] = {y.empty | ~0ULL << y.cells, y.full};
            for (int f = 0; f < 2; ++f)
                for (const Way& w : y.may[f]) cells[f] |= static_cast<std::uint64_t>(y.maps[w.maps].to[key >> (8 * w.in) & 255]) << (8 * w.out);
            each_filling(y.line, cells[0], cells[1], [](int, int, std::uint64_t) { return true; }, [&](std::uint64_t) { ++tried; });
        }
        side.made = static_cast<double>(tried) / static_cast<double>(std::max<std::size_t>(keys, 1)) * static_cast<double>(n);
        side.work = kKeyFillings * static_cast<double>(n) + side.made;
    }

    // Keys that leave a line's cells the same choices, its pattern, have the same
    // fillings, and a million keys have some 3000 patterns at most. So they are sorted
    // by them, and a pattern's fillings are made once for all its keys: by 2^17 keys at
    // a time insane/7785's largest region took 80% more instructions and cycles.
    struct Pattern { std::uint64_t may = 0, full = 0; std::uint32_t id = 0; };
    static constexpr std::uint64_t kMix = 0x9E3779B97F4A7C15ULL;
    static std::uint64_t mix(std::uint64_t key) { return key * kMix; }
    static std::uint64_t other_mix(std::uint64_t key) { return key * 0xC2B2AE3D27D4EB4FULL; }
    std::uint32_t pattern(std::uint64_t may, std::uint64_t full) {
        const Pattern* const index = index_.data();
        for (std::size_t i = mix(may ^ other_mix(full)) >> pattern_shift_;; i = (i + 1) & (~0ULL >> pattern_shift_)) {
            const Pattern& p = index[i];
            if (p.may == may && p.full == full) return p.id;
            if (p.may == 0) return new_pattern(may, full);
        }
    }
    void make_index(std::size_t n) {
        index_.assign(n, Pattern{});
        pattern_shift_ = 64 - __builtin_ctzll(n);
        for (const Pattern& p : patterns_) find_by(p);
    }
    void find_by(const Pattern& p) {
        std::size_t i = mix(p.may ^ other_mix(p.full)) >> pattern_shift_;
        while (index_[i].may != 0) i = (i + 1) & (index_.size() - 1);
        index_[i] = p;
    }
    __attribute__((noinline)) std::uint32_t new_pattern(std::uint64_t may, std::uint64_t full) {
        patterns_.push_back(Pattern{may, full, static_cast<std::uint32_t>(patterns_.size())});
        counts_.push_back(0);
        if (patterns_.size() * 2 > index_.size()) make_index(index_.size() * 4);
        else find_by(patterns_.back());
        return patterns_.back().id;
    }

    static constexpr std::size_t kSorted = 1 << 23, kBunch = 8;  // keys, for the memory they take, and 64 of them
    template <bool LAST>
    bool take(Layer& y, const Keys& from) {
        patterns_.clear();
        counts_.clear();
        make_index(256);
        const std::size_t room = std::min(kSorted, from.size()) + 64;
        ids_.resize(room);
        keys_of_.resize(room);
        ways_of_.resize(room);
        for (std::size_t at = 0; at < from.size(); at += kSorted) {
            const std::size_t n = std::min(kSorted, from.size() - at);
            std::fill(counts_.begin(), counts_.end(), 0);
            sort_out(y, &from[at], n);
            std::uint32_t end = 0;
            for (std::uint32_t& c : counts_) end += std::exchange(c, end);
            for (std::size_t k = 0; k < n; ++k) {
                const std::uint32_t to = counts_[ids_[k]]++;
                keys_of_[to] = from[at + k].key;
                ways_of_[to] = from[at + k].ways;
            }
            std::uint32_t k = 0;
            for (std::size_t p = 0; p < patterns_.size(); ++p)
                for (const std::uint32_t stop = counts_[p]; k < stop;) {
                    const std::uint32_t some = std::min<std::uint32_t>(64 * kBunch, stop - k);
                    if constexpr (LAST) join(y, patterns_[p], k, some);
                    else store(y, patterns_[p], k, some);
                    if (fillings_ > most_ || too_many_ || ((++groups_ & 15) == 0 && stopped_())) return false;
                    k += some;
                }
        }
        return true;
    }
    void sort_out(const Layer& y, const Key* from, std::size_t n) {
        for (std::size_t k = 0; k < n; k += 64) {
            std::uint64_t keys[64] = {}, cells[2][64];
            const std::size_t some = std::min<std::size_t>(64, n - k);
            for (std::size_t i = 0; i < some; ++i) keys[i] = from[k + i].key;
            Plane in[kPlanes];
            to_planes(keys, in);
            for (int f = 0; f < 2; ++f) {
                Plane out[kPlanes];
                for (Plane& p : out) p = nothing();
                for (const Way& w : y.may[f]) out[w.out] = both(out[w.out], look_up(y.maps[w.maps], in[w.in]));
                from_planes(out, cells[f]);
            }
            for (std::size_t i = 0; i < some; ++i) ++counts_[ids_[k + i] = pattern(cells[0][i] | y.empty | ~0ULL << y.cells, cells[1][i] | y.full)];
        }
    }
    void load(std::uint32_t at, std::uint32_t n) {
        for (std::uint32_t k = 0; k < n; k += 64) to_planes(&keys_of_[at + k], bunch_[k / 64]);
    }
    // The keys behind a filling, or with the part of one from byte `low` on, for the
    // 64 keys in `in`.
    int turns(Layer& y, std::uint64_t full, int low, Turn* to) {
        int n = 0;
        for (const Way& w : y.keys)
            if (w.out >= low) to[n++] = Turn{&turn(y, w, full), w.in, w.out};
        return n;
    }
    __attribute__((always_inline)) void behind(const Turn* t, int n, const Plane* in, std::uint64_t* keys) const {
        Plane out[kPlanes];
        for (Plane& p : out) p = nothing();
        for (int i = 0; i < n; ++i) out[t[i].out] = both(out[t[i].out], look_up(*t[i].map, in[t[i].in]));
        from_planes(out, keys);
    }

    static constexpr std::uint32_t kFew = 4;  // for which 64 at a time do not pay
    void store(Layer& y, const Pattern& p, std::uint32_t at, std::uint32_t n) {
        if (n > kFew) load(at, n);
        each_filling(y.line, p.may, p.full, [](int, int, std::uint64_t) { return true; }, [&](std::uint64_t full) {
            Turn t[2 * kPlanes];
            const int ways = turns(y, full, 0, t);
            fillings_ += n;
            for (std::uint32_t k = 0; k < n; k += 64) {
                std::uint64_t keys[64];
                if (n <= kFew) {
                    for (std::uint32_t i = 0; i < n; ++i) {
                        keys[i] = 0;
                        for (int w = 0; w < ways; ++w) keys[i] += static_cast<std::uint64_t>(t[w].map->to[keys_of_[at + i] >> (8 * t[w].in) & 255]) << (8 * t[w].out);
                    }
                } else {
                    behind(t, ways, bunch_[k / 64], keys);
                }
                if (mirrored_) fold(keys);
                put_in_parts(keys, &ways_of_[at + k], std::min<std::uint32_t>(64, n - k));
            }
        });
    }

    // The keys made are put into parts by a hash, each of which then fits in the
    // cache with its table. A part lies in blocks of kBlock, the first entry of each
    // naming where the block before ends.
    struct PartEnd { std::uint32_t end = 0, blocks = 0; };
    static constexpr std::size_t kBlock = 256, kPartSize = 4096, kMostKept = std::size_t{1} << 25, kMostMade = kMostKept / 2;
    void begin_parts(double made) {
        int bits = 1;
        while (bits < 10 && static_cast<double>(1 << bits) * kPartSize < made) ++bits;
        part_shift_ = 64 - bits;
        parts_.assign(std::size_t{1} << bits, PartEnd{});
        pool_.clear();
        room(pool_, static_cast<std::size_t>(std::min(made * 1.2, static_cast<double>(kMostKept))) + 2 * kBlock * parts_.size());
        used_ = kBlock;
    }
    // At least so many: far more where it has to grow, as what is not used costs
    // nothing and a move all its pages.
    static void room(Keys& keys, std::size_t n) {
        if (keys.capacity() < n) keys.reserve(std::max(n, 4 * keys.capacity()));
        keys.resize(std::max(n, keys.size()));
    }
    __attribute__((noinline)) void more_room(PartEnd& part) {
        room(pool_, used_ + kBlock);
        pool_[used_] = Key{part.end, 0};
        part.end = static_cast<std::uint32_t>(used_ + 1);
        ++part.blocks;
        used_ += kBlock;
    }
    template <bool LAST = false>
    void put_in_parts(const std::uint64_t* keys, const std::uint64_t* ways, std::size_t n) {
        if (used_ > (LAST ? kMostWaiting : kMostKept)) LAST ? meet_parts() : gather();
        std::uint64_t to[64];
        for (std::size_t i = 0; i < n; ++i) to[i] = (LAST ? keys[i] : other_mix(keys[i])) >> part_shift_;
        PartEnd* const parts = parts_.data();
        Key* pool = pool_.data();
        for (std::size_t i = 0; i < n; ++i) {
            PartEnd& part = parts[to[i]];
            if (__builtin_expect(part.end % kBlock == 0, 0)) {
                more_room(part);
                pool = pool_.data();
            }
            Key* const at = pool + part.end++;
            __builtin_prefetch(at + 4, 1);  // the part's next cache line
            *at = Key{keys[i], ways[i]};
        }
    }
    // Equal keys come together before the line's last ones are made.
    __attribute__((noinline)) void gather() {
        Keys keys;
        end_parts(keys);
        too_many_ = keys.size() > kMostMade;
        std::fill(parts_.begin(), parts_.end(), PartEnd{});
        used_ = kBlock;
        for (std::size_t k = 0; k < keys.size() && !too_many_; k += 64) {
            const std::size_t some = std::min<std::size_t>(64, keys.size() - k);
            std::uint64_t its[64], ways[64];
            for (std::size_t i = 0; i < some; ++i) {
                its[i] = keys[k + i].key;
                ways[i] = keys[k + i].ways;
            }
            put_in_parts(its, ways, some);
        }
    }
    // To its, which is counted from 1. room: for where each is there.
    template <class At>
    __attribute__((noinline)) std::uint32_t merge(const PartEnd& part, std::vector<At>& room, std::size_t slots, Key* its) {
        std::uint32_t over = 0;
        room.assign(slots, 0);
        At* const places = room.data();
        const Key* const pool = pool_.data();
        const int shift = 64 - __builtin_ctzll(slots);
        std::uint32_t keys = 0;
        for (std::size_t end = part.end; end != 0;) {
            const std::size_t block = (end - 1) / kBlock * kBlock, before = pool[block].key;
            // The blocks of a part lie far apart: this one is merged while the next arrives.
            if (before != 0)
                for (std::size_t k = 0; k < kBlock; k += 4) __builtin_prefetch(&pool[(before - 1) / kBlock * kBlock + k]);
            for (const Key *s = pool + block + 1, *const stop = pool + end; s != stop; ++s) {
                const std::uint64_t key = s->key;
                std::size_t i = mix(key) >> shift;
                // No branch on whether the key is new, which is hard to foresee: it is
                // laid behind the others first, and found there.
                const std::uint32_t next = keys + 1;
                its[next] = Key{key, 0};
                std::uint32_t at;
                for (;; i = (i + 1) & (slots - 1)) {
                    at = places[i];
                    // at = at == 0 ? next : at, and keys += at == 0
                    __asm__("cmpl $1, %0\n\tcmovcl %2, %0\n\tadcl $0, %1" : "+r"(at), "+r"(keys) : "r"(next) : "cc");
                    if (__builtin_expect(its[at].key == key, 1)) break;
                }
                __asm__("addq %2, %0\n\tadcl $0, %1" : "+m"(its[at].ways), "+r"(over) : "r"(s->ways) : "cc");
                places[i] = static_cast<At>(at);
            }
            end = before;
        }
        overflown_ |= over != 0;
        return keys;
    }
    void end_parts(Keys& to) {
        for (const PartEnd& part : parts_) {
            if (part.blocks == 0) continue;
            if (stopped_()) {
                too_many_ = true;  // for run() to end
                return;
            }
            const std::size_t n = part.blocks * (kBlock - 1);
            std::size_t slots = 64;
            while (slots < 3 * n) slots *= 2;
            const std::size_t before = to.size();
            room(to, before + n + 1);
            Key* const its = to.data() + before - 1;
            to.resize(before + (n < near ? merge(part, near_, slots, its) : merge(part, places_, slots, its)));
        }
        too_many_ |= to.size() > kMostMade;
    }

    // A key as it meets those of the other end. There a crossing line's state is a
    // place in its clue, and the same place from both ends goes together but for one
    // case: between two blocks the cell before may end one and the cell behind begin
    // the next, not both.
    // full: the cells FULL in the last line; of the other end's keys, those which may not be.
    struct Half { std::uint64_t key, full, ways; };
    using Halves = std::vector<Half, Raw<Half>>;
    // Those with one key are a group, and a filling goes with those of them whose cells it
    // leaves EMPTY. Their ways are summed up beforehand for each choice of the cells that
    // any of them has FULL, so that a filling reads one sum: a group has 8 keys on
    // medium/38309, and a scan of all that lay at a place read 12. Where that takes more
    // than most_sums words a key, which is rare, the group lies as it is, a pair of words
    // each. With 2 or 4 words that is common and hard to foresee: +15 to +40% cycles.
    struct Group {
        static constexpr std::uint32_t kList = 1U << 30, kOn = 1U << 31;
        std::uint64_t key;
        std::uint32_t cells, at;  // those cells; where the sums begin, with kList where it lies as it is, and kOn where a later place has a group of this one's
        // Whether that of `key` is to be looked for at a later place. One branch, as
        // whether a place is the key's own or free is hard to foresee.
        bool taken_from(std::uint64_t its) const {
            unsigned other = key != its;
            __asm__("" : "+r"(other));
            return __builtin_expect(other & static_cast<unsigned>(at != 0), 0);
        }
        bool lists() const { return (at & kList) != 0; }
        std::uint32_t begin() const { return at & (kList - 1); }
    };
    // A place for each first bits of a hash, a bit whether it has a group, and how many
    // those before have: the groups lie one behind the other, as a table with room between
    // them takes hard/3867 7% more cycles.
    struct Marks { std::uint64_t taken = 0, before = 0; };
    std::uint64_t hash(std::uint64_t key) const { return mix(_pext_u64(key, key_bits_) << free_); }

    // The other end's keys from some byte on, which the cells of the last line from
    // `cell` on make, a bit for each by its hash: what a filling has come to from
    // there on is looked up before the rest of it is made (hard/3867: a third of the
    // fillings are left).
    // There is one, for the last half of the bytes. Two leave 1% fewer fillings at most,
    // for 1 to 4% more instructions, and take 6% more cycles on insane/7785's largest
    // region; with none hard/3867's take 8% more instructions.
    struct Gate {
        int cell = -2, byte = 0, hash = 58;
        std::vector<std::uint64_t> bits;
        std::uint64_t place(std::uint64_t key) const { return mix(key >> (8 * byte)) >> hash; }
    };

    void join(Layer& y, const Pattern& p, std::uint32_t at, std::uint32_t n) {
        load(at, n);
        // Where nearly all have one, as on medium/38309, the look is a wait for nothing.
        const bool looks = !waits_ && (!stores_ || static_cast<double>(looked_) < few || passed_ < looked_ / 8 * 7);
        const std::uint64_t before = fillings_;
        const int blocks = static_cast<int>(y.line.len.size());
        std::uint64_t left[kMaxCells + 1][kBunch];  // of the keys, by the block that is placed
        bool asked[kMaxCells + 1];
        for (std::uint32_t k = 0; k < n; k += 64) left[blocks][k / 64] = n - k >= 64 ? ~0ULL : (1ULL << (n - k)) - 1;
        asked[blocks] = false;
        Turn t[2 * kPlanes];
        const auto passes = [&](int from, int to, int cell, std::uint64_t full) {  // cell: the filling is made from the one before it on
            asked[to] = cell <= gate_.cell + 1;
            if (asked[to] == asked[from]) {
                std::copy_n(left[from], kBunch, left[to]);
                return true;
            }
            const int ways = turns(y, full, gate_.byte, t);
            std::uint64_t any = 0;
            for (std::uint32_t b = 0; b * 64 < n; ++b) {
                std::uint64_t some = 0;
                if (left[from][b] != 0) {
                    std::uint64_t keys[64];
                    behind(t, ways, bunch_[b], keys);
                    for (std::uint64_t& k : keys) k = gate_.place(k);
                    for (std::uint64_t m = left[from][b]; m != 0; m &= m - 1) {
                        const int i = __builtin_ctzll(m);
                        some |= (gate_.bits[keys[i] >> 6] >> (keys[i] & 63) & 1) << i;
                    }
                }
                left[to][b] = some;
                any |= some;
            }
            return any != 0;
        };
        each_filling(y.line, p.may, p.full, [&](int j, int b, std::uint64_t full) { return passes(j + 1, j, b, full); }, [&](std::uint64_t full) {
            const int from = std::min(blocks, 1);
            if (!passes(from, 0, 0, full)) return;
            const int ways = turns(y, full, 0, t);
            const std::uint64_t cells = _pext_u64(full, full_bits_);
            for (std::uint32_t b = 0; b * 64 < n; ++b) {
                if (left[0][b] == 0) continue;
                std::uint64_t keys[64];
                behind(t, ways, bunch_[b], keys);
                // Most places have no key (63 to 82% on insane/7785), and no branch tells
                // which, as that is hard to foresee. Asked for one or two such groups of keys
                // ahead, the bits take insane/7785 2% fewer cycles and hard/3867 up to 2% more.
                alignas(64) std::uint64_t hashes[64 + 8], its_ways[64 + 8];
                unsigned some = 0;
                fillings_ += static_cast<unsigned>(__builtin_popcountll(left[0][b]));
                if (!looks) some = packer_(left[0][b], keys, &ways_of_[at + 64 * b], stores_ ? cells : 0, hashes, its_ways);
                for (std::uint64_t m = looks ? left[0][b] : 0; m != 0; m &= m - 1) {
                    const std::uint32_t i = static_cast<std::uint32_t>(__builtin_ctzll(m));
                    const std::uint64_t h = hashes[some] = hash(keys[i]), first = h >> shift_;
                    its_ways[some] = ways_of_[at + 64 * b + i];
                    some += marks_[first >> 6].taken >> (first & 63) & 1;
                }
                passed_ += some;
                if (stores_) {
                    if (looks) for (unsigned k = 0; k < some; ++k) hashes[k] |= cells;
                    put_in_parts<true>(hashes, its_ways, some);
                    continue;
                }
                meet_now(some, hashes, cells, its_ways);
            }
        });
        looked_ += fillings_ - before;
    }
    // What the last line's fillings come to is kept in parts as well, by the first bits
    // of its hash, with the cells in those that are free: a part meets only the groups of
    // a part, which then lie in the cache. With 2^22 at a time medium/38309's count takes
    // 8% more cycles, with 2^23 2%. Where the other end has many keys for them they are
    // made first, and of those keys only the ones that they ask for are laid out: on
    // small puzzles 2400 fillings meet 85000 keys.
    // Not shipped: lines cut in two to four pieces, at which equal keys come together
    // (medium/38309 a fifth fewer fillings of pieces than of lines at best, before
    // what the cuts cost).
    static constexpr std::size_t kMostWaiting = std::size_t{1} << 24;
    // Those of the other end's keys that share a place with a filling in the parts.
    Halves those_asked() {
        int shift = 60;
        while (shift > 32 && used_ >> (60 - shift) != 0) --shift;
        std::vector<std::uint64_t> asked((1ULL << (64 - shift)) / 64);
        for (const PartEnd& part : parts_)
            for (std::size_t end = part.end; end != 0;) {
                const std::size_t block = (end - 1) / kBlock * kBlock;
                for (std::size_t k = block + 1; k < end; ++k) asked[pool_[k].key >> shift >> 6] |= 1ULL << (pool_[k].key >> shift & 63);
                end = pool_[block].key;
            }
        return halves([&](std::uint64_t key) { return asked[key >> shift >> 6] >> (key >> shift & 63) & 1; });
    }
    __attribute__((noinline)) void meet_parts() {
        const std::uint64_t cells = (1ULL << free_) - 1;
        const Key* const pool = pool_.data();
        if (waits_) group(those_asked());
        for (PartEnd& part : parts_) {
            for (std::size_t end = part.end; end != 0;) {
                const std::size_t block = (end - 1) / kBlock * kBlock, before = pool[block].key;
                if (before != 0)  // see merge()
                    for (std::size_t k = 0; k < kBlock; k += 4) __builtin_prefetch(&pool[(before - 1) / kBlock * kBlock + k]);
                for (const Key *its = pool + block + 1, *const stop = pool + end; its < stop; its += 64)
                    add_ways(static_cast<unsigned>(std::min<std::ptrdiff_t>(64, stop - its)), [&](unsigned k) { return its[k].key & ~cells; }, [&](unsigned k) { return its[k].key & cells; }, [&](unsigned k) { return its[k].ways; });
                end = before;
            }
            part = PartEnd{};
        }
        used_ = kBlock;
    }
    __attribute__((noinline)) void meet_now(unsigned n, const std::uint64_t* keys, std::uint64_t cells, const std::uint64_t* ways) {
        add_ways(n, [&](unsigned k) { return keys[k]; }, [&](unsigned) { return cells; }, [&](unsigned k) { return ways[k]; });
    }
    // The group at a place, or where that has none the one before it, which has another key.
    std::uint32_t group_at(std::uint64_t place) const {
        const Marks& m = marks_[place >> 6];
        return static_cast<std::uint32_t>(m.before) + static_cast<std::uint32_t>(__builtin_popcountll(m.taken << (~place & 63)));
    }
    __attribute__((noinline)) const Group& later(std::uint64_t key) const {
        for (std::uint64_t place = key >> shift_;;) {
            place = (place & ~most_on_) | ((place + 1) & most_on_);
            const Group& g = heads_[group_at(place)];
            if (g.key == key || (g.at & Group::kOn) == 0) return g;
        }
    }
    // For n fillings at most 64: what each makes, the cells it has FULL and its ways.
    template <class K, class F, class N>
    __attribute__((always_inline)) void add_ways(unsigned n, const K& key, const F& full, const N& ways) {
        const Group* its_group[64];
        std::uint64_t asked[64];  // where its sum is
        const Group* const heads = heads_.data();
        const std::uint64_t* const sums = sums_.data();
        unsigned __int128 all = 0;
        for (unsigned k = 0; k < n; ++k) __builtin_prefetch(its_group[k] = heads + group_at(key(k) >> shift_));
        for (unsigned k = 0; k < n; ++k) {
            const Group* g = its_group[k];
            std::uint32_t other = g->key != key(k);
            __asm__("" : "+r"(other));
            if (__builtin_expect(g->at & (2 * other + 1) * Group::kList, 0)) {
                if (other && (g->at & Group::kOn) != 0) g = &later(key(k));
                other = g->key != key(k);
                if (!other && g->lists()) {
                    const std::uint64_t* const list = sums + g->begin();
                    std::uint64_t those = 0;
                    for (std::uint64_t i = 1; i <= list[0]; ++i) those += (list[2 * i - 1] & full(k)) == 0 ? list[2 * i] : 0;
                    overflown_ |= __builtin_add_overflow(all, static_cast<unsigned __int128>(those) * ways(k), &all);
                    asked[k] = 0;
                    continue;
                }
            }
            asked[k] = (g->begin() + _pext_u64(~full(k), g->cells)) & (static_cast<std::uint64_t>(other) - 1);
            __builtin_prefetch(sums + asked[k]);
        }
        for (unsigned k = 0; k < n; ++k) overflown_ |= __builtin_add_overflow(all, static_cast<unsigned __int128>(sums[asked[k]]) * ways(k), &all);
        overflown_ |= __builtin_add_overflow(ways_, all, &ways_);
    }

    __attribute__((noinline)) void group(Halves halves) {
        for (Half& h : halves) h.key = hash(h.key);
        std::vector<std::uint32_t> ends{static_cast<std::uint32_t>(halves.size())};
        if (halves.size() > near) {  // by their first bits, so that what is written next lies close together
            Halves sorted(halves.size());
            std::vector<std::uint32_t> begin(1025);
            for (const Half& h : halves) ++begin[(h.key >> 54) + 1];
            for (int p = 0; p < 1024; ++p) begin[p + 1] += begin[p];
            for (const Half& h : halves) sorted[begin[h.key >> 54]++] = h;
            halves.swap(sorted);
            ends.assign(begin.begin(), begin.end() - 1);
        }
        const auto places = [&] { return std::size_t{1} << (64 - shift_); };
        const int least = ends.size() == 1 ? 62 : 47;  // for 64 places or more to each of those
        shift_ = least;
        while (halves.size() >> (63 - shift_) != 0) --shift_;
        marks_.assign(places() / 64 + 1, Marks{});
        for (const Half& h : halves) marks_[h.key >> shift_ >> 6].taken |= 1ULL << (h.key >> shift_ & 63);
        std::size_t used = 0;
        for (const Marks& m : marks_) used += static_cast<unsigned>(__builtin_popcountll(m.taken));
        while (places() > 8 * used && shift_ < least) ++shift_;
        for (;; --shift_) {
            marks_.assign(places() / 64 + 1, Marks{});
            if (group_by(halves, ends)) return;
        }
    }
    bool group_by(const Halves& halves, const std::vector<std::uint32_t>& ends) {
        const bool wide = __builtin_popcountll(full_bits_) > 31;
        const std::size_t places = (std::size_t{1} << (64 - shift_)) / ends.size();
        most_on_ = places - 1;
        heads_.assign(1, Group{0, 0, 0});  // for keys of no group, as is the first word
        sums_.assign(1, 0);
        std::vector<Group> all(places);
        std::vector<std::uint32_t> of;  // where each one's group is
        std::size_t k = 0, first = 0;
        for (const std::size_t end : ends) {  // what is near each other at once, as it stays in the cache
            const Half* const its = halves.data() + k;
            const std::size_t n = end - k;
            k = end;
            if (of.size() < n) of.resize(n);
            std::memset(all.data(), 0, places * sizeof(Group));
            Marks* const marks = &marks_[first >> 6];
            std::size_t found = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const Half& h = its[i];
                std::size_t at = h.key >> shift_ & most_on_;
                while (all[at].taken_from(h.key)) {
                    all[at].at |= Group::kOn;
                    at = (at + 1) & most_on_;
                }
                Group& g = all[at];
                found += g.at == 0;
                if (found > places / 4 * 3) return false;
                g.key = h.key;
                g.cells |= static_cast<std::uint32_t>(_pext_u64(h.full, full_bits_));
                ++g.at;
                marks[at >> 6].taken |= 1ULL << (at & 63);
                of[i] = static_cast<std::uint32_t>(at);
            }
            const std::size_t before = sums_.size();
            std::size_t room = before;
            for (std::size_t w = 0; w < (places + 63) / 64; ++w) {
                marks[w].before = heads_.size() - 1;
                for (std::uint64_t m = marks[w].taken; m != 0; m &= m - 1) {
                    Group& g = all[64 * w + static_cast<unsigned>(__builtin_ctzll(m))];
                    const std::uint32_t keys = g.begin();
                    const std::uint64_t sums = 1ULL << __builtin_popcount(g.cells);
                    const bool lists = wide || sums > most_sums * keys + 4;
                    const Group to{g.key, g.cells, static_cast<std::uint32_t>(room) | (lists ? std::uint32_t{Group::kList} : 0) | (g.at & Group::kOn)};
                    room += lists ? 2 * keys + 1 : sums;
                    g = to;
                    heads_.push_back(to);
                }
            }
            if (sums_.capacity() < room) sums_.reserve(std::max(room, static_cast<std::size_t>(1.1 * static_cast<double>(room) * static_cast<double>(halves.size()) / static_cast<double>(end))));
            sums_.resize(room);
            std::fill(sums_.begin() + static_cast<std::ptrdiff_t>(before), sums_.end(), 0);
            for (std::size_t i = 0; i < n; ++i) {
                const Half& h = its[i];
                const Group& g = all[of[i]];
                std::uint64_t* const sums = &sums_[g.begin()];
                const std::uint64_t cells = _pext_u64(h.full, full_bits_);
                if (__builtin_expect(g.lists(), 0)) {
                    const std::uint64_t at = ++sums[0];
                    sums[2 * at - 1] = cells;
                    sums[2 * at] = h.ways;
                } else {
                    sums[_pext_u64(cells, g.cells)] += h.ways;
                }
            }
            for (std::size_t h = marks[0].before + 1; h < heads_.size(); ++h)
                if (!heads_[h].lists()) sum_up(&sums_[heads_[h].begin()], std::size_t{1} << __builtin_popcount(heads_[h].cells));
            first += places;
        }
        return true;
    }
    // Each of n, a power of two, gets those added whose places have some of its bits alone.
    static void sum_up(std::uint64_t* its, std::size_t n) {
        if (n < 8) {
            for (std::size_t bit = 1; bit < n; bit *= 2)
                for (std::size_t i = bit; i < n; i = (i + 1) | bit) its[i] += its[i ^ bit];
            return;
        }
        for (std::uint64_t* s = its; s != its + n; s += 8) {
            s[1] += s[0]; s[3] += s[2]; s[5] += s[4]; s[7] += s[6];
            s[2] += s[0]; s[3] += s[1]; s[6] += s[4]; s[7] += s[5];
            for (int i = 0; i < 4; ++i) s[4 + i] += s[i];
        }
        for (std::size_t bit = 8; bit < n; bit *= 2)
            for (std::size_t i = 0; i < n; i += 2 * bit)
                for (std::size_t j = i; j < i + bit; j += 8)
                    for (std::size_t w = j; w < j + 8; ++w) its[w + bit] += its[w];
    }

    // Every key that those of a side stand for, with its own ways.
    __attribute__((noinline)) void unfold(Side& side) {
        set_mirror(side.crossings, side.at);
        const std::size_t n = side.from.size();
        side.from.reserve(2 * n);
        for (std::size_t k = 0; k < n; k += 64) {
            const std::size_t some = std::min<std::size_t>(64, n - k);
            std::uint64_t keys[64] = {}, images[64];
            for (std::size_t i = 0; i < some; ++i) keys[i] = side.from[k + i].key;
            mirror(keys, images);
            for (std::size_t i = 0; i < some; ++i) {
                if (images[i] == keys[i]) continue;
                side.from[k + i].ways /= 2;
                side.from.push_back(Key{images[i], side.from[k + i].ways});
            }
        }
    }

    // The other end's keys of whose hash asked(hash) is 1.
    template <class Asked>
    Halves halves(const Asked& asked) {
        const Keys& from = sides_[1 - on_].from;
        Halves halves(from.size());
        std::size_t n = 0;
        std::uint64_t all = 0;  // that one sum can hold
        for (std::size_t k = 0; k < from.size(); k += 64) {
            const std::size_t some = std::min<std::size_t>(64, from.size() - k);
            std::uint64_t keys[64] = {}, cells[64], those = 0;
            for (std::size_t i = 0; i < some; ++i) keys[i] = from[k + i].key;
            Plane in[kPlanes];
            to_planes(keys, in);
            behind(half_[0].data(), static_cast<int>(half_[0].size()), in, keys);
            for (std::size_t i = 0; i < some; ++i) those |= static_cast<std::uint64_t>(asked(hash(keys[i]))) << i;
            if (those == 0) continue;
            behind(half_[1].data(), static_cast<int>(half_[1].size()), in, cells);
            for (; those != 0; those &= those - 1) {
                const int i = __builtin_ctzll(those);
                const std::uint64_t ways = from[k + static_cast<std::size_t>(i)].ways;
                halves[n++] = Half{keys[i], cells[i], ways};
                overflown_ |= __builtin_add_overflow(all, ways, &all);
            }
        }
        halves.resize(n);
        return halves;
    }
    // Makes the other end's keys ready for the last line, which the end on_ takes:
    // what its states are in a Half, 64 to a crossing line.
    std::vector<int> meet(double made) {
        const Side& side = sides_[on_];
        Side& other = sides_[1 - on_];
        if (mirrored_) unfold(other);
        const std::size_t n = lines_.size(), count = side.crossings.size();
        std::vector<int> as(64 * count);
        std::vector<Way> ways[2];  // from a key of the other end to a Half's key, and its cells
        std::vector<Cross> crossings(count);  // turn: what each state adds to those
        const std::vector<Place> to = places(side.crossings, side.at + 1), from = places(other.crossings, other.at);
        for (std::size_t c = 0; c < count; ++c) {
            crossings[c].states = states(other.crossings[c], other.at);
            way(ways[0], from[c].byte, to[c].byte, c);
            way(ways[1], from[c].byte, side.crossings[c].cell >> 3, c);
            const Steps &ahead = side.crossings[c].steps, &back = other.crossings[c].steps;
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
                as[64 * c + s] = static_cast<int>(p);
            }
            for (std::size_t s = 0; s < with.size(); ++s) {
                const int p = as[64 * c + s];
                for (std::uint64_t m = sets[static_cast<std::size_t>(p)]; m != 0; m &= m - 1) {
                    const int o = __builtin_ctzll(m);
                    crossings[c].turn[0].of[o] = static_cast<unsigned char>(p * to[c].scale);
                    if ((with[s] & m & -m) == 0) crossings[c].turn[1].of[o] = static_cast<unsigned char>(1 << (side.crossings[c].cell & 7));
                }
            }
        }
        half_maps_.reserve(ways[0].size() + ways[1].size());
        for (int f = 0; f < 2; ++f)
            for (const Way& w : ways[f]) {
                half_maps_.emplace_back();
                fill_map(half_maps_.back(), begins(from), w, [&](std::size_t c) { return std::pair(crossings[c].states, &crossings[c].turn[f]); });
                half_[f].push_back(Turn{&half_maps_.back(), w.in, w.out});
            }
        for (std::size_t c = 0; c < count; ++c) {
            key_bits_ |= (~0ULL >> __builtin_clzll(static_cast<std::uint64_t>(to[c].scale * states(side.crossings[c], side.at + 1) - 1) | 1)) << (8 * to[c].byte);
            for (const unsigned char cell : crossings[c].turn[1].of) full_bits_ |= static_cast<std::uint64_t>(cell) << (side.crossings[c].cell & ~7);
        }
        free_ = std::min(63, 64 - __builtin_popcountll(key_bits_));
        packer_ = Packer(key_bits_, free_, kMix);
        const bool packs = __builtin_popcountll(full_bits_) <= free_;  // the cells behind a hash
        waits_ = packs && made < wait_below * static_cast<double>(other.from.size());
        stores_ = waits_ || (packs && made >= few);
        if (!waits_) lay_out(side, other, to);
        if (stores_) begin_parts(std::min(made, static_cast<double>(kMostWaiting)));  // in the memory that this has left
        return as;
    }
    // The other end's keys, all of them, and the gate to them.
    void lay_out(const Side& side, Side& other, const std::vector<Place>& to) {
        const std::size_t count = side.crossings.size();
        Halves halves = this->halves([](std::uint64_t) { return 1; });
        other.from = Keys();
        const int bytes = to.back().byte + 1;
        const int byte = (bytes + 1) / 2;
        std::size_t first = 0;  // of the crossing lines that the gate is for
        while (first < count && to[first].byte < byte) ++first;
        if (byte < bytes && first < count) {
            gate_ = Gate{side.crossings[first].cell, byte, 58, {}};
            // Eight times the keys in bits take 10% more cycles on insane/7785's large regions.
            while (1ULL << (64 - gate_.hash) < 4 * halves.size() && 64 - gate_.hash < 8 * (bytes - byte)) --gate_.hash;
            gate_.bits.resize(1ULL << (58 - gate_.hash));
            for (const Half& h : halves) gate_.bits[gate_.place(h.key) >> 6] |= 1ULL << (gate_.place(h.key) & 63);
        }
        group(std::move(halves));
    }

    std::vector<Line> along_, cross_;
    int cells_;
    std::vector<int> lines_;  // those with unknown cells
    Side sides_[2];  // from the first line, and from the last
    double bound_ = 0;
    std::vector<Map> mirror_maps_;
    std::vector<Turn> mirror_;  // from a key to its mirror image, behind the line that is taken
    bool mirrored_ = false;     // whether the region is
    // How many lines are the same from both ends, where those crossing them are their own
    // mirror images: one end's keys are then the other's too.
    std::size_t alike_ = 0;
    bool fits_ = true, overflown_ = false, too_many_ = false, goes_on_ = false;
    int on_ = 0;  // the end that takes a line
    bool (*stopped_)() = nullptr;
    unsigned groups_ = 0;  // of keys taken
    std::uint64_t fillings_ = 0, keys_ = 0, most_ = 0;
    std::vector<Pattern> patterns_, index_;  // of the line that is taken, and where to find them
    int pattern_shift_ = 0;
    std::vector<std::uint32_t> counts_;
    std::vector<std::uint32_t, Raw<std::uint32_t>> ids_;
    std::vector<std::uint64_t, Raw<std::uint64_t>> keys_of_, ways_of_;  // by pattern
    Plane bunch_[kBunch][kPlanes];
    Keys pool_;  // the keys made
    std::vector<PartEnd> parts_;
    std::size_t used_ = 0;
    int part_shift_ = 0;
    std::vector<std::uint32_t> places_;  // where a part's keys are
    std::vector<std::uint16_t> near_;    // the same for one of fewer than 2^16
    bool stores_ = false, waits_ = false;  // see meet_parts(); waits_: the other end's keys, for the fillings
    std::vector<Map> half_maps_;
    std::vector<Turn> half_[2];  // from a key of the other end to a Half's key, and its cells
    std::uint64_t looked_ = 0, passed_ = 0;  // the last line's fillings, and those whose place has a key
    std::vector<Group> heads_;  // of the other end's keys
    std::vector<std::uint64_t, Raw<std::uint64_t>> sums_;
    std::uint64_t key_bits_ = 0, full_bits_ = 0;  // those that they have
    int free_ = 0;
    Packer packer_;  // hash() of many
    std::vector<Marks> marks_;  // by the first bits of a key's hash
    std::uint64_t most_on_ = 0;  // the bits of a place that a later one may differ in
    int shift_ = 0;
    Gate gate_;
    unsigned __int128 ways_ = 0;
};
