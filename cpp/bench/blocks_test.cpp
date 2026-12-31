// BlockSpec against every filling of random lines with few unknown cells: the
// cells it settles, and a language hash that is the same exactly when the
// choices left are. The cells come in two groups with known EMPTY cells before,
// between and behind them, so that both widths and the cut to the open part of
// a long line are met.
#include "../blocks.hpp"

#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <utility>

using Set = std::set<std::uint64_t>;
using Hash = std::pair<std::uint64_t, std::uint64_t>;

// A line's n cells: the first `split` from cell `at` on, the rest `gap` behind them.
struct Line {
    int n, split, at, gap;
    std::uint64_t unknown = 0, known_full = 0, full = 0, empty = 0;
    Set fillings{};

    template <int W>
    Cells<W> placed(std::uint64_t x) const {
        Cells<W> c;
        for (int p = 0; p < n; ++p) if ((x >> p) & 1) c.add(at + p + (p < split ? 0 : gap));
        return c;
    }
    std::vector<int> clue(std::uint64_t x) const {
        std::vector<int> c;
        for (int p = 0; p < n; ++p) {
            if (!((x >> p) & 1)) continue;
            if (p == 0 || !((x >> (p - 1)) & 1) || (p == split && gap > 0)) c.push_back(0);
            ++c.back();
        }
        return c;
    }
};

template <int W>
const char* check(const BlockSpec& spec, const Line& l, int total) {
    static std::map<std::pair<std::uint64_t, Set>, Hash> hash_of[128];  // by the gap, the open cells and their choices
    static std::map<std::pair<std::uint64_t, Hash>, Set> choices_of[128];
    BlockSpec::Left<W> left;
    BlockSpec::Later later;
    if (spec.solve<true>(total, l.placed<W>(l.unknown), l.placed<W>(l.known_full), left, &later) == l.fillings.empty()) return "fits";
    if (l.fillings.empty()) return nullptr;
    const std::uint64_t open = l.unknown & l.full & l.empty;
    if ((left.full ^ l.placed<W>(l.unknown & l.full)).any() || (left.open ^ l.placed<W>(open)).any()) return "cells";
    if (open == 0) return nullptr;
    Set choices;
    for (const std::uint64_t x : l.fillings) choices.insert(x & open);
    const __m128i lang = later.language();
    const Hash h(_mm_extract_epi64(lang, 0), _mm_extract_epi64(lang, 1));
    const std::uint64_t cells = open << 6 | static_cast<std::uint64_t>(l.split);
    return hash_of[l.gap].emplace(std::pair(cells, choices), h).first->second != h
        || choices_of[l.gap].emplace(std::pair(cells, h), choices).first->second != choices ? "hash" : nullptr;
}

int main() {
    std::mt19937_64 rng(5);
    auto below = [&](int n) { return static_cast<int>(rng() % static_cast<std::uint64_t>(n)); };
    for (int it = 0; it < 100000; ++it) {
        const bool wide = it % 2 != 0;
        Line l{1 + below(11), 0, 0, 0};
        l.split = below(l.n + 1);
        l.gap = rng() % 2 ? 0 : wide ? 40 + 10 * below(4) : 2;
        const int room = (wide ? 126 : 62) - l.n - l.gap;
        l.at = below(3) ? below(room + 1) : 0;
        const int total = l.at + l.n + l.gap + (below(3) ? below(room - l.at + 1) : 0);
        const std::uint64_t all = (1ULL << l.n) - 1;
        // The clue of a random line, and that line partly known.
        const std::uint64_t line = rng() & (rng() % 3 ? all : rng() | rng()) & all;
        const std::vector<int> clue = l.clue(line);
        l.unknown = (rng() | (rng() % 2 ? rng() : 0)) & all;
        l.known_full = (rng() % 8 ? line : rng()) & all & ~l.unknown;
        for (std::uint64_t x = 0; x <= all; ++x) {
            if ((x & ~l.unknown) != l.known_full || l.clue(x) != clue) continue;
            l.fillings.insert(x);
            l.full |= x;
            l.empty |= all & ~x;
        }
        const std::unique_ptr<BlockSpec::Eight[]> lengths(new BlockSpec::Eight[BlockSpec::room(clue)]());
        const BlockSpec spec(clue, lengths.get());
        if (const char* wrong = wide ? check<2>(spec, l, total) : check<1>(spec, l, total)) {
            std::printf("line %d: %s differ\n", it, wrong);
            return 1;
        }
    }
    return 0;
}
