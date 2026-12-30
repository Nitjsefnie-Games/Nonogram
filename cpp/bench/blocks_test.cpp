// BlockSpec against every filling of short random lines: the cells it settles,
// and a language hash that is the same exactly when the choices left are.
#include "../blocks.hpp"

#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <utility>

int main() {
    std::mt19937_64 rng(5);
    std::map<std::set<std::uint64_t>, std::pair<std::uint64_t, std::uint64_t>> hash_of;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::set<std::uint64_t>> choices_of;
    for (int it = 0; it < 60000; ++it) {
        const int n = 1 + static_cast<int>(rng() % 11);
        const std::uint64_t all = (1ULL << n) - 1;
        // The clue of a random line, and that line partly known.
        const std::uint64_t line = rng() & (rng() % 3 ? all : rng() | rng()) & all;
        auto clue_of = [&](std::uint64_t x) {
            std::vector<int> clue;
            for (int p = 0; p < n; ++p)
                if ((x >> p) & 1) { if (p == 0 || !((x >> (p - 1)) & 1)) clue.push_back(0); ++clue.back(); }
            return clue;
        };
        const std::vector<int> clue = clue_of(line);
        const std::uint64_t unknown = (rng() | (rng() % 2 ? rng() : 0)) & all;
        const std::uint64_t known_full = (rng() % 8 ? line : rng()) & all & ~unknown;
        std::set<std::uint64_t> fillings;
        std::uint64_t can_full = 0, can_empty = 0;
        for (std::uint64_t x = 0; x <= all; ++x) {
            if ((x & ~unknown) != known_full || clue_of(x) != clue) continue;
            fillings.insert(x);
            can_full |= x;
            can_empty |= all & ~x;
        }
        const BlockSpec spec(clue);
        std::uint64_t full = 0, empty = 0, starts[BlockSpec::kMaxBlocks];
        const bool fits = spec.solve(n, unknown | known_full, all & ~known_full, full, empty, starts);
        if (fits != !fillings.empty() || (fits && (full != can_full || empty != can_empty))) {
            std::printf("line %d: solve differs\n", it);
            return 1;
        }
        const std::uint64_t open = unknown & full & empty;
        if (!fits || open == 0) continue;
        std::set<std::uint64_t> choices;
        for (const std::uint64_t x : fillings) choices.insert(x & open);
        const __m128i v = spec.language(open, known_full, starts);
        const std::pair<std::uint64_t, std::uint64_t> h(_mm_extract_epi64(v, 0), _mm_extract_epi64(v, 1));
        if (hash_of.emplace(choices, h).first->second != h || choices_of.emplace(h, choices).first->second != choices) {
            std::printf("line %d: hash differs\n", it);
            return 1;
        }
    }
    std::printf("%zu languages\n", hash_of.size());
    return hash_of.size() > 1000 ? 0 : 1;
}
