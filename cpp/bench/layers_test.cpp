// LayerCount against trying every filling: random boards of up to 4 by 5, cells
// known here and there, by rows and by columns, in one go and in many. Then boards
// too large for that, whose tables of keys grow: by rows against by columns, with
// parts that are taken for large ones, and stopped on the way.
#include "../layers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

namespace {

using Lines = std::vector<LayerCount::Line>;

std::vector<unsigned char> clue_of(std::uint64_t cells) {
    std::vector<unsigned char> clue;
    for (int p = 0; cells >> p != 0; ++p) {
        if ((cells >> p & 1) == 0) continue;
        if (p == 0 || (cells >> (p - 1) & 1) == 0) clue.push_back(0);
        ++clue.back();
    }
    return clue;
}

std::uint64_t column(std::uint64_t board, int c, int height, int width) {
    std::uint64_t cells = 0;
    for (int r = 0; r < height; ++r) cells |= (board >> (r * width + c) & 1) << r;
    return cells;
}

}  // namespace

int main() {
    std::mt19937_64 random(1);
    int living = 0;
    for (int round = 0; round < 800; ++round) {
        const int height = 1 + static_cast<int>(random() % 4), width = 1 + static_cast<int>(random() % 5), n = height * width;
        const std::uint64_t all = (1ULL << n) - 1, board = random() & (round % 2 == 0 ? random() : all) & all, known = random() & random() & random() & all;
        std::vector<std::vector<unsigned char>> clues;
        for (int r = 0; r < height; ++r) clues.push_back(clue_of(board >> (r * width) & ((1ULL << width) - 1)));
        for (int c = 0; c < width; ++c) clues.push_back(clue_of(column(board, c, height, width)));
        std::uint64_t want = 0;
        for (std::uint64_t rest = all & ~known, some = rest;; some = (some - 1) & rest) {
            const std::uint64_t other = some | (board & known);
            bool fits = true;
            for (int r = 0; r < height && fits; ++r) fits = clue_of(other >> (r * width) & ((1ULL << width) - 1)) == clues[static_cast<std::size_t>(r)];
            for (int c = 0; c < width && fits; ++c) fits = clue_of(column(other, c, height, width)) == clues[static_cast<std::size_t>(height + c)];
            want += fits;
            if (some == 0) break;
        }
        Lines lines[2];
        for (std::size_t i = 0; i < clues.size(); ++i) {
            const bool row = static_cast<int>(i) < height;
            const int at = static_cast<int>(i) - (row ? 0 : height);
            const auto cells = [&](std::uint64_t of) { return row ? of >> (at * width) & ((1ULL << width) - 1) : column(of, at, height, width); };
            lines[row ? 0 : 1].push_back(LayerCount::Line{clues[i], cells(all & ~known), cells(board & known)});
        }
        for (int dir = 0; dir < 2; ++dir) {
            LayerCount layers(lines[dir], lines[1 - dir], 1e9);
            const bool whole = layers.run(~0ULL);
            unsigned __int128 got = 0;
            if (!whole || !layers.count(got) || got != want || layers.bound() < static_cast<double>(layers.keys())) {
                std::printf("round %d, %d by %d, direction %d: %llu instead of %llu, bound %g\n", round, height, width, dir, static_cast<unsigned long long>(got), static_cast<unsigned long long>(want), layers.bound());
                return 1;
            }
        }
        living += want > 1;
    }
    std::printf("%d boards with several fillings\n", living);
    std::uint64_t keys = 0;
    for (int round = 0; round < 10; ++round) {
        constexpr int kSize = 16;
        Lines lines[2];
        std::uint64_t rows[kSize];
        for (std::uint64_t& r : rows) r = random() & ((1ULL << kSize) - 1);
        for (int i = 0; i < kSize; ++i) {
            std::uint64_t column = 0;
            for (int r = 0; r < kSize; ++r) column |= (rows[r] >> i & 1) << r;
            lines[0].push_back(LayerCount::Line{clue_of(rows[i]), (1ULL << kSize) - 1, 0});
            lines[1].push_back(LayerCount::Line{clue_of(column), (1ULL << kSize) - 1, 0});
        }
        unsigned __int128 got[2] = {};
        for (int dir = 0; dir < 2; ++dir) {
            LayerCount layers(lines[dir], lines[1 - dir], 1e18);
            if (std::isinf(layers.bound()) || !layers.run(~0ULL) || !layers.count(got[dir])) return 2;
            keys = std::max(keys, layers.keys());
            LayerCount::near = 1000;  // parts as large as no board here makes them
            LayerCount wide(lines[dir], lines[1 - dir], 1e18);
            unsigned __int128 same = 0;
            if (!wide.run(~0ULL) || !wide.count(same) || same != got[dir]) return 4;
            LayerCount::near = 1 << 16;
            LayerCount cut(lines[dir], lines[1 - dir], 1e18);  // stopped some way in
            static int asked;
            asked = 0;
            if (cut.run(~0ULL, [] { return ++asked == 3; }) || asked != 3 || cut.fillings() >= layers.fillings()) return 3;
        }
        if (got[0] != got[1] || got[0] == 0) {
            std::printf("large round %d: %llu by rows, %llu by columns\n", round, static_cast<unsigned long long>(got[0]), static_cast<unsigned long long>(got[1]));
            return 1;
        }
    }
    std::printf("up to %llu keys\n", static_cast<unsigned long long>(keys));
    return living > 30 && keys > 20000 ? 0 : 1;
}
