// LayerCount against trying every filling: random boards of up to 4 by 5, cells
// known here and there, by rows and by columns, in one go and in many; those of one
// shape have one count, and an empty line at an edge does not change it. Then boards
// too large for that, whose tables of keys grow: by rows against by columns, with
// parts that are taken for large ones, the other end's keys laid out before the last
// line or behind it, and stopped on the way. One in four of the first and half of the
// others are their own mirror image.
#include "../layers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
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

// The left half of each row of a board, and that turned about for the right one.
std::uint64_t mirrored(std::uint64_t board, int height, int width) {
    for (int r = 0; r < height; ++r)
        for (int c = 0; c < width / 2; ++c) {
            const int to = r * width + width - 1 - c;
            board = (board & ~(1ULL << to)) | (board >> (r * width + c) & 1) << to;
        }
    return board;
}

std::uint64_t column(std::uint64_t board, int c, int height, int width) {
    std::uint64_t cells = 0;
    for (int r = 0; r < height; ++r) cells |= (board >> (r * width + c) & 1) << r;
    return cells;
}

std::vector<std::uint64_t> shape_of(const Lines& rows, const Lines& columns) {
    std::vector<std::uint64_t> shape;
    const auto add = [&](std::uint64_t v) { shape.push_back(v); };
    LayerCount(rows, columns, 1e9).shape(add);
    add(~0ULL);
    LayerCount(columns, rows, 1e9).shape(add);
    return shape;
}

// With an empty line before line `at`.
void widen(Lines& lines, Lines& crossing, int at) {
    lines.insert(lines.begin() + at, LayerCount::Line{});
    for (LayerCount::Line& l : crossing)
        for (std::uint64_t* cells : {&l.open, &l.full}) *cells = (*cells >> at << (at + 1)) | (*cells & ((1ULL << at) - 1));
}

}  // namespace

int main() {
    std::mt19937_64 random(1), edge(2);
    int living = 0, again = 0, folded = 0;
    std::map<std::vector<std::uint64_t>, std::uint64_t> counts;  // by shape
    for (int round = 0; round < 800; ++round) {
        const int height = 1 + static_cast<int>(random() % 4), width = 1 + static_cast<int>(random() % 5), n = height * width;
        const std::uint64_t all = (1ULL << n) - 1;
        std::uint64_t board = random() & (round % 2 == 0 ? random() : all) & all, known = random() & random() & random() & all;
        if (round % 4 == 3) {
            board = mirrored(board, height, width);
            known = mirrored(known, height, width);
        }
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
        LayerCount::few = round % 8 < 4 ? 1 << 16 : 0;
        LayerCount::wait_below = round % 16 < 8 ? 1e9 : 0;
        for (int dir = 0; dir < 2; ++dir) {
            LayerCount layers(lines[dir], lines[1 - dir], 1e9);
            const bool own = LayerCount::mirrored(lines[dir], lines[1 - dir]);
            folded += own && want > 1;
            const bool whole = layers.run(~0ULL);
            unsigned __int128 got = 0;
            if (!whole || !layers.count(got) || got != want || layers.bound() * (own ? 2 : 1) < static_cast<double>(layers.keys())) {
                std::printf("round %d, %d by %d, direction %d: %llu instead of %llu, bound %g\n", round, height, width, dir, static_cast<unsigned long long>(got), static_cast<unsigned long long>(want), layers.bound());
                return 1;
            }
        }
        living += want > 1;
        const std::vector<std::uint64_t> shape = shape_of(lines[0], lines[1]);
        const auto [met, first] = counts.try_emplace(shape, want);
        again += !first && shape.size() > 1;
        widen(lines[0], lines[1], edge() % 2 == 0 ? 0 : height);
        widen(lines[1], lines[0], edge() % 2 == 0 ? 0 : width);
        if (met->second != want || shape_of(lines[0], lines[1]) != shape) {
            std::printf("round %d, %d by %d: the shape of a region of %llu, or another with an empty row and column beside it\n", round, height, width, static_cast<unsigned long long>(met->second));
            return 5;
        }
    }
    std::printf("%d boards with several fillings, %d with cells to fill of a shape met before, %d times one that is its own mirror image\n", living, again, folded);
    LayerCount::few = 1 << 16;
    LayerCount::wait_below = 2;
    std::uint64_t keys = 0;
    int resumed = 0;
    for (int round = 0; round < 10; ++round) {
        constexpr int kSize = 16;
        Lines lines[2];
        std::uint64_t rows[kSize];
        for (std::uint64_t& r : rows) r = random() & ((1ULL << kSize) - 1);
        if (round % 2 == 1)
            for (std::uint64_t& r : rows) r = mirrored(r, 1, kSize);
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
            LayerCount::near = 100;  // parts and lists of keys as large as no board here makes them
            LayerCount::few = 0;
            LayerCount::most_sums = round % 4 < 2 ? 16 : 0;
            LayerCount::wait_below = round % 8 < 4 ? 1e9 : 0;
            LayerCount wide(lines[dir], lines[1 - dir], 1e18);
            unsigned __int128 same = 0;
            if (!wide.run(~0ULL) || !wide.count(same) || same != got[dir]) return 4;
            LayerCount::near = 1 << 16;
            LayerCount::few = 1 << 16;
            LayerCount::most_sums = 16;
            LayerCount::wait_below = 2;
            LayerCount cut(lines[dir], lines[1 - dir], 1e18);  // stopped some way in
            static int asked;
            asked = 0;
            if (cut.run(~0ULL, [] { return ++asked == 3; }) || asked != 3 || cut.fillings() >= layers.fillings()) return 3;
            LayerCount some(lines[dir], lines[1 - dir], 1e18);  // given up and gone on with, until a try is enough
            for (std::uint64_t most = 1; !some.run(most); most *= 2) {
                if (!some.goes_on()) return 6;
                resumed += some.fillings() != 0;
                LayerCount moved(std::move(some));
                some = std::move(moved);
            }
            if (!some.count(same) || same != got[dir]) return 7;
        }
        if (got[0] != got[1] || got[0] == 0) {
            std::printf("large round %d: %llu by rows, %llu by columns\n", round, static_cast<unsigned long long>(got[0]), static_cast<unsigned long long>(got[1]));
            return 1;
        }
    }
    std::printf("up to %llu keys, %d times a count gone on with\n", static_cast<unsigned long long>(keys), resumed);
    return living > 30 && again > 5 && folded > 15 && keys > 20000 && resumed > 50 ? 0 : 1;
}
