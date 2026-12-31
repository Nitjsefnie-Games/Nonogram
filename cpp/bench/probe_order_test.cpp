// ProbeOrder on the largest board: every cell once, as given while none has
// settled, then by distance from the last one, a cell that settled before its peers.
#include "../probe_order.hpp"

#include <cstdio>

int main() {
    constexpr int kSide = 128;
    std::vector<std::pair<int, int>> cells;
    std::vector<int> order;
    for (int i = 0; i < kSide * kSide; ++i) {
        cells.emplace_back(i / kSide, i % kSide);
        order.push_back(kSide * kSide - 1 - i);
    }
    ProbeOrder next;
    next.start(cells, order, kSide, kSide);
    next.aim(-1, -1);
    for (int i = 0; i < kSide * kSide; ++i)
        if (next.next() != i) return std::printf("cell %d not in the order given\n", i), 1;
    if (next.next() != -1) return std::printf("a cell came twice\n"), 1;

    next.aim(5, 7);
    int before = 0, taken = 0;
    for (int i = next.next(); i >= 0; i = next.next(), ++taken) {
        const int d = std::abs(next.row(i) - 5) + std::abs(next.col(i) - 7);
        if (d < before && d < 16) return std::printf("distance %d after %d\n", d, before), 1;
        before = std::max(before, d);
    }
    if (taken != kSide * kSide) return std::printf("%d cells\n", taken), 1;

    const int often = kSide * kSide - 1 - (5 * kSide + 9);  // (5, 9), at distance 2
    next.settled(often, kSide);
    next.aim(5, 7);
    next.next();
    for (int i = 0; i < 4; ++i) next.next();
    if (next.next() != often) return std::printf("a cell that settled did not come before its peers\n"), 1;
    return 0;
}
