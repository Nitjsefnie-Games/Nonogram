#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

// The order in which a pass probes the unknown cells. With every cell that
// settles it starts over, so it looks first where the next one is likely: near
// the last one, and at cells that settled often. A cell's score is how often
// over the square of its distance. Not shipped: with the fourth root of its last
// probes' fill (5% fewer probes, the same instructions), over the distance
// itself (easy_large/27174 +50% probes, medium/18297 +18%) or its cube (level).
class ProbeOrder {
public:
    // The cells of this pass, by index into `cells`; `order` breaks ties.
    void start(const std::vector<std::pair<int, int>>& cells, const std::vector<int>& order, int width, int height) {
        settled_.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 1.0F);
        n_ = order.size();
        row_.resize(n_); col_.resize(n_); times_.resize(n_);
        key_.assign((n_ + kBlock - 1) / kBlock * kBlock, 0);
        top_.assign((key_.size() / kBlock + kWide - 1) / kWide * kWide, 0);
        for (std::size_t i = 0; i < n_; ++i) {
            const auto [r, c] = cells[static_cast<std::size_t>(order[i])];
            row_[i] = r;
            col_[i] = c;
            times_[i] = settled_[static_cast<std::size_t>(r * width + c)];
        }
    }
    // Every cell is to be probed again; (row, col) settled last. With none
    // settled yet (row -1) they come as `order` has them: the strategy of a
    // puzzle without a solution depends on the first cell that settles.
    void aim(int row, int col) {
        std::uint32_t place = kPlace;
        for (std::size_t i = 0; i < n_; ++i, --place) {
            const float d = static_cast<float>(1 + std::abs(row_[i] - row) + std::abs(col_[i] - col));
            const float score = times_[i] / (d * d);
            std::uint32_t bits;
            std::memcpy(&bits, &score, 4);
            key_[i] = (row < 0 ? kPlace + 1 : bits & ~kPlace) | place;
        }
        for (std::size_t b = 0; b < key_.size() / kBlock; ++b) top_[b] = top(b);
    }
    // The likeliest cell not taken yet, -1 when there is none.
    int next() {
        std::uint32_t best = 0;
        const std::size_t n = top_.size() / kWide * kWide;  // tells the compiler that none are left over
        for (std::size_t b = 0; b < n; ++b) best = std::max(best, top_[b]);
        if (best == 0) return -1;
        const std::uint32_t i = kPlace - (best & kPlace);
        key_[i] = 0;
        top_[i / kBlock] = top(i / kBlock);
        return static_cast<int>(i);
    }
    int row(int i) const { return row_[static_cast<std::size_t>(i)]; }
    int col(int i) const { return col_[static_cast<std::size_t>(i)]; }
    void settled(int i, int width) { times_[static_cast<std::size_t>(i)] = ++settled_[static_cast<std::size_t>(row(i) * width + col(i))]; }

private:
    static constexpr std::size_t kBlock = 64, kWide = 16;
    std::uint32_t top(std::size_t b) const {
        std::uint32_t best = 0;
        for (std::size_t i = b * kBlock; i < (b + 1) * kBlock; ++i) best = std::max(best, key_[i]);
        return best;
    }
    static constexpr std::uint32_t kPlace = (1U << 14) - 1;  // 128 * 128 cells at most
    std::vector<float> settled_;  // by cell: 1 and the times a probe settled it
    std::size_t n_ = 0;
    std::vector<int> row_, col_;
    std::vector<float> times_;
    std::vector<std::uint32_t> key_;  // the score's high bits, then the place from behind; 0: taken
    std::vector<std::uint32_t> top_;  // the highest key of each kBlock, then 0 up to a multiple of kWide
};
