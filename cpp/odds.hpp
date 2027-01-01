#pragma once

#include <algorithm>
#include <cmath>

// What a sweep not finished after `age` nodes is thought to take still, over
// the chance that it finishes for that, at the budget where this is least
// (Gittins' index of a job). A sweep's nodes are its estimate times a
// lognormal factor, `spread` the deviation of its log2.
class SweepOdds {
public:
    explicit SweepOdds(double spread) {
        double lives[kSteps], nodes[kSteps];  // at step i: the chance not to be finished, and the nodes over the estimate
        for (int i = 0; i < kSteps; ++i) {
            lives[i] = std::erfc(at(i) / (spread * M_LN2 * M_SQRT2)) / 2;
            nodes[i] = std::exp(at(i));
        }
        for (int i = 0; i + 1 < kSteps; ++i) {
            cost_[i] = HUGE_VAL;
            // Summed from step i on: the difference of two sums from step 0 rounds to 0 in the far tail.
            double spent = 0;
            for (int j = i + 1; j < kSteps; ++j) {
                spent += (lives[j] + lives[j - 1]) / 2 * (nodes[j] - nodes[j - 1]);
                cost_[i] = std::min(cost_[i], spent / std::max(lives[i] - lives[j], 1e-300));
            }
        }
    }
    double operator()(double age, double estimate) const {
        constexpr int last = kSteps - 2;
        const double i = (std::log(std::max(age / estimate, 1e-9)) - at(0)) / kStep;
        if (i > last) return age / std::exp(at(last)) * cost_[last];
        return estimate * cost_[static_cast<int>(std::max(i, 0.0))];
    }

private:
    static constexpr int kSteps = 140;
    static constexpr double kStep = 0.1;
    static double at(int i) { return kStep * i - 6; }  // ln(nodes / estimate)
    double cost_[kSteps];
};
