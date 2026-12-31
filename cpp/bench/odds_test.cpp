// SweepOdds past the estimate: the longer a sweep has outrun it, the more it is
// thought to take still, however far it is.
#include "../odds.hpp"

#include <cstdio>

int main() {
    for (const double spread : {2.0, 1.4, 0.9}) {
        const SweepOdds odds(spread);
        double before = odds(1, 1);
        for (double age = 2; age < 1e6; age *= 2) {
            const double now = odds(age, 1);
            if (!(now > before)) {
                std::printf("spread %g: %g after %g at %g times the estimate\n", spread, now, before, age);
                return 1;
            }
            before = now;
        }
    }
    return 0;
}
