#pragma once
#include <functional>
#include <string>
#include <vector>
#include "picture.hpp"

// As picture.SolveStrategy in Python. Priority: BACKTRACK > CONTRA > BASIC.
enum class Strategy {
    BASIC,
    CONTRA,
    BACKTRACK,
};

// Calls on_solution(pic) for each solution; false from it ends the search.
// *out_strategy, if given, is the technique the search needed. True when the search
// went through all of its space, false when something ended it before.
//
// keep_probing: "anytime" mode, in which probing is never shut off. Deep
// enumerations (e.g. pikachu) then keep finding solutions, at the cost of probes on
// easy puzzles.
bool solve(const std::vector<std::vector<int>>& rows,
           const std::vector<std::vector<int>>& cols,
           std::function<bool(const Picture&)> on_solution,
           Strategy* out_strategy = nullptr,
           bool keep_probing = false,
           double balance_k = 0.0,
           bool count_mode = false,
           std::string* out_count = nullptr,
           int threads = 1);
// count_mode: on_solution is never called, and the exact total goes to *out_count
// in decimal. At every branch node the unknown cells are split into regions that
// share no row or column, whose counts multiply.
//
// threads: how many sweep a large region at once in count mode. The count is the
// same, the time and the order of the search are not from run to run.
//
// balance_k > 0 scores a branch cell by balance_k * min(f, e) - max(f, e) (f, e =
// cells settled by probing it FULL / EMPTY) instead of min(f, e) with ties toward
// the smaller max; 0 keeps that order, and anytime mode ignores it. Exhaustive
// searches on hard unique puzzles get much smaller trees (K=6: 11-Dom 217k -> 28k
// nodes, 12-Dom from over 15 minutes to 115s); on many-solution puzzles a --max N
// run stops at a different point of a different tree.

// Fraction (0..1) of the search space that the running or finished solve() has
// completed: every branch node halves the space. solutions_so_far /
// explored_fraction() estimates the total count, as if the rest were as dense.
// Valid from inside on_solution and after solve() returns.
double explored_fraction();

// Interval > 0: count mode, which otherwise prints nothing until it finishes,
// prints a progress line to stdout at most once per interval (checked every 65536
// branch nodes).
void set_progress_interval(double seconds);
// Stops the running solve() at its next branch node, as a --max stop does, with
// explored_fraction() valid. Async-signal-safe.
void request_stop();
bool stop_requested();
// After a stop: the path from the root to the node the search was at, one character
// per level ('0' / '1' first / second branch value, 'a' + i the i-th region of a
// split). Two stopped runs of the same tree compare by it lexicographically (a
// prefix ranks below its extensions).
const std::string& stop_position();
// Prints count mode's progress line for the given elapsed time.
void print_count_progress(double elapsed);

// Knuth's estimate (1975) of the number of solutions: the mean weight of n_dives
// random root-to-leaf dives, each the product of the viable child values at its
// branching nodes, or 0 for a dead end. Unbiased but of high variance, so an order
// of magnitude. Writes hit rate and max weight to stderr.
double estimate_solutions(const std::vector<std::vector<int>>& rows,
                          const std::vector<std::vector<int>>& cols,
                          long n_dives,
                          unsigned long seed);
