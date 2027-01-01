#pragma once
#include "blocks.hpp"

#include <cstdint>
#include <memory>
#include <vector>

// A deduced cell in an int: its index in the low bits, its value (EMPTY=0 / FULL=1)
// in bit 30.
constexpr int DEDUCE_VAL_SHIFT = 30;
constexpr int DEDUCE_POS_MASK = (1 << DEDUCE_VAL_SHIFT) - 1;
inline int deduce_pack(int pos, std::int8_t val) { return pos | (static_cast<int>(val) << DEDUCE_VAL_SHIFT); }
inline int deduce_pos(int enc) { return enc & DEDUCE_POS_MASK; }
inline std::int8_t deduce_val(int enc) { return static_cast<std::int8_t>(enc >> DEDUCE_VAL_SHIFT); }

struct LineSolveResult {
    std::vector<int> deductions;  // packed (pos, val); see deduce_pack
    int total;       // 0 = unsat, 1 = sat
};

// The DFA of a clue, for the lines that BlockSpec does not take and for the
// string-keyed cache.
struct LineAutomaton {
    explicit LineAutomaton(const std::vector<int>& clue);
    std::vector<std::int8_t> states;
    std::vector<std::uint64_t> state_valid;
    std::vector<std::uint64_t> empty_mask;
    std::vector<std::uint64_t> full_mask;
    std::size_t len_states = 0;
    std::size_t n_words = 0;
    // The transitions of the DFA sweeps, by cell value (EMPTY, FULL, UNKNOWN)
    // and state word, for clues of up to four words: stay = {em, 0, em}, step =
    // {em, fm, sv}.
    static constexpr std::size_t kTableWords = 4;
    std::uint64_t stay[3][kTableWords] = {};
    std::uint64_t step[3][kTableWords] = {};
    // The transitions of two known cells (a, b) at a time (a the lower index),
    // for a one-word clue, at i = 2a + b:
    //   forward:  next = (cur & pair[0][i]) | ((cur << 1) & pair[1][i]) | ((cur << 2) & pair[2][i])
    //   backward: prev = (cur & pair[0][i]) | ((cur & pair[1][i]) >> 1) | ((cur & pair[2][i]) >> 2)
    std::uint64_t pair[3][4] = {};
};

// Built once per clue, for the life of the puzzle.
struct LineSpec {
    BlockSpec blocks;  // for lines of up to BlockSpec::kMaxCells cells
    int id = -1;  // index in the solve()'s spec pool; identifies the clue in cache keys
    std::unique_ptr<LineAutomaton> automaton;  // unless every line of the clue is one for `blocks`
};

// longest: the cells of the longest line with this clue. room: BlockSpec::room() bytes for it, which outlive the spec.
LineSpec make_line_spec(const std::vector<int>& clue, int longest, unsigned char* room);

// A line's last sweeps, so its next solve resumes them past the cells that did not
// change (see solve_line_batch_1w): fwd is valid for positions [0, fv] and bwd for
// [bv, n] under `key`. The arrays have n + 1 words each and are the caller's.
struct LineSweepMemo {
    std::uint64_t* fwd = nullptr;
    std::uint64_t* bwd = nullptr;
    std::uint64_t key[4] = {};
    std::uint32_t fv = 0, bv = 0;
    bool valid = false;
};

// Solves one line into `out`, whose capacity is reused. has_unknown = false
// promises the line has no UNKNOWN cell; then only its validity is checked.
void solve_line_batch(const std::int8_t* line, std::size_t n,
                      const LineAutomaton& spec, LineSolveResult& out,
                      bool has_unknown = true);
// Cell p is line[p * stride]. key: the line's packed key (2 bits per cell, digit 2
// = UNKNOWN, one word per 32 cells), or null. memo, when given with a key, resumes
// the one-word path's sweeps from the line's previous solve.
void solve_line_batch(const std::int8_t* line, std::size_t stride, std::size_t n,
                      const std::uint64_t* key,
                      const LineAutomaton& spec, LineSolveResult& out,
                      bool has_unknown, LineSweepMemo* memo = nullptr);
