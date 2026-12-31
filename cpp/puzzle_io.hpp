#pragma once
#include <string>
#include <vector>

struct PuzzleClues {
    std::vector<std::vector<int>> rows;
    std::vector<std::vector<int>> cols;
};

PuzzleClues load_clues(const std::string& path);
// What is wrong with the clues; empty when nothing is.
std::string clues_error(const PuzzleClues& clues);
