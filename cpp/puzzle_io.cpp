#include "puzzle_io.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

// std::isspace of the C locale.
bool is_space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

// Strip leading and trailing ASCII whitespace (mirrors Python str.strip()).
std::string_view strip(std::string_view s) {
    while (!s.empty() && is_space(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_space(s.back())) s.remove_suffix(1);
    return s;
}

// Parse a whitespace-separated list of ints. Throws on malformed tokens.
std::vector<int> parse_ints(std::string_view line) {
    std::vector<int> out;
    out.reserve(line.size() / 2 + 1);
    line = strip(line);
    while (!line.empty()) {
        if (is_space(line.front())) {
            line.remove_prefix(1);
            continue;
        }
        std::size_t n = 0;
        int plain = 0;  // of up to nine digits
        while (n < line.size() && n < 9 && line[n] >= '0' && line[n] <= '9') plain = 10 * plain + (line[n++] - '0');
        if (n > 0 && (n == line.size() || is_space(line[n]))) {
            out.push_back(plain);
            line.remove_prefix(n);
            continue;
        }
        while (n < line.size() && !is_space(line[n])) ++n;
        const std::string_view tok = line.substr(0, n);
        line.remove_prefix(n);
        // from_chars takes no plus sign.
        const std::size_t plus = tok.size() > 1 && tok[0] == '+' && tok[1] != '-';
        int v = 0;
        const char* const end = tok.data() + tok.size();
        const std::from_chars_result res = std::from_chars(tok.data() + plus, end, v);
        if (res.ec != std::errc() || res.ptr != end)
            throw std::runtime_error("invalid integer token '" + std::string(tok) + "'");
        out.push_back(v);
    }
    return out;
}

// The whole file. Not by a stream: the stream library doubles the program's
// size and sets up its locales at every start, an eighth of a small puzzle's run.
std::string read_file(const std::string& path) {
    std::FILE* const f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) throw std::runtime_error(path + ": " + std::strerror(errno));
    std::string text;
    char buf[4096];
    for (std::size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    const int error = std::ferror(f) != 0 ? errno : 0;  // a directory opens, and fails here
    std::fclose(f);
    if (error != 0) throw std::runtime_error(path + ": " + std::strerror(error));
    return text;
}

// "Fits" check matching lines.check_line in Python:
//   1-element clue: clue[0] <= size
//   multi-element:  sum(clue) + len(clue) - 1 <= size
//   empty clue: trivially fits (we never enter the multi-element branch
//   negatively: -1 vs unsigned size_t needs care).
bool clue_fits(const std::vector<int>& clue, std::size_t size) {
    if (clue.empty()) {
        return true;
    }
    if (clue.size() == 1) {
        return clue[0] >= 0 && static_cast<std::size_t>(clue[0]) <= size;
    }
    long long total = 0;
    for (int v : clue) total += v;
    total += static_cast<long long>(clue.size()) - 1;
    return total >= 0 && static_cast<unsigned long long>(total) <= size;
}

std::string misfit(const char* kind, const std::vector<std::vector<int>>& clues, std::size_t size) {
    for (std::size_t i = 0; i < clues.size(); ++i) {
        if (clue_fits(clues[i], size)) continue;
        std::string numbers;
        for (int v : clues[i]) numbers += (numbers.empty() ? "" : " ") + std::to_string(v);
        return std::string(kind) + " " + std::to_string(i + 1) + " (" + numbers + ") does not fit in " + std::to_string(size) + " cells";
    }
    return {};
}

}  // namespace

PuzzleClues load_clues(const std::string& path) {
    const std::string text = read_file(path);

    // Mirror the Python parser exactly: accumulate into a local "cols"
    // vector, swap with "rows" on each '---'. Net result for a file with
    // a single '---': first section ends up in rows, second in cols.
    std::vector<std::vector<int>> rows;
    std::vector<std::vector<int>> cols;

    for (std::size_t at = 0, end; at < text.size(); at = end + 1) {
        end = std::min(text.find('\n', at), text.size());
        const std::string_view line = strip(std::string_view(text).substr(at, end - at));
        if (line.empty()) {
            cols.emplace_back();  // empty clue
        } else if (line[0] == '#') {
            continue;
        } else if (line == "---") {
            std::swap(rows, cols);
        } else {
            try {
                cols.push_back(parse_ints(line));
            } catch (const std::runtime_error& e) {
                const auto number = 1 + std::count(text.begin(), text.begin() + static_cast<std::ptrdiff_t>(at), '\n');
                throw std::runtime_error(path + ": line " + std::to_string(number) + ": " + e.what());
            }
        }
    }

    PuzzleClues clues;
    clues.rows = std::move(rows);
    clues.cols = std::move(cols);
    return clues;
}

std::string clues_error(const PuzzleClues& clues) {
    if (clues.rows.empty() || clues.cols.empty()) return "expected row clues, a line '---' and column clues";
    std::string error = misfit("row", clues.rows, clues.cols.size());
    if (error.empty()) error = misfit("column", clues.cols, clues.rows.size());
    if (!error.empty()) return error;
    long long row_sum = 0;
    for (const auto& r : clues.rows) row_sum += std::accumulate(r.begin(), r.end(), 0LL);
    long long col_sum = 0;
    for (const auto& c : clues.cols) col_sum += std::accumulate(c.begin(), c.end(), 0LL);
    if (row_sum != col_sum)
        return "the rows fill " + std::to_string(row_sum) + " cells, the columns " + std::to_string(col_sum);
    return {};
}
