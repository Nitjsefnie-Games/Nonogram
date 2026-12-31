CXX = g++
# The inline-param bumps let the compiler inline std::vector::push_back's fast
# path (it was outlined as a real call, ~2.5% call overhead on the trail/queue
# pushes in the hot loop); measured ~+4% on the --max 300000 anytime benchmark.
CXXFLAGS = -O3 -march=native -flto -std=c++17 -Wall -Wextra -pedantic \
           --param max-inline-insns-auto=120 --param max-inline-insns-single=600 \
           -funroll-loops -DNDEBUG
# Static link: solve time is unchanged, but the corpus pipeline runs one
# process per puzzle and most puzzles solve in well under a millisecond, so
# dynamic loading dominated their wall time (easy_large/7368: 2.9ms -> 1.7ms
# per process, page faults 234 -> 149, measured over 200 runs).
# Fewer segments and no unused sections: less to map and fault in at each start
# (small puzzles -10% cycles).
LDFLAGS = -static -pthread -Wl,-z,noseparate-code -Wl,-z,norelro -Wl,--gc-sections -Wl,--eh-frame-hdr -Wl,--wrap=__register_frame_info -Wl,--wrap=__deregister_frame_info

SRCS = main.cpp lines.cpp picture.cpp puzzle_io.cpp search.cpp
OBJS = $(SRCS:.cpp=.o)

PGO_DIR = pgo-data

all: solver

solver: $(OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^

# Every object depends on every header: the headers are few and a stale .o
# built against an old struct layout links (LTO warns about ODR) and misbehaves.
%.o: %.cpp $(wildcard *.hpp)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

clean:
	rm -f $(OBJS) solver solver-stats

# Diagnostic build: NONOGRAM_DEBUG_CACHE_STATS=1 prints line-cache and probe
# statistics to stderr. Separate binary because the counters cost ~3% of
# instructions on the hot path when compiled in.
stats: solver-stats
solver-stats: $(SRCS) $(wildcard *.hpp) Makefile
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -DNONOGRAM_STATS $(SRCS) -o $@

# Flag variants of the PGO build measured 2026-09-25 (81ed2f17e, instructions
# on the four benchmark puzzles, then cycles on the shielded core):
# -fno-unroll-loops +1.2-1.8%; -fno-tracer mixed within 0.5%; the inlining
# budget raised to 200/1000 -0.1 to -0.3% instructions on all four but
# cycles mixed (hard/3867 +3.2% median, hard/30532 -6.7%, 12130 +4.9%,
# five rounds under load), and 300/1500 compiles to the same code.
# Both stages link to the SAME output name: gcc derives the .gcda file names
# from it (<output>-<source>.gcda), so an instrumented "solver-instrumented"
# produced profiles the "solver" build never found -- and -Wmissing-profile
# is only a warning, so the PGO build silently became a plain build.
# -Werror=missing-profile makes that mismatch fail the build instead.
# -fprofile-partial-training: without it whatever no training run reaches is
# compiled for size, which cost partially_solved/30509, wider than any of the
# puzzles trained on then, 62% more cycles than the plain build.
pgo: pgo-clean
	@echo "=== PGO Stage 1: build instrumented binary ==="
	mkdir -p $(PGO_DIR)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -fprofile-generate=$(PGO_DIR) -fprofile-update=atomic $(SRCS) -o solver
	@echo "=== PGO Stage 2: train on the puzzles that carry the corpus wall ==="
	bench/train.sh solver
	@echo "=== PGO Stage 3: build optimized binary ==="
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -fprofile-use=$(PGO_DIR) -Werror=missing-profile -fprofile-partial-training $(SRCS) -o solver

# The same with clang, which needs clang++ and llvm-profdata of one version, and
# ld.lld.
# Against `make pgo` as it was with g++ 14, cycles over 4 to 7 rounds:
# medium/38332 -10%, easy_large/27174 -6%, medium/18297 -5%, hard/23210 -4%,
# hard/3867 -3%, easy_large/7382 -2%.
# Not shipped (instructions on the same six): -O2 (0 to +5%), no unrolling and no
# SLP vectorising (+6 to +25%), vectors of 512 bits (the same code); with clang 21,
# which is level with 17, link-time optimisation (level) and a second,
# context-sensitive profile (-2% to level). Nor BOLT 19 behind it, on the solver's
# own functions (a seventh fewer branches taken, but the cycles of four puzzles
# within 5% either way).
# Linked twice: what a small puzzle runs, the C library's part included, is
# 140 KB of functions, spread over 2 MB and faulted in from 17 places. Side by
# side they take 16% off a small puzzle's cycles, those of the kernel for the
# process included. The variables they change, 17 KB in 8 of 15 pages, come
# together as well (4 pages fewer). The puzzles are one of each width the solver
# has code for and two that take probes.
SMALL = trivial/1 easy_medium/63 easy_large/4737 easy_large/36917 easy_medium/16875 easy_large/10123
CLANG_LINK = clang++ $(LDFLAGS) -fuse-ld=lld -Wl,--no-rosegment $(addprefix $(PGO_DIR)/,$(OBJS)) -o solver
CLANG_FLAGS = -O3 -march=native -std=c++17 -Wall -Wextra -pedantic -funroll-loops -DNDEBUG
pgo-clang: pgo-clean
	mkdir -p $(PGO_DIR)
	clang++ $(CLANG_FLAGS) $(LDFLAGS) -fprofile-generate -fprofile-update=atomic $(SRCS) -o solver
	LLVM_PROFILE_FILE=$(CURDIR)/$(PGO_DIR)/%p.profraw bench/train.sh solver
	llvm-profdata merge -o $(PGO_DIR)/solver.profdata $(PGO_DIR)/*.profraw
	for f in $(SRCS:.cpp=); do clang++ $(CLANG_FLAGS) -ffunction-sections -fdata-sections -fprofile-use=$(PGO_DIR)/solver.profdata -c $$f.cpp -o $(PGO_DIR)/$$f.o || exit; done
	$(CLANG_LINK)
	bench/start_order.py ./solver $(SMALL:%=../nonograms/%) > $(PGO_DIR)/order
	$(CLANG_LINK) -Wl,--symbol-ordering-file=$(PGO_DIR)/order

pgo-clean:
	rm -rf $(PGO_DIR) solver-instrumented

.PHONY: all clean pgo pgo-clang pgo-clean stats
