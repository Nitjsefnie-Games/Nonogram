#pragma once
// The threads of --threads. A sweep that goes on for a while wakes the helpers:
// each sweeps the same region with frames and line tables of its own, taking a
// node's two values in an order of its own, into one state table, so that what
// one has counted the others find. The first to be through with the region ends
// it for all. Included by search.cpp inside its namespace.

template <class T> inline T relaxed(const T& x) { return __atomic_load_n(&x, __ATOMIC_RELAXED); }

// The state table that all threads use, each through a StateTable of its own.
// A slot's words are written one by one, so its first is the key's xor the
// second without the work byte: read half before and half after a change, it
// holds no key that is asked for.
struct StateTable::Shared {
    // The counts of kFar and more, in chunks that never move.
    struct Far { std::uint64_t lo, hi; };
    static constexpr std::size_t kChunk = 4096;

    HugeArray<Slot> slots;
    std::size_t nslots = 0, max_slots = 0;
    std::atomic<std::size_t> count{0};
    HugeArray<Far*> chunks;
    std::mutex far_mutex;
    std::vector<std::unique_ptr<Far[]>> owned;

    explicit Shared(std::size_t budget_bytes) {
        const std::size_t want = std::max<std::size_t>(budget_bytes / sizeof(Slot), kMinSlots);
        max_slots = kMinSlots;
        while (max_slots * 2 <= want) max_slots *= 2;
        nslots = std::min(max_slots, std::size_t{1} << 17);
        slots.assign(nslots);
        chunks.assign(kFar / kChunk);
    }
    static std::uint64_t hidden(std::uint64_t a, std::uint64_t rest) { return a ^ (rest & ~kWorkMask); }
    static bool holds(std::uint64_t key, std::uint64_t rest, Key k) { return hidden(key, rest) == k.a && ((rest ^ k.b) & kKeyMask) == 0; }
    Far& far(std::uint64_t i) const { return __atomic_load_n(&chunks[i / kChunk], __ATOMIC_ACQUIRE)[i % kChunk]; }
    // While no thread is in the table.
    void grow() {
        HugeArray<Slot> old;
        old.swap(slots);
        nslots = std::min(max_slots, nslots * 4);
        slots.assign(nslots);
        const std::size_t mask = nslots / kWindow - 1;
        std::size_t n = 0;
        for (const Slot& s : old) {
            if (s.key == 0) continue;
            const std::uint64_t a = hidden(s.key, s.rest);
            Slot* const lines[2] = {&slots[(a & mask) * kWindow], &slots[((a >> 32) & mask) * kWindow]};
            for (int p = 0; p < 2 * kWindow; ++p) {
                Slot& to = lines[p / kWindow][p % kWindow];
                if (to.key != 0) continue;
                to = s;
                ++n;
                break;
            }
        }
        count = n;
    }
};

void StateTable::share(Shared& table) {
    shared_ = &table;
    far_.assign(1, 0);
    look_again();
}
void StateTable::look_again() {
    base_ = &shared_->slots[0];
    nslots_ = shared_->nslots;
    max_slots_ = shared_->max_slots;
    mask_ = nslots_ / kWindow - 1;
}
const StateTable::Slot* StateTable::find_shared(Key k) {
    for (const std::uint64_t h : {k.a, k.a >> 32}) {
        Slot* const l = line(h);
        for (int p = 0; p < kWindow; ++p) {
            const std::uint64_t key = relaxed(l[p].key);
            if (key == 0) return nullptr;
            std::uint64_t rest = relaxed(l[p].rest);
            if (!Shared::holds(key, rest, k)) continue;
            found_ = Slot{k.a, rest};
            if ((rest & kFar) != 0) {
                const Shared::Far& f = shared_->far(rest & (kFar - 1));
                const std::uint64_t lo = __atomic_load_n(&f.lo, __ATOMIC_ACQUIRE), hi = __atomic_load_n(&f.hi, __ATOMIC_ACQUIRE);
                // Evicted meanwhile, its place may have another entry's count.
                if (((relaxed(l[p].rest) ^ rest) & ~kWorkMask) != 0 || relaxed(l[p].key) != key) return nullptr;
                far_[0] = static_cast<u128>(hi) << 64 | lo;
                found_.rest = (rest & ~(kFar - 1));
            }
            if (crowded_) {
                const std::uint64_t more = rest + (std::min(kHitWorth, 255 - (rest >> 56)) << 56);
                __atomic_compare_exchange_n(&l[p].rest, &rest, more, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
            }
            return &found_;
        }
    }
    return nullptr;
}
std::uint64_t StateTable::far_place() {
    if (free_far_.empty()) {
        const std::lock_guard<std::mutex> lock(shared_->far_mutex);
        const std::size_t chunk = shared_->owned.size();
        shared_->owned.emplace_back(new Shared::Far[Shared::kChunk]());
        __atomic_store_n(&shared_->chunks[chunk], shared_->owned.back().get(), __ATOMIC_RELEASE);
        for (std::size_t i = Shared::kChunk; i-- > 0;) free_far_.push_back(chunk * Shared::kChunk + i);
    }
    const std::uint64_t i = free_far_.back();
    free_far_.pop_back();
    return i;
}
bool StateTable::insert_shared(Key k, u128 count, std::uint64_t work_nodes) {
    Slot* const lines[2] = {line(k.a), line(k.a >> 32)};
    Slot* victim = nullptr;
    std::uint64_t victim_work = ~0ULL;
    ++inserts_;
    bool fresh = false;
    for (int p = 0; p < 2 * kWindow && !fresh; ++p) {
        Slot& s = lines[p / kWindow][p % kWindow];
        const std::uint64_t key = relaxed(s.key), rest = relaxed(s.rest);
        fresh = key == 0;
        if (!fresh && Shared::holds(key, rest, k)) return false;  // another thread counted it too
        if (fresh || rest >> 56 < victim_work) { victim_work = rest >> 56; victim = &s; }
    }
    std::uint64_t c = static_cast<std::uint64_t>(count);
    if (count >= kFar) {
        const std::uint64_t place = far_place();
        Shared::Far& f = shared_->far(place);
        __atomic_store_n(&f.lo, c, __ATOMIC_RELEASE);
        __atomic_store_n(&f.hi, static_cast<std::uint64_t>(count >> 64), __ATOMIC_RELEASE);
        c = kFar | place;
    }
    if (!fresh) {
        crowded_ = nslots_ == max_slots_ || held_;
        for (int p = 0; crowded_ && p < 2 * kWindow; ++p) {
            Slot& s = lines[p / kWindow][p % kWindow];
            std::uint64_t rest = relaxed(s.rest);
            __atomic_compare_exchange_n(&s.rest, &rest, rest - (std::min(kAge, rest >> 56) << 56), false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
        }
    }
    const std::uint64_t rest = static_cast<std::uint64_t>(encode_work(work_nodes)) << 56 | (k.b & kKeyMask) | c, key = Shared::hidden(k.a, rest);
    // Whoever takes a word out of a slot takes over the far place it names.
    const std::uint64_t old = __atomic_exchange_n(&victim->rest, rest, __ATOMIC_ACQ_REL);
    if ((old & kFar) != 0) free_far_.push_back(old & (kFar - 1));
    __atomic_store_n(&victim->key, key + (key == 0), __ATOMIC_RELEASE);
    if (fresh && ++uncounted_ == 64) {
        uncounted_ = 0;
        const std::size_t n = shared_->count.fetch_add(64, std::memory_order_relaxed) + 64;
        if (n * 4 > nslots_ * 3 && nslots_ < max_slots_ && pays()) {
            wants_growth = true;
            if (on_growth != nullptr) on_growth->store(0, std::memory_order_relaxed);
        }
    }
    return !fresh;
}

class Crew {
public:
    // Branch nodes a sweep takes before it wakes the helpers.
    static constexpr std::uint64_t kAlone = 4000;

    Crew(int helpers, SolveState& main, std::size_t state_budget, const std::vector<const LineSpec*>& rows, const std::vector<const LineSpec*>& cols, int key_words)
        : main_(main), rows_(rows), cols_(cols), key_words_(key_words), table_(state_budget) {
        main.crew = this;
        main.state_cache.share(table_);
        const std::size_t H = rows.size(), W = cols.size();
        for (int i = 1; i <= helpers; ++i) {
            helpers_.push_back(std::make_unique<Helper>());
            Helper& h = *helpers_.back();
            h.state.helper = i;
            h.state.crew = this;
            h.state.path_buf.reset(new char[2 * H * W + 4]);
            h.state.state_cache.share(table_);
            h.state.state_cache.on_growth = &h.state.race_limit;
            h.state.line_memo = lay_out_memos(rows, cols, h.memo, h.memo_arena);
        }
        for (auto& h : helpers_) h->thread = std::thread([this, &h = *h] { work(h); });
    }
    ~Crew() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            quit_ = true;
        }
        wake_.notify_all();
        for (auto& h : helpers_) h->thread.join();
    }

    // sweeper.run(), of the region it has loaded from pic.
    bool run(SweeperBase& sweeper, const Picture& pic) {
        const double mass = g_explored_mass, scale = g_mass_scale;
        const u128 counted = g_counted_so_far;
        const int depth = main_.branch_depth;
        const std::size_t path_len = main_.path_len;
        pic_ = &pic;
        sweeper_ = &sweeper;
        launched_ = false;
        if (std::exchange(main_.state_cache.wants_growth, false)) {
            table_.grow();
            main_.state_cache.look_again();
        }
        // The limit is of the nodes of all threads.
        const std::uint64_t alone = main_.branch_nodes + kAlone, limit = main_.race_limit;
        main_.last_node = limit == ~0ULL || limit < alone ? limit : alone + (limit - alone) / (helpers_.size() + 1);
        main_.race_limit = std::min(main_.last_node, alone);
        main_.state_cache.on_growth = &main_.race_limit;
        bool ok = sweeper.run();
        main_.state_cache.on_growth = nullptr;
        if (!launched_) return ok;
        std::unique_lock<std::mutex> lock(mutex_);
        over_ = true;
        call_all();
        leave(lock);
        main_.state_cache.look_again();
        if (!ok && done_) {
            main_.result = result_;
            main_.race_abort = false;
            main_.branch_depth = depth;
            main_.path_len = path_len;
            g_mass_scale = scale;
            g_counted_so_far = counted;
            g_explored_mass = mass + half_pow(static_cast<std::uint64_t>(depth)) * scale;
            ok = true;
        }
        for (auto& h : helpers_) main_.solutions_found += h->state.solutions_found;
        return ok;
    }

    // cost[d] = sweeper.estimate(d, ...) for the directions `dirs`, side by side.
    void estimate(SweeperBase& sweeper, const Picture& pic, const std::vector<int>& dirs, double enough, std::size_t sampled, double* cost, int round = 0) {
        pic_ = &pic;
        sweeper_ = &sweeper;
        estimates_ = Estimates{&dirs, enough, sampled, cost, round};
        next_ = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        launch(true);
        lock.unlock();
        take_estimates(sweeper);
        lock.lock();
        leave(lock);
        over_ = true;
    }

    // Asked by a thread at a node past its race_limit: whether it goes on.
    bool goes_on(SolveState& st) {
        if (st.branch_nodes > st.last_node) return false;
        std::unique_lock<std::mutex> lock(mutex_);
        if (st.helper == 0 && !launched_) {
            launched_ = true;
            launch(false);
        }
        for (;;) {
            if (over_) return false;
            if (std::exchange(st.state_cache.wants_growth, false) && !grows_ && st.state_cache.slots() == table_.nslots) {
                grows_ = true;
                call_all();
            }
            if (!grows_) break;
            const std::uint64_t before = grown_;
            ++waiting_;
            grow_once_all_wait();
            rest_.wait(lock, [&] { return grown_ != before; });
        }
        st.state_cache.look_again();
        st.race_limit = st.last_node;
        return true;
    }

private:
    struct Helper {
        SolveState state;
        std::vector<LineSweepMemo> memo;
        std::vector<std::uint64_t> memo_arena;
        std::uint64_t nodes = 0;  // those main_ has been told of
        std::thread thread;
    };
    struct Estimates { const std::vector<int>* dirs; double enough; std::size_t sampled; double* cost; int round; };

    void work(Helper& h) {
        SolveState& st = h.state;
        for (std::uint64_t seen = 0;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [&] { return quit_ || job_ != seen; });
            if (quit_) return;
            seen = job_;
            const bool sweeps = !estimating_;
            lock.unlock();
            st.state_cache.look_again();
            st.branch_depth = 0;
            st.path_len = 0;
            st.sweeper->load(*pic_);
            if (!sweeps) take_estimates(*st.sweeper);
            const bool ok = sweeps && st.sweeper->run();
            lock.lock();
            if (ok && !over_) {
                over_ = done_ = true;
                result_ = st.result;
                call_all();
            }
            --active_;
            grow_once_all_wait();
            if (active_ == 0) rest_.notify_all();
        }
    }
    void take_estimates(SweeperBase& s) {
        const Estimates& e = estimates_;
        for (std::size_t i; (i = next_++) < e.dirs->size();) {
            const int dir = (*e.dirs)[i];
            e.cost[dir] = s.estimate(dir, e.enough, e.sampled, e.round);
        }
    }

    // The rest with mutex_ held.
    void launch(bool estimating) {
        estimating_ = estimating;
        over_ = done_ = false;
        active_ = 1 + static_cast<int>(helpers_.size());
        for (auto& h : helpers_) {
            SolveState& s = h->state;
            if (!s.sweeper) make_sweeper(s, key_words_, rows_, cols_);
            s.sweeper->follow(*sweeper_);
            s.region_row = main_.region_row;
            s.region_col = main_.region_col;
            s.part = main_.part;
            s.sweep_dir = main_.sweep_dir;
            s.race_limit = ~0ULL;
            s.solutions_found = 0;
        }
        ++job_;
        wake_.notify_all();
    }
    // The main thread's end of a job.
    void leave(std::unique_lock<std::mutex>& lock) {
        --active_;
        grow_once_all_wait();
        rest_.wait(lock, [&] { return active_ == 0; });
        for (auto& h : helpers_) main_.branch_nodes += h->state.branch_nodes - std::exchange(h->nodes, h->state.branch_nodes);
    }
    // Has every thread ask goes_on() at its next node.
    void call_all() {
        main_.race_limit = 0;
        for (auto& h : helpers_) h->state.race_limit = 0;
    }
    void grow_once_all_wait() {
        if (!grows_ || waiting_ != active_) return;
        table_.grow();
        grows_ = false;
        waiting_ = 0;
        ++grown_;
        rest_.notify_all();
    }

    SolveState& main_;
    const std::vector<const LineSpec*>&rows_, &cols_;
    int key_words_;
    StateTable::Shared table_;
    std::vector<std::unique_ptr<Helper>> helpers_;
    const Picture* pic_ = nullptr;
    SweeperBase* sweeper_ = nullptr;  // main_'s
    Estimates estimates_{};
    std::atomic<std::size_t> next_{0};  // of estimates_.dirs
    std::mutex mutex_;
    std::condition_variable wake_, rest_;
    bool launched_ = false;    // the helpers are in main_'s sweep
    bool quit_ = false, estimating_ = false;
    bool over_ = true, done_ = false;  // the sweep is to end; a helper finished it with result_
    bool grows_ = false;               // the table is to grow once all active_ threads wait
    std::uint64_t job_ = 0, grown_ = 0;
    int active_ = 0, waiting_ = 0;
    u128 result_ = 0;
};

bool goes_on(SolveState& st) { return st.crew != nullptr && st.crew->goes_on(st); }
