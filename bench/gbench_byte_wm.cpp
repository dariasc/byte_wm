#include <benchmark/benchmark.h>
#include <byte_wm/byte_wm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

enum class Dist { Uniform };
enum class Regime { Hot, Cold };

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

size_t env_size_t(const char* name, size_t fallback) {
    if (const char* v = std::getenv(name)) {
        try {
            size_t parsed = std::stoull(v);
            if (parsed > 0) return parsed;
        } catch (...) {
        }
    }
    return fallback;
}

size_t regime_n(Regime r) {
    if (r == Regime::Hot) {
        // ~170 KiB at k_byte=4, B=2048: fits in per-core L2 cache
        return env_size_t("BYTE_WM_HOT_N", 32768);
    }
    // ~250 MiB at k_byte=4, B=2048: exceeds typical 32-64 MiB L3 caches
    return env_size_t("BYTE_WM_COLD_N", 50000000);
}

// Stream-write a buffer larger than L3 to evict cached lines before Cold runs.
void thrash_caches() {
    static const size_t thrash_bytes = env_size_t("BYTE_WM_THRASH_MB", 128) * 1024ULL * 1024ULL;
    static std::vector<uint64_t> scratch;
    if (scratch.size() * sizeof(uint64_t) < thrash_bytes) {
        scratch.resize(thrash_bytes / sizeof(uint64_t), 0);
    }
    static uint64_t token = 1;
    ++token;
    // Touch one word per 64-byte cache line
    for (size_t i = 0; i < scratch.size(); i += 8) {
        scratch[i] = token + i;
    }
    benchmark::DoNotOptimize(scratch.data());
    benchmark::ClobberMemory();
}

std::vector<uint64_t> generate_data(size_t n, int k_byte, Dist /*dist*/, uint64_t seed = 42) {
    std::mt19937_64 rng(seed);
    const uint64_t max_v = (k_byte == 8) ? (1ULL << 60) : ((1ULL << (k_byte * 8)) - 1);
    std::vector<uint64_t> data(n);

    std::uniform_int_distribution<uint64_t> val_dist(1, max_v);
    for (size_t i = 0; i < n; ++i) data[i] = val_dist(rng);
    return data;
}

template <size_t B_SIZE, template <size_t, size_t> class ByteRank>
struct BuiltInstance {
    using WM = byte_wm::byte_wm<B_SIZE, ByteRank>;
    Dist dist{};
    Regime regime{};
    size_t n = 0;
    WM wm;
    // Compact value pool (64 KiB) so Cold queries don't thrash DRAM reading huge query arrays
    std::vector<uint64_t> val_pool;
    // Total occurrences of each val_pool[i] so BM_select can query arbitrary k in [1, count]
    std::vector<uint64_t> val_count;
    double bytes_per_elem = 0.0;
};

// Keep at most one active instance per (B_SIZE, ByteRank) to bound peak RAM on CI VMs.
template <size_t B_SIZE, template <size_t, size_t> class ByteRank>
const BuiltInstance<B_SIZE, ByteRank>& get_instance(Dist dist, Regime regime) {
    static std::unique_ptr<BuiltInstance<B_SIZE, ByteRank>> cached;
    if (cached && cached->dist == dist && cached->regime == regime) {
        return *cached;
    }
    cached.reset();

    auto inst = std::make_unique<BuiltInstance<B_SIZE, ByteRank>>();
    inst->dist = dist;
    inst->regime = regime;
    inst->n = regime_n(regime);

    auto data = generate_data(inst->n, 4, dist);
    inst->wm.build(data);
    inst->bytes_per_elem = static_cast<double>(inst->wm.size_in_bytes()) / static_cast<double>(inst->n);

    constexpr size_t POOL_SIZE = 8192;
    inst->val_pool.resize(POOL_SIZE);
    inst->val_count.resize(POOL_SIZE);
    uint64_t rng = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < POOL_SIZE; ++i) {
        uint64_t v = data[splitmix64(rng) % inst->n];
        inst->val_pool[i] = v;
        inst->val_count[i] = std::max<uint64_t>(1, inst->wm.rank(inst->n, v));
    }

    cached = std::move(inst);
    return *cached;
}

template <typename WM>
void prepare_regime(const WM& wm, size_t n, Regime regime) {
    if (regime == Regime::Cold) {
        thrash_caches();
    } else {
        // Warm up L1/L2 caches and TLB
        uint64_t acc = 0;
        uint64_t rng = 0xfeedfaceULL;
        const size_t warm_iters = std::min<size_t>(n, 4096);
        for (size_t i = 0; i < warm_iters; ++i) {
            acc += wm[splitmix64(rng) % n];
        }
        benchmark::DoNotOptimize(acc);
    }
}

template <size_t B_SIZE, template <size_t, size_t> class ByteRank, Dist D, Regime R>
void BM_access(benchmark::State& state) {
    const auto& inst = get_instance<B_SIZE, ByteRank>(D, R);
    prepare_regime(inst.wm, inst.n, R);
    uint64_t rng = 0x1111111111111111ULL;
    const size_t n = inst.n;

    for (auto _ : state) {
        size_t pos = splitmix64(rng) % n;
        uint64_t v = inst.wm[pos];
        benchmark::DoNotOptimize(v);
    }
    state.counters["bytes_per_elem"] = inst.bytes_per_elem;
}

// Data-dependent chain: defeats OOO memory-level parallelism to measure true serial latency.
template <size_t B_SIZE, template <size_t, size_t> class ByteRank, Dist D, Regime R>
void BM_access_dep(benchmark::State& state) {
    const auto& inst = get_instance<B_SIZE, ByteRank>(D, R);
    prepare_regime(inst.wm, inst.n, R);
    uint64_t rng = 0x2222222222222222ULL;
    const size_t n = inst.n;
    uint64_t prev = 0;

    for (auto _ : state) {
        size_t pos = (splitmix64(rng) ^ prev) % n;
        prev = inst.wm[pos];
        benchmark::DoNotOptimize(prev);
    }
    state.counters["bytes_per_elem"] = inst.bytes_per_elem;
}

template <size_t B_SIZE, template <size_t, size_t> class ByteRank, Dist D, Regime R>
void BM_rank(benchmark::State& state) {
    const auto& inst = get_instance<B_SIZE, ByteRank>(D, R);
    prepare_regime(inst.wm, inst.n, R);
    uint64_t rng = 0x3333333333333333ULL;
    const size_t n = inst.n;
    const size_t mask = inst.val_pool.size() - 1;

    for (auto _ : state) {
        uint64_t h = splitmix64(rng);
        size_t pos = h % n;
        uint64_t val = inst.val_pool[(h >> 32) & mask];
        uint64_t r = inst.wm.rank(pos, val);
        benchmark::DoNotOptimize(r);
    }
    state.counters["bytes_per_elem"] = inst.bytes_per_elem;
}

template <size_t B_SIZE, template <size_t, size_t> class ByteRank, Dist D, Regime R>
void BM_rank_dep(benchmark::State& state) {
    const auto& inst = get_instance<B_SIZE, ByteRank>(D, R);
    prepare_regime(inst.wm, inst.n, R);
    uint64_t rng = 0x4444444444444444ULL;
    const size_t n = inst.n;
    const size_t mask = inst.val_pool.size() - 1;
    uint64_t prev = 0;

    for (auto _ : state) {
        uint64_t h = splitmix64(rng) ^ prev;
        size_t pos = h % n;
        uint64_t val = inst.val_pool[(h >> 32) & mask];
        prev = inst.wm.rank(pos, val);
        benchmark::DoNotOptimize(prev);
    }
    state.counters["bytes_per_elem"] = inst.bytes_per_elem;
}

template <size_t B_SIZE, template <size_t, size_t> class ByteRank, Dist D, Regime R>
void BM_select(benchmark::State& state) {
    const auto& inst = get_instance<B_SIZE, ByteRank>(D, R);
    prepare_regime(inst.wm, inst.n, R);
    uint64_t rng = 0x5555555555555555ULL;
    const size_t mask = inst.val_pool.size() - 1;

    for (auto _ : state) {
        uint64_t h = splitmix64(rng);
        size_t p = h & mask;
        uint64_t val = inst.val_pool[p];
        uint64_t cnt = inst.val_count[p];
        size_t k = 1 + static_cast<size_t>((h >> 32) % cnt);
        uint64_t s = inst.wm.select(k, val);
        benchmark::DoNotOptimize(s);
    }
    state.counters["bytes_per_elem"] = inst.bytes_per_elem;
}

template <size_t B_SIZE, template <size_t, size_t> class ByteRank, Dist D, Regime R>
void BM_inverse_select(benchmark::State& state) {
    const auto& inst = get_instance<B_SIZE, ByteRank>(D, R);
    prepare_regime(inst.wm, inst.n, R);
    uint64_t rng = 0x6666666666666666ULL;
    const size_t n = inst.n;

    for (auto _ : state) {
        size_t pos = splitmix64(rng) % n;
        auto res = inst.wm.inverse_select(pos);
        benchmark::DoNotOptimize(res);
    }
    state.counters["bytes_per_elem"] = inst.bytes_per_elem;
}

template <size_t B_SIZE, template <size_t, size_t> class ByteRank, Dist D, Regime R, size_t MIN_LEN, size_t MAX_LEN>
void BM_range_min(benchmark::State& state) {
    const auto& inst = get_instance<B_SIZE, ByteRank>(D, R);
    prepare_regime(inst.wm, inst.n, R);
    uint64_t rng = 0x7777777777777777ULL;
    const size_t n = inst.n;
    const size_t min_len = std::min<size_t>(MIN_LEN, n);
    const size_t max_len = std::min<size_t>(MAX_LEN, n);
    const size_t span = std::max<size_t>(1, max_len - min_len);

    for (auto _ : state) {
        uint64_t h = splitmix64(rng);
        size_t len = min_len + (h % span);
        size_t l = (n > len) ? ((h >> 16) % (n - len)) : 0;
        uint64_t m = inst.wm.range_minimum_query(l, l + len - 1);
        benchmark::DoNotOptimize(m);
    }
    state.counters["bytes_per_elem"] = inst.bytes_per_elem;
}

template <size_t B_SIZE, template <size_t, size_t> class ByteRank, Dist D, Regime R, size_t MIN_LEN, size_t MAX_LEN>
void BM_range_next(benchmark::State& state) {
    const auto& inst = get_instance<B_SIZE, ByteRank>(D, R);
    prepare_regime(inst.wm, inst.n, R);
    uint64_t rng = 0x8888888888888888ULL;
    const size_t n = inst.n;
    const size_t mask = inst.val_pool.size() - 1;
    const size_t min_len = std::min<size_t>(MIN_LEN, n);
    const size_t max_len = std::min<size_t>(MAX_LEN, n);
    const size_t span = std::max<size_t>(1, max_len - min_len);

    for (auto _ : state) {
        uint64_t h = splitmix64(rng);
        size_t len = min_len + (h % span);
        size_t l = (n > len) ? ((h >> 16) % (n - len)) : 0;
        uint64_t val = inst.val_pool[(h >> 32) & mask];
        uint64_t nxt = inst.wm.range_next_value(val, l, l + len - 1);
        benchmark::DoNotOptimize(nxt);
    }
    state.counters["bytes_per_elem"] = inst.bytes_per_elem;
}

template <size_t B_SIZE, template <size_t, size_t> class ByteRank, Dist D, Regime R, size_t MIN_LEN, size_t MAX_LEN>
void BM_backward_step(benchmark::State& state) {
    const auto& inst = get_instance<B_SIZE, ByteRank>(D, R);
    prepare_regime(inst.wm, inst.n, R);
    uint64_t rng = 0x9999999999999999ULL;
    const size_t n = inst.n;
    const size_t mask = inst.val_pool.size() - 1;
    const size_t min_len = std::min<size_t>(MIN_LEN, n);
    const size_t max_len = std::min<size_t>(MAX_LEN, n);
    const size_t span = std::max<size_t>(1, max_len - min_len);

    for (auto _ : state) {
        uint64_t h = splitmix64(rng);
        size_t len = min_len + (h % span);
        size_t l = (n > len) ? ((h >> 16) % (n - len)) : 0;
        uint64_t val = inst.val_pool[(h >> 32) & mask];
        auto res = inst.wm.backward_step(l, l + len - 1, val);
        benchmark::DoNotOptimize(res);
    }
    state.counters["bytes_per_elem"] = inst.bytes_per_elem;
}

// short: [64, 1024]  — strictly < 2 * B_SIZE (2048), raw SIMD/scalar scan only
// long:  [16384, 65536] (clamped to n in Hot) — >> 2 * B_SIZE, exercises inner block/superblock metadata
#define REG_SUITE(RANK_TAG, RANK_T, DIST_TAG, DIST_E, REGIME_TAG, REGIME_E)                                  \
    BENCHMARK_TEMPLATE(BM_access, 2048, RANK_T, DIST_E, REGIME_E)                                            \
        ->Name("access/" RANK_TAG "/" DIST_TAG "/" REGIME_TAG "/" BYTE_WM_SIMD_NAME);                        \
    BENCHMARK_TEMPLATE(BM_access_dep, 2048, RANK_T, DIST_E, REGIME_E)                                        \
        ->Name("access_dep/" RANK_TAG "/" DIST_TAG "/" REGIME_TAG "/" BYTE_WM_SIMD_NAME);                    \
    BENCHMARK_TEMPLATE(BM_rank, 2048, RANK_T, DIST_E, REGIME_E)                                              \
        ->Name("rank/" RANK_TAG "/" DIST_TAG "/" REGIME_TAG "/" BYTE_WM_SIMD_NAME);                          \
    BENCHMARK_TEMPLATE(BM_rank_dep, 2048, RANK_T, DIST_E, REGIME_E)                                          \
        ->Name("rank_dep/" RANK_TAG "/" DIST_TAG "/" REGIME_TAG "/" BYTE_WM_SIMD_NAME);                      \
    BENCHMARK_TEMPLATE(BM_select, 2048, RANK_T, DIST_E, REGIME_E)                                            \
        ->Name("select/" RANK_TAG "/" DIST_TAG "/" REGIME_TAG "/" BYTE_WM_SIMD_NAME);                        \
    BENCHMARK_TEMPLATE(BM_inverse_select, 2048, RANK_T, DIST_E, REGIME_E)                                    \
        ->Name("inverse_select/" RANK_TAG "/" DIST_TAG "/" REGIME_TAG "/" BYTE_WM_SIMD_NAME);                \
    BENCHMARK_TEMPLATE(BM_range_min, 2048, RANK_T, DIST_E, REGIME_E, 64, 1024)                               \
        ->Name("range_min_short/" RANK_TAG "/" DIST_TAG "/" REGIME_TAG "/" BYTE_WM_SIMD_NAME);               \
    BENCHMARK_TEMPLATE(BM_range_min, 2048, RANK_T, DIST_E, REGIME_E, 16384, 65536)                           \
        ->Name("range_min_long/" RANK_TAG "/" DIST_TAG "/" REGIME_TAG "/" BYTE_WM_SIMD_NAME);                \
    BENCHMARK_TEMPLATE(BM_range_next, 2048, RANK_T, DIST_E, REGIME_E, 64, 1024)                              \
        ->Name("range_next_short/" RANK_TAG "/" DIST_TAG "/" REGIME_TAG "/" BYTE_WM_SIMD_NAME);              \
    BENCHMARK_TEMPLATE(BM_range_next, 2048, RANK_T, DIST_E, REGIME_E, 16384, 65536)                          \
        ->Name("range_next_long/" RANK_TAG "/" DIST_TAG "/" REGIME_TAG "/" BYTE_WM_SIMD_NAME);               \
    BENCHMARK_TEMPLATE(BM_backward_step, 2048, RANK_T, DIST_E, REGIME_E, 64, 1024)                           \
        ->Name("backward_step_short/" RANK_TAG "/" DIST_TAG "/" REGIME_TAG "/" BYTE_WM_SIMD_NAME);           \
    BENCHMARK_TEMPLATE(BM_backward_step, 2048, RANK_T, DIST_E, REGIME_E, 16384, 65536)                       \
        ->Name("backward_step_long/" RANK_TAG "/" DIST_TAG "/" REGIME_TAG "/" BYTE_WM_SIMD_NAME)

// Uniform synthetic baseline in both Hot (L2) and Cold (DRAM).
// Skewed / run-heavy workloads will be benchmarked separately on real data.
REG_SUITE("Bidir", byte_wm::detail::BidirectionalByteRank, "Uniform", Dist::Uniform, "Hot", Regime::Hot);
REG_SUITE("Bidir", byte_wm::detail::BidirectionalByteRank, "Uniform", Dist::Uniform, "Cold", Regime::Cold);
REG_SUITE("Compressed", byte_wm::detail::CompressedByteRank, "Uniform", Dist::Uniform, "Hot", Regime::Hot);
REG_SUITE("Compressed", byte_wm::detail::CompressedByteRank, "Uniform", Dist::Uniform, "Cold", Regime::Cold);

#undef REG_SUITE

// On-demand block size sweep (excluded from default CI filter via -sweep_bsize)
#define REG_BSIZE_SWEEP(BS)                                                                                  \
    BENCHMARK_TEMPLATE(BM_access, BS, byte_wm::detail::BidirectionalByteRank, Dist::Uniform, Regime::Hot)    \
        ->Name("sweep_bsize/access/Bidir/Uniform/Hot/B" #BS "/" BYTE_WM_SIMD_NAME);                          \
    BENCHMARK_TEMPLATE(BM_access, BS, byte_wm::detail::BidirectionalByteRank, Dist::Uniform, Regime::Cold)   \
        ->Name("sweep_bsize/access/Bidir/Uniform/Cold/B" #BS "/" BYTE_WM_SIMD_NAME);                         \
    BENCHMARK_TEMPLATE(BM_rank, BS, byte_wm::detail::BidirectionalByteRank, Dist::Uniform, Regime::Hot)      \
        ->Name("sweep_bsize/rank/Bidir/Uniform/Hot/B" #BS "/" BYTE_WM_SIMD_NAME);                            \
    BENCHMARK_TEMPLATE(BM_rank, BS, byte_wm::detail::BidirectionalByteRank, Dist::Uniform, Regime::Cold)     \
        ->Name("sweep_bsize/rank/Bidir/Uniform/Cold/B" #BS "/" BYTE_WM_SIMD_NAME);                           \
    BENCHMARK_TEMPLATE(BM_select, BS, byte_wm::detail::BidirectionalByteRank, Dist::Uniform, Regime::Hot)    \
        ->Name("sweep_bsize/select/Bidir/Uniform/Hot/B" #BS "/" BYTE_WM_SIMD_NAME);                          \
    BENCHMARK_TEMPLATE(BM_select, BS, byte_wm::detail::BidirectionalByteRank, Dist::Uniform, Regime::Cold)   \
        ->Name("sweep_bsize/select/Bidir/Uniform/Cold/B" #BS "/" BYTE_WM_SIMD_NAME)

REG_BSIZE_SWEEP(1024);
REG_BSIZE_SWEEP(2048);
REG_BSIZE_SWEEP(4096);

#undef REG_BSIZE_SWEEP

} // namespace

BENCHMARK_MAIN();
