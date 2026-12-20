#include <benchmark/benchmark.h>
#include <byte_wm/byte_wm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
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

std::vector<uint64_t> load_or_generate_data(size_t target_n, int k_byte, Dist /*dist*/, Regime regime, uint64_t seed = 42) {
    if (const char* path = std::getenv("BYTE_WM_DATA_FILE"); path && *path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            throw std::runtime_error(std::string("Failed to open BYTE_WM_DATA_FILE: ") + path);
        }
        const size_t total = static_cast<size_t>(ifs.tellg()) / sizeof(uint32_t);
        if (total == 0) {
            throw std::runtime_error(std::string("Empty BYTE_WM_DATA_FILE: ") + path);
        }
        const size_t count = (regime == Regime::Hot) ? std::min(target_n, total) : total;
        const size_t start = (regime == Regime::Hot && total > count) ? (total - count) / 2 : 0;
        ifs.seekg(static_cast<std::streamoff>(start * sizeof(uint32_t)));
        std::vector<uint32_t> raw(count);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(count * sizeof(uint32_t)));
        std::vector<uint64_t> data(count);
        for (size_t i = 0; i < count; ++i) data[i] = raw[i];
        return data;
    }

    std::mt19937_64 rng(seed);
    const uint64_t max_v = (k_byte == 8) ? (1ULL << 60) : ((1ULL << (k_byte * 8)) - 1);
    std::vector<uint64_t> data(target_n);

    std::uniform_int_distribution<uint64_t> val_dist(1, max_v);
    for (size_t i = 0; i < target_n; ++i) data[i] = val_dist(rng);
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
    // Position of each val_pool[i] in data so BM_backward_step can anchor intervals containing val
    std::vector<size_t> val_pos;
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
    auto data = load_or_generate_data(regime_n(regime), 4, dist, regime);
    inst->n = data.size();
    inst->wm.build(data);
    inst->bytes_per_elem = static_cast<double>(inst->wm.size_in_bytes()) / static_cast<double>(inst->n);

    constexpr size_t POOL_SIZE = 8192;
    inst->val_pool.resize(POOL_SIZE);
    inst->val_pos.resize(POOL_SIZE);
    inst->val_count.resize(POOL_SIZE);
    uint64_t rng = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < POOL_SIZE; ++i) {
        size_t pos = splitmix64(rng) % inst->n;
        uint64_t v = data[pos];
        inst->val_pool[i] = v;
        inst->val_pos[i] = pos;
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
        size_t p = (h >> 32) & mask;
        size_t pos = inst.val_pos[p];
        size_t off = (h >> 16) % len;
        size_t l = (pos > off) ? (pos - off) : 0;
        if (l + len > n) l = (n > len) ? (n - len) : 0;
        uint64_t val = inst.val_pool[p];
        auto res = inst.wm.backward_step(l, l + len - 1, val);
        benchmark::DoNotOptimize(res);
    }
    state.counters["bytes_per_elem"] = inst.bytes_per_elem;
}

template <size_t B_SIZE, template <size_t, size_t> class ByteRank, Dist D, Regime R>
void BM_leap_cached(benchmark::State& state) {
    const auto& inst = get_instance<B_SIZE, ByteRank>(D, R);
    prepare_regime(inst.wm, inst.n, R);
    uint64_t rng = 0xaaaaaaaaaaaaaaaaULL;
    const size_t n = inst.n;
    const size_t min_len = std::min<size_t>(16384, n);
    const size_t max_len = std::min<size_t>(65536, n);
    const size_t span = std::max<size_t>(1, max_len - min_len);

    byte_wm::leap_cache cache;
    size_t cur_l = 0, cur_r = 0;
    uint64_t cur_val = 0;
    uint32_t step = 0;

    for (auto _ : state) {
        uint64_t h = splitmix64(rng);
        if ((step & 7U) == 0 || cur_val == 0) {
            size_t len = min_len + (h % span);
            cur_l = (n > len) ? ((h >> 16) % (n - len)) : 0;
            cur_r = cur_l + len - 1;
            cur_val = inst.wm.range_minimum_query(cur_l, cur_r, cache);
        } else {
            uint64_t target = cur_val + 1 + ((h >> 32) & 0xFFU);
            cur_val = inst.wm.range_next_value(target, cur_l, cur_r, cache);
        }
        if (cur_val != 0) {
            auto bs = inst.wm.backward_step(cur_l, cur_r, cur_val, cache);
            benchmark::DoNotOptimize(bs);
        }
        benchmark::DoNotOptimize(cur_val);
        ++step;
    }
    state.counters["bytes_per_elem"] = inst.bytes_per_elem;
}

template <size_t B_SIZE, template <size_t, size_t> class ByteRank, Dist D, Regime R>
void register_suite(const std::string& rank_tag, const std::string& dist_tag, const std::string& regime_tag) {
    const std::string suffix = "/" + rank_tag + "/" + dist_tag + "/" + regime_tag + "/" + BYTE_WM_SIMD_NAME;
    benchmark::RegisterBenchmark(("access" + suffix).c_str(), BM_access<B_SIZE, ByteRank, D, R>);
    benchmark::RegisterBenchmark(("access_dep" + suffix).c_str(), BM_access_dep<B_SIZE, ByteRank, D, R>);
    benchmark::RegisterBenchmark(("rank" + suffix).c_str(), BM_rank<B_SIZE, ByteRank, D, R>);
    benchmark::RegisterBenchmark(("rank_dep" + suffix).c_str(), BM_rank_dep<B_SIZE, ByteRank, D, R>);
    benchmark::RegisterBenchmark(("select" + suffix).c_str(), BM_select<B_SIZE, ByteRank, D, R>);
    benchmark::RegisterBenchmark(("inverse_select" + suffix).c_str(), BM_inverse_select<B_SIZE, ByteRank, D, R>);
    benchmark::RegisterBenchmark(("range_min_short" + suffix).c_str(), BM_range_min<B_SIZE, ByteRank, D, R, 64, 1024>);
    benchmark::RegisterBenchmark(("range_min_long" + suffix).c_str(), BM_range_min<B_SIZE, ByteRank, D, R, 16384, 65536>);
    benchmark::RegisterBenchmark(("range_next_short" + suffix).c_str(), BM_range_next<B_SIZE, ByteRank, D, R, 64, 1024>);
    benchmark::RegisterBenchmark(("range_next_long" + suffix).c_str(), BM_range_next<B_SIZE, ByteRank, D, R, 16384, 65536>);
    benchmark::RegisterBenchmark(("backward_step_short" + suffix).c_str(), BM_backward_step<B_SIZE, ByteRank, D, R, 64, 1024>);
    benchmark::RegisterBenchmark(("backward_step_long" + suffix).c_str(), BM_backward_step<B_SIZE, ByteRank, D, R, 16384, 65536>);
    benchmark::RegisterBenchmark(("leap_cached" + suffix).c_str(), BM_leap_cached<B_SIZE, ByteRank, D, R>);
}

template <size_t BS>
void register_bsize_sweep(const std::string& dist_tag) {
    const std::string bs = "B" + std::to_string(BS);
    const std::string hot_sfx = "/Plain/" + dist_tag + "/Hot/" + bs + "/" + BYTE_WM_SIMD_NAME;
    const std::string cold_sfx = "/Plain/" + dist_tag + "/Cold/" + bs + "/" + BYTE_WM_SIMD_NAME;
    benchmark::RegisterBenchmark(("sweep_bsize/access" + hot_sfx).c_str(), BM_access<BS, byte_wm::detail::PlainByteRank, Dist::Uniform, Regime::Hot>);
    benchmark::RegisterBenchmark(("sweep_bsize/access" + cold_sfx).c_str(), BM_access<BS, byte_wm::detail::PlainByteRank, Dist::Uniform, Regime::Cold>);
    benchmark::RegisterBenchmark(("sweep_bsize/rank" + hot_sfx).c_str(), BM_rank<BS, byte_wm::detail::PlainByteRank, Dist::Uniform, Regime::Hot>);
    benchmark::RegisterBenchmark(("sweep_bsize/rank" + cold_sfx).c_str(), BM_rank<BS, byte_wm::detail::PlainByteRank, Dist::Uniform, Regime::Cold>);
    benchmark::RegisterBenchmark(("sweep_bsize/select" + hot_sfx).c_str(), BM_select<BS, byte_wm::detail::PlainByteRank, Dist::Uniform, Regime::Hot>);
    benchmark::RegisterBenchmark(("sweep_bsize/select" + cold_sfx).c_str(), BM_select<BS, byte_wm::detail::PlainByteRank, Dist::Uniform, Regime::Cold>);
}

} // namespace

int main(int argc, char** argv) {
    const char* data_file = std::getenv("BYTE_WM_DATA_FILE");
    const bool has_file = (data_file && *data_file);

    std::string dist_tag = "Uniform";
    if (const char* ds = std::getenv("BYTE_WM_DATASET"); ds && *ds) {
        dist_tag = ds;
    } else if (has_file) {
        dist_tag = "Custom";
    }

    if (!has_file) {
        register_suite<2048, byte_wm::detail::PlainByteRank, Dist::Uniform, Regime::Hot>("Plain", dist_tag, "Hot");
    }
    register_suite<2048, byte_wm::detail::PlainByteRank, Dist::Uniform, Regime::Cold>("Plain", dist_tag, "Cold");
    if (!has_file) {
        register_suite<2048, byte_wm::detail::CompressedByteRank, Dist::Uniform, Regime::Hot>("Compressed", dist_tag, "Hot");
    }
    register_suite<2048, byte_wm::detail::CompressedByteRank, Dist::Uniform, Regime::Cold>("Compressed", dist_tag, "Cold");

    if (!has_file) {
        register_bsize_sweep<1024>(dist_tag);
        register_bsize_sweep<2048>(dist_tag);
        register_bsize_sweep<4096>(dist_tag);
    }

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
