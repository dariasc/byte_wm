#include <benchmark/benchmark.h>
#include <sdsl/construct.hpp>
#include <sdsl/int_vector.hpp>
#include <sdsl/wavelet_trees.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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
        return env_size_t("BYTE_WM_HOT_N", 32768);
    }
    return env_size_t("BYTE_WM_COLD_N", 50000000);
}

void thrash_caches() {
    static const size_t thrash_bytes = env_size_t("BYTE_WM_THRASH_MB", 128) * 1024ULL * 1024ULL;
    static std::vector<uint64_t> scratch;
    if (scratch.size() * sizeof(uint64_t) < thrash_bytes) {
        scratch.resize(thrash_bytes / sizeof(uint64_t), 0);
    }
    static uint64_t token = 1;
    ++token;
    for (size_t i = 0; i < scratch.size(); i += 8) {
        scratch[i] = token + i;
    }
    benchmark::DoNotOptimize(scratch.data());
    benchmark::ClobberMemory();
}

// Identical distribution/file loading and seed to bench/gbench_byte_wm.cpp
sdsl::int_vector<32> load_or_generate_data(size_t target_n, Regime regime, uint64_t seed = 42) {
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
        sdsl::int_vector<32> data(count);
        for (size_t i = 0; i < count; ++i) data[i] = raw[i];
        return data;
    }

    std::mt19937_64 rng(seed);
    constexpr uint64_t max_v = (1ULL << 32) - 1;
    sdsl::int_vector<32> data(target_n);
    std::uniform_int_distribution<uint64_t> val_dist(1, max_v);
    for (size_t i = 0; i < target_n; ++i) {
        data[i] = val_dist(rng);
    }
    return data;
}

struct BuiltInstance {
    Regime regime{};
    size_t n = 0;
    sdsl::wm_int<> wm;
    std::vector<uint64_t> val_pool;
    std::vector<uint64_t> val_count;
    double bytes_per_elem = 0.0;
};

const BuiltInstance& get_instance(Regime regime) {
    static std::unique_ptr<BuiltInstance> cached;
    if (cached && cached->regime == regime) {
        return *cached;
    }
    cached.reset();

    auto inst = std::make_unique<BuiltInstance>();
    inst->regime = regime;
    auto data = load_or_generate_data(regime_n(regime), regime);
    inst->n = data.size();
    sdsl::construct_im(inst->wm, data);
    inst->bytes_per_elem =
        static_cast<double>(sdsl::size_in_bytes(inst->wm)) / static_cast<double>(inst->n);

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

void prepare_regime(const sdsl::wm_int<>& wm, size_t n, Regime regime) {
    if (regime == Regime::Cold) {
        thrash_caches();
    } else {
        uint64_t acc = 0;
        uint64_t rng = 0xfeedfaceULL;
        const size_t warm_iters = std::min<size_t>(n, 4096);
        for (size_t i = 0; i < warm_iters; ++i) {
            acc += wm[splitmix64(rng) % n];
        }
        benchmark::DoNotOptimize(acc);
    }
}

template <Regime R>
void BM_access(benchmark::State& state) {
    const auto& inst = get_instance(R);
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

template <Regime R>
void BM_access_dep(benchmark::State& state) {
    const auto& inst = get_instance(R);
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

template <Regime R>
void BM_rank(benchmark::State& state) {
    const auto& inst = get_instance(R);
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

template <Regime R>
void BM_rank_dep(benchmark::State& state) {
    const auto& inst = get_instance(R);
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

template <Regime R>
void BM_select(benchmark::State& state) {
    const auto& inst = get_instance(R);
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

template <Regime R>
void BM_inverse_select(benchmark::State& state) {
    const auto& inst = get_instance(R);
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

template <Regime R>
void register_sdsl(const std::string& dist_tag, const std::string& regime_tag) {
    const std::string suffix = "/sdsl_wm_int/" + dist_tag + "/" + regime_tag;
    benchmark::RegisterBenchmark(("access" + suffix).c_str(), BM_access<R>);
    benchmark::RegisterBenchmark(("access_dep" + suffix).c_str(), BM_access_dep<R>);
    benchmark::RegisterBenchmark(("rank" + suffix).c_str(), BM_rank<R>);
    benchmark::RegisterBenchmark(("rank_dep" + suffix).c_str(), BM_rank_dep<R>);
    benchmark::RegisterBenchmark(("select" + suffix).c_str(), BM_select<R>);
    benchmark::RegisterBenchmark(("inverse_select" + suffix).c_str(), BM_inverse_select<R>);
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
        register_sdsl<Regime::Hot>(dist_tag, "Hot");
    }
    register_sdsl<Regime::Cold>(dist_tag, "Cold");

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return 0;
}
