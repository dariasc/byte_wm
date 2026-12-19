#include <byte_wm/byte_wm.hpp>
#include <byte_wm/wavelet_intersect.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <vector>

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::cerr << "Check failed: " << #cond << " at " << __FILE__ << ":" << __LINE__   \
                      << "\n";                                                                \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (false)

namespace {

template <size_t B_SIZE, template <size_t, size_t> class ByteRank = byte_wm::detail::PlainByteRank>
void test_differential(const std::vector<uint64_t>& input, const char* label) {
    std::cout << "Running differential test: " << label << " (n=" << input.size()
              << ", B_SIZE=" << B_SIZE << ")...\n";

    using WM = byte_wm::byte_wm<B_SIZE, ByteRank>;
    WM wm(input);
    const size_t n = input.size();
    CHECK(wm.size() == n);
    CHECK(wm.empty() == (n == 0));

    if (n == 0) {
        CHECK(wm.rank(0, 1) == 0);
        CHECK(wm.select(1, 1) == 0);
        CHECK(wm.range_count(0, 0, 1) == 0);
        CHECK(wm.range_minimum_query(0, 0) == 0);
        CHECK(wm.range_next_value(1, 0, 0) == 0);
        CHECK(wm.all_values_in_range(0, 0).empty());
        return;
    }

    // 1. Access operator[]
    for (size_t i = 0; i < n; ++i) {
        CHECK(wm[i] == input[i]);
    }

    // Build sorted reference for start_pos
    std::vector<uint64_t> sorted = input;
    std::sort(sorted.begin(), sorted.end());

    // Collect sample values (present and absent)
    std::vector<uint64_t> sample_vals;
    for (size_t i = 0; i < n; i += std::max<size_t>(1, n / 40)) {
        sample_vals.push_back(input[i]);
    }
    sample_vals.push_back(0);
    sample_vals.push_back(wm.max_val);
    if (wm.max_val < std::numeric_limits<uint64_t>::max()) {
        sample_vals.push_back(wm.max_val + 1);
    }

    for (uint64_t val : sample_vals) {
        if (val > wm.max_val) {
            CHECK(wm.start_pos(val) == n);
        } else if (wm.k_byte == 1) {
            size_t expected_start = static_cast<size_t>(
                std::lower_bound(sorted.begin(), sorted.end(), val) - sorted.begin());
            CHECK(wm.start_pos(val) == expected_start);
        } else {
            CHECK(wm.start_pos(val) <= n);
        }
    }

    // 2. Rank & Select
    std::vector<size_t> sample_positions = {0, 1, n / 3, n / 2, n - 1, n, n + 5};
    for (uint64_t val : sample_vals) {
        std::vector<size_t> occ_positions;
        for (size_t i = 0; i < n; ++i) {
            if (input[i] == val) occ_positions.push_back(i);
        }

        for (size_t pos : sample_positions) {
            size_t clamped = std::min(pos, n);
            size_t expected_rank = 0;
            for (size_t i = 0; i < clamped; ++i) {
                if (input[i] == val) ++expected_rank;
            }
            CHECK(wm.rank(pos, val) == expected_rank);
        }

        CHECK(wm.select(0, val) == n);
        for (size_t k = 1; k <= occ_positions.size(); ++k) {
            CHECK(wm.select(k, val) == occ_positions[k - 1]);
        }
        CHECK(wm.select(occ_positions.size() + 1, val) == n);
    }

    // 3. Inverse select
    for (size_t i = 0; i < n; i += std::max<size_t>(1, n / 100)) {
        auto [rnk, sym] = wm.inverse_select(i);
        CHECK(sym == input[i]);
        CHECK(rnk == wm.rank(i, sym));
    }

    // 4. select_next
    for (uint64_t val : sample_vals) {
        size_t total_occ = wm.rank(n, val);
        for (size_t pos : {size_t(0), size_t(1), n / 4, n / 2, n}) {
            size_t r = wm.rank(pos, val);
            auto [next_pos, next_r] = wm.select_next(pos, val, total_occ);
            auto [interp_pos, interp_r] = wm.select_next_interp(pos, val, total_occ);
            if (r + 1 > total_occ || val > wm.max_val) {
                CHECK(next_pos == 0 && next_r == 0);
                CHECK(interp_pos == 0 && interp_r == 0);
            } else {
                CHECK(next_r == r);
                CHECK(next_pos == wm.select(r + 1, val));
                CHECK(interp_r == r && interp_pos == next_pos);
            }
        }
    }

    // 5. Range queries on intervals
    std::vector<std::pair<size_t, size_t>> intervals = {
        {0, 0},
        {0, std::min<size_t>(4, n - 1)},
        {n / 4, std::min(n - 1, n / 4 + 25)},
        {n / 3, std::min(n - 1, (2 * n) / 3)},
        {std::max<size_t>(1, n) - 1, n - 1},
        {0, n - 1}
    };

    for (const auto& [l, r] : intervals) {
        if (l > r || l >= n) continue;

        std::set<uint64_t> distinct;
        for (size_t i = l; i <= r; ++i) {
            distinct.insert(input[i]);
        }
        std::vector<uint64_t> expected_all(distinct.begin(), distinct.end());

        // all_values_in_range
        CHECK(wm.all_values_in_range(l, r) == expected_all);

        // for_each_value_in_range_with_ranks
        {
            std::vector<uint64_t> wr_vals;
            wm.for_each_value_in_range_with_ranks(l, r, [&](uint64_t v, uint64_t rl, uint64_t rr) {
                wr_vals.push_back(v);
                auto bs = wm.backward_step(l, r, v);
                CHECK(rl == bs.first && rr == bs.second);
                return true;
            });
            CHECK(wr_vals == expected_all);
        }

        // for_each_value_in_range early stop
        if (expected_all.size() >= 2) {
            std::vector<uint64_t> prefix_vals;
            bool stopped = !wm.for_each_value_in_range(l, r, [&](uint64_t v) {
                prefix_vals.push_back(v);
                return prefix_vals.size() < 2;
            });
            CHECK(stopped);
            CHECK(prefix_vals.size() == 2);
            CHECK(prefix_vals[0] == expected_all[0]);
            CHECK(prefix_vals[1] == expected_all[1]);
        }

        // range_minimum_query (stateless and cached)
        byte_wm::leap_cache cache;
        CHECK(wm.range_minimum_query(l, r) == expected_all.front());
        CHECK(wm.range_minimum_query(l, r, cache) == expected_all.front());

        // range_count and backward_step
        for (uint64_t val : sample_vals) {
            size_t cnt = 0;
            for (size_t i = l; i <= r; ++i) {
                if (input[i] == val) ++cnt;
            }
            CHECK(wm.range_count(l, r, val) == cnt);

            auto bs = wm.backward_step(l, r, val);
            if (cnt == 0) {
                CHECK(bs.first > bs.second);
            } else {
                size_t expected_l = wm.rank(l, val);
                size_t expected_r = expected_l + cnt - 1;
                CHECK(bs.first == expected_l && bs.second == expected_r);
            }
        }

        // range_next_value (stateless and cached monotonic sweep, for positive values)
        if (*distinct.begin() > 0) {
            cache.reset();
            uint64_t x = 1;
            size_t idx = 0;
            while (true) {
                uint64_t stat_ans = wm.range_next_value(x, l, r);
                uint64_t cach_ans = (x == 1) ? wm.range_minimum_query(l, r, cache)
                                             : wm.range_next_value(x, l, r, cache);
                if (idx < expected_all.size()) {
                    CHECK(stat_ans == expected_all[idx]);
                    CHECK(cach_ans == expected_all[idx]);
                    auto bs_stat = wm.backward_step(l, r, stat_ans);
                    auto bs_cach = wm.backward_step(l, r, stat_ans, cache);
                    CHECK(bs_stat == bs_cach);
                    x = stat_ans + 1;
                    ++idx;
                } else {
                    CHECK(stat_ans == 0);
                    CHECK(cach_ans == 0);
                    break;
                }
            }
        }
    }

    // 5b. Batch range_next_value differential check & wavelet_intersect check
    if (n >= 16) {
        constexpr size_t K = 4;
        const WM* wms[K] = {&wm, &wm, &wm, &wm};
        size_t ls[K] = {0, n / 5, n / 3, n / 2};
        size_t rs[K] = {std::min(n - 1, ls[0] + 10), std::min(n - 1, ls[1] + 50),
                        std::min(n - 1, ls[2] + 100), n - 1};
        for (uint64_t x : sample_vals) {
            uint64_t batch_out[K]{};
            WM::range_next_value_batch(wms, ls, rs, x, batch_out, K);
            for (size_t i = 0; i < K; ++i) {
                CHECK(batch_out[i] == wm.range_next_value(x, ls[i], rs[i]));
            }

            std::pair<size_t, size_t> bs_out[K]{};
            uint64_t xs[K] = {x, x, x, x};
            WM::backward_step_batch(wms, ls, rs, xs, bs_out, K);
            for (size_t i = 0; i < K; ++i) {
                auto exp_bs = wm.backward_step(ls[i], rs[i], x);
                if (exp_bs.first > exp_bs.second) {
                    CHECK(bs_out[i].first > bs_out[i].second);
                } else {
                    CHECK(bs_out[i] == exp_bs);
                }
            }
        }

        // Parallel wavelet intersection for k = 1, 2, 3, 4
        byte_wm::wavelet_intersect_workspace ws;
        for (size_t k_int = 1; k_int <= K; ++k_int) {
            uint64_t il[K], ir[K];
            std::set<uint64_t> expected_inter;
            for (size_t i = 0; i < k_int; ++i) {
                il[i] = ls[i];
                ir[i] = rs[i];
                std::set<uint64_t> cur_set;
                for (size_t p = il[i]; p <= ir[i]; ++p) cur_set.insert(input[p]);
                if (i == 0) {
                    expected_inter = std::move(cur_set);
                } else {
                    std::set<uint64_t> next_inter;
                    std::set_intersection(expected_inter.begin(), expected_inter.end(),
                                          cur_set.begin(), cur_set.end(),
                                          std::inserter(next_inter, next_inter.begin()));
                    expected_inter = std::move(next_inter);
                }
            }
            std::vector<uint64_t> exp_vec(expected_inter.begin(), expected_inter.end());

            std::vector<uint64_t> got_vals;
            byte_wm::for_each_wavelet_intersect(wms, il, ir, k_int, ws, [&](uint64_t v) {
                got_vals.push_back(v);
                return true;
            });
            CHECK(got_vals == exp_vec);

            std::vector<uint64_t> got_wr_vals;
            byte_wm::for_each_wavelet_intersect_with_ranks(
                wms, il, ir, k_int, ws,
                [&](uint64_t v, const uint64_t* rls, const uint64_t* rrs) {
                    got_wr_vals.push_back(v);
                    for (size_t i = 0; i < k_int; ++i) {
                        auto bs = wm.backward_step(il[i], ir[i], v);
                        CHECK(rls[i] == bs.first && rrs[i] == bs.second);
                    }
                    return true;
                });
            CHECK(got_wr_vals == exp_vec);
        }
    }

    // 6. Serialization round-trip
    std::stringstream ss;
    auto written = wm.serialize(ss);
    CHECK(written > 0);
    CHECK(wm.size_in_bytes() >= written);

    WM loaded;
    loaded.load(ss);
    CHECK(loaded.size() == wm.size());
    CHECK(loaded.k_byte == wm.k_byte);
    CHECK(loaded.max_val == wm.max_val);
    for (size_t i = 0; i < n; ++i) {
        CHECK(loaded[i] == input[i]);
    }
    for (uint64_t val : sample_vals) {
        CHECK(loaded.select(1, val) == wm.select(1, val));
        size_t total_occ = wm.rank(n, val);
        if (total_occ > 0) {
            CHECK(loaded.select(total_occ, val) == wm.select(total_occ, val));
        }
        CHECK(loaded.select(total_occ + 1, val) == n);
    }
}

void test_random_cases() {
    std::mt19937_64 rng(123456);

    // 1-byte alphabet
    {
        std::vector<uint64_t> v(5000);
        std::uniform_int_distribution<uint64_t> dist(1, 255);
        for (auto& x : v) x = dist(rng);
        test_differential<2048>(v, "1-byte random");
        test_differential<512>(v, "1-byte random small block");
        test_differential<4096, byte_wm::detail::CompressedByteRank>(v, "1-byte random compressed");
    }

    // 2-byte alphabet (skewed + uniform to exercise compressed modes)
    {
        std::vector<uint64_t> v(5000);
        std::uniform_int_distribution<uint64_t> dist(1, 60000);
        for (auto& x : v) x = dist(rng);
        test_differential<2048>(v, "2-byte random");
        test_differential<4096, byte_wm::detail::CompressedByteRank>(v, "2-byte random compressed");
    }

    // 2-byte skewed / run-heavy (exercises RLE, palette, bitplane, constant modes)
    {
        std::vector<uint64_t> v;
        v.reserve(10000);
        for (int i = 0; i < 4096; ++i) v.push_back(42); // constant block
        for (int i = 0; i < 4096; ++i) v.push_back((i % 3 == 0) ? 1000 : ((i % 3 == 1) ? 1001 : 1002)); // palette/bitplane
        for (int i = 0; i < 1808; ++i) v.push_back(256 + (i / 16)); // run-heavy
        test_differential<2048>(v, "2-byte skewed");
        test_differential<4096, byte_wm::detail::CompressedByteRank>(v, "2-byte skewed compressed");
    }

    // 4-byte alphabet
    {
        std::vector<uint64_t> v(5000);
        std::uniform_int_distribution<uint64_t> dist(1, 1000000000ULL);
        for (auto& x : v) x = dist(rng);
        test_differential<2048>(v, "4-byte random");
        test_differential<4096, byte_wm::detail::CompressedByteRank>(v, "4-byte random compressed");
    }

    // 8-byte alphabet (including large 64-bit values)
    {
        std::vector<uint64_t> v(3000);
        std::uniform_int_distribution<uint64_t> dist(1, std::numeric_limits<uint64_t>::max() - 1);
        for (auto& x : v) x = dist(rng);
        test_differential<2048>(v, "8-byte random");
        test_differential<4096, byte_wm::detail::CompressedByteRank>(v, "8-byte random compressed");
    }
}

void test_multi_superblock_select_impl(const std::vector<uint64_t>& v,
                                       const std::vector<uint64_t>& check_vals,
                                       const char* label) {
    (void)label;
    using WM_Plain = byte_wm::byte_wm<2048, byte_wm::detail::PlainByteRank>;
    using WM_Comp = byte_wm::byte_wm<2048, byte_wm::detail::CompressedByteRank>;
    WM_Plain plain(v);
    WM_Comp comp(v);

    // Verify serialize/load preserves select sample tables
    std::stringstream ssp, ssc;
    plain.serialize(ssp);
    comp.serialize(ssc);
    WM_Plain plain_loaded;
    WM_Comp comp_loaded;
    plain_loaded.load(ssp);
    comp_loaded.load(ssc);

    for (uint64_t val : check_vals) {
        std::vector<size_t> pos;
        for (size_t i = 0; i < v.size(); ++i) {
            if (v[i] == val) pos.push_back(i);
        }
        CHECK(plain.select(0, val) == v.size());
        CHECK(comp.select(0, val) == v.size());
        CHECK(plain_loaded.select(0, val) == v.size());
        CHECK(comp_loaded.select(0, val) == v.size());
        CHECK(plain.select(pos.size() + 1, val) == v.size());
        CHECK(comp.select(pos.size() + 1, val) == v.size());
        CHECK(plain_loaded.select(pos.size() + 1, val) == v.size());
        CHECK(comp_loaded.select(pos.size() + 1, val) == v.size());
        if (pos.empty()) continue;

        // Check first, last, sample boundaries (255, 256, 257, 511, 512), and evenly spaced occurrences
        std::vector<size_t> idxs = {0, pos.size() - 1};
        for (size_t b : {size_t(1), size_t(254), size_t(255), size_t(256), size_t(257),
                         size_t(511), size_t(512), size_t(513)}) {
            if (b < pos.size()) idxs.push_back(b);
        }
        size_t step = std::max<size_t>(1, pos.size() / 64);
        for (size_t idx = 0; idx < pos.size(); idx += step) idxs.push_back(idx);
        for (size_t idx : idxs) {
            CHECK(plain.select(idx + 1, val) == pos[idx]);
            CHECK(comp.select(idx + 1, val) == pos[idx]);
            CHECK(plain_loaded.select(idx + 1, val) == pos[idx]);
            CHECK(comp_loaded.select(idx + 1, val) == pos[idx]);
        }
    }
}

void test_multi_superblock_select() {
    constexpr size_t N = 200000; // > 3 superblocks at S_SIZE = 65536
    std::mt19937_64 rng(0xcafebabeULL);

    // 1. Uniform 1-byte across 3+ superblocks
    {
        std::vector<uint64_t> v(N);
        std::uniform_int_distribution<uint64_t> dist(1, 255);
        for (auto& x : v) x = dist(rng);
        test_multi_superblock_select_impl(v, {0, 1, 2, 3, 42, 200, 1000}, "multi-sb uniform 1-byte");
    }

    // 2. Heavily skewed/clustered 1-byte (exact multiples of 256, sb boundaries, huge gaps)
    {
        std::vector<uint64_t> v(N, 42);
        for (size_t i = 0; i < 4000; ++i) v[i] = 1;            // front-loaded
        for (size_t i = N - 4000; i < N; ++i) v[i] = 1;        // back-loaded (huge gap in middle)
        for (size_t i = 0; i < 3000; ++i) v[i] = 2;            // entirely in sb 0
        for (size_t i = N - 3000; i < N; ++i) v[i] = 3;        // entirely in last sb
        v[N / 2] = 2;                                          // single outlier far away
        v[10] = 3;                                             // single outlier at start
        for (size_t i = 0; i < N; i += 777) v[i] = 200;        // sparse uniform across all sbs
        for (size_t i = 0; i < 256; ++i) v[63488 + i] = 77;    // exact multiple of 256 in block 31 of sb 0
        for (size_t i = 0; i < 257; ++i) v[130000 + i] = 78;   // 257 occurrences crossing sb 1->2
        test_multi_superblock_select_impl(v, {0, 1, 2, 3, 42, 77, 78, 200, 1000}, "multi-sb clustered");
    }

    // 3. Multi-byte (2-byte and 4-byte) exercising select_in_range (same-block & multi-block) and compressed modes
    {
        std::vector<uint64_t> v(N);
        std::uniform_int_distribution<uint64_t> dist(1, 50000);
        for (auto& x : v) x = dist(rng);
        for (size_t i = 0; i < 10000; ++i) v[i * 19] = 0x1234;           // dense (> B_SIZE)
        for (size_t i = 0; i < 256; ++i) v[500 + i * 500] = 0x1235;      // exact 256 occurrences
        for (size_t i = 0; i < 3000; ++i) v[65536 + i] = 0x0500 + (i % 3); // TOP3/CONST compressed blocks
        for (size_t i = 0; i < 4096; ++i) v[131072 + i] = 0x0600 + (i / 64); // SOARLE compressed blocks
        test_multi_superblock_select_impl(
            v, {0, 1, 0x1234, 0x1235, 0x0500, 0x0501, 0x0502, 0x0600, 0x0610, 49999, 60000},
            "multi-sb 2-byte mixed");
    }
    {
        std::vector<uint64_t> v(N);
        std::uniform_int_distribution<uint64_t> dist(1, 100000000ULL);
        for (auto& x : v) x = dist(rng);
        for (size_t i = 0; i < 5000; ++i) v[i * 37] = 0x01020304ULL;     // dense 4-byte
        for (size_t i = 0; i < 10; ++i) v[100 + i * 10000] = 0x01020305ULL; // sparse 4-byte (select_in_range fast path)
        test_multi_superblock_select_impl(
            v, {0, v[0], v[N / 2], v[N - 1], 0x01020304ULL, 0x01020305ULL, 0x01020306ULL},
            "multi-sb 4-byte");
    }
}

} // namespace

int main() {
    test_differential<2048>({}, "empty");
    test_differential<2048>({42}, "single element");
    test_differential<2048>({0, 0, 0, 0, 0}, "all zeros");
    test_differential<2048>({1, 2, 3, 4, 5, 6, 7, 8}, "small increasing");
    test_random_cases();
    test_multi_superblock_select();

    std::cout << "All byte_wm tests passed!\n";
    return 0;
}
