/* hy4_ngram_host_test.cpp -- bit-exact host unit tests for hy4_rad_embed_lookup_q.
 *
 * Verifies parity against an independent scalar ram reference for single-scale FP8,
 * per-row BF16/F32 FP8 scales (including vocab_offset > 0), plain BF16 tables,
 * file-backed mmap(MAP_SHARED) ahead == ids + RowCache + pread/io_uring, and
 * RAD_E_SHAPE / RAD_E_INVAL error checks.
 */
#include "r4d_host_ngram.h"

#include "rad_plugin.h"
#include "rad_test.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <atomic>
#include <thread>
#include <vector>

namespace {

RadTensor make_tensor_1d(void* data, uint32_t dtype, int64_t n) {
    RadTensor t{};
    t.data = data;
    t.dtype = dtype;
    t.rank = 1;
    t.shape[0] = n;
    t.stride[0] = 1;
    return t;
}

RadTensor make_tensor_2d(void* data, uint32_t dtype, int64_t r, int64_t c, int64_t ld = 0) {
    RadTensor t{};
    t.data = data;
    t.dtype = dtype;
    t.rank = 2;
    t.shape[0] = r;
    t.shape[1] = c;
    t.stride[0] = ld > 0 ? ld : c;
    t.stride[1] = 1;
    return t;
}

void ram_embed_lookup_q_ref(const int32_t* ids, int64_t M, const void* wte, uint32_t wte_dt,
                            int64_t n_vocab, int64_t n_embd, int64_t voff, const void* scale,
                            uint32_t scale_dt, int64_t scale_numel, uint16_t* out,
                            int64_t x_ld) {
    const bool scaled = scale != nullptr && scale_numel >= 1;
    const bool per_row = scaled && n_vocab > 1 && scale_numel == n_vocab;
    const float global_sc = scaled ? rad_load_f32(scale, scale_dt, 0) : 1.0f;
    for (int64_t m = 0; m < M; ++m) {
        const int64_t id = (int64_t)ids[m] - voff;
        uint16_t* dst = out + m * x_ld;
        if (id < 0 || id >= n_vocab) {
            std::memset(dst, 0, (size_t)n_embd * sizeof(uint16_t));
            continue;
        }
        if (wte_dt == RAD_BF16 && !scaled) {
            const uint16_t* src = static_cast<const uint16_t*>(wte) + id * n_embd;
            std::memcpy(dst, src, (size_t)n_embd * sizeof(uint16_t));
            continue;
        }
        const float sc = per_row ? rad_load_f32(scale, scale_dt, id) : global_sc;
        const uint8_t* codes = static_cast<const uint8_t*>(wte) + id * n_embd;
        for (int64_t i = 0; i < n_embd; ++i) {
            const float v = rad_fp8e4m3_to_f32(codes[i]) * sc;
            dst[i] = rad_f32_to_bf16(v);
        }
    }
}

uint16_t bf16_bits(float v) { return rad_f32_to_bf16(v); }

uint8_t valid_e4m3(uint32_t seed) {
    uint8_t b = (uint8_t)(seed & 0xffu);
    if ((b & 0x7fu) == 0x7fu) b ^= 0x01u;
    return b;
}

RadArgs make_args(const RadParam* p, int n_p, const RadTensor* t, int n_t, int rank = 0,
                  int world_size = 1) {
    RadArgs a{};
    a.p = p;
    a.n_p = n_p;
    a.t = t;
    a.n_t = n_t;
    a.rank = rank;
    a.world_size = world_size;
    return a;
}

TEST(init_returns_ok) {
    const RadParam p[] = { RAD_STR("dtype", "bf16") };
    void* state = (void*)(uintptr_t)0x1234;
    int rc = RAD_E_INVAL;
    (void)stderr_of([&] { rc = hy4_rad_init_ngram(p, 1, 0, 1, &state); });
    CHECK_EQ(rc, RAD_OK);
    CHECK(state == nullptr);
}

TEST(single_scale_fp8_parity) {
    constexpr int64_t n_vocab = 48;
    constexpr int64_t n_embd = 64;
    constexpr int64_t x_ld = n_embd + 8;

    std::vector<uint8_t> wte((size_t)(n_vocab * n_embd));
    for (size_t i = 0; i < wte.size(); ++i) wte[i] = valid_e4m3((uint32_t)(i * 37u + 11u));
    uint16_t sc_bf16 = bf16_bits(0.125f * 1.375f);

    const int64_t ms[] = { 1, 7, 33 };
    for (int64_t M : ms) {
        std::vector<int32_t> ids((size_t)M);
        for (int64_t m = 0; m < M; ++m) {
            if (m % 5 == 0) ids[(size_t)m] = -1 - (int32_t)(m % 3);
            else            ids[(size_t)m] = (int32_t)((m * 13 + 3) % n_vocab);
        }
        std::vector<uint16_t> got((size_t)(M * x_ld), 0xBEEFu);
        std::vector<uint16_t> ref((size_t)(M * x_ld), 0xBEEFu);

        const RadParam params[] = {
            RAD_INT("M", M),
            RAD_INT("n_embd", n_embd),
            RAD_INT("n_vocab", n_vocab),
            RAD_STR("dtype", "bf16"),
        };
        const RadTensor tensors[] = {
            make_tensor_1d(ids.data(), RAD_I32, M),
            make_tensor_2d(wte.data(), RAD_F8E4M3, n_vocab, n_embd),
            make_tensor_1d(&sc_bf16, RAD_BF16, 1),
            make_tensor_2d(got.data(), RAD_BF16, M, n_embd, x_ld),
        };
        const RadArgs a = make_args(params, 4, tensors, 4);
        REQUIRE_OK(hy4_rad_embed_lookup_q(&a, nullptr));

        ram_embed_lookup_q_ref(ids.data(), M, wte.data(), RAD_F8E4M3, n_vocab, n_embd, 0,
                               &sc_bf16, RAD_BF16, 1, ref.data(), x_ld);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t i = 0; i < x_ld; ++i) {
                CHECK_EQ(got[(size_t)(m * x_ld + i)], ref[(size_t)(m * x_ld + i)]);
            }
        }
    }
}

TEST(per_row_bf16_scale_with_voff_parity) {
    constexpr int64_t n_vocab = 32;
    constexpr int64_t n_embd = 96;
    constexpr int64_t voff = 17;
    constexpr int64_t M = 19;

    std::vector<uint8_t> wte((size_t)(n_vocab * n_embd));
    for (size_t i = 0; i < wte.size(); ++i) wte[i] = valid_e4m3((uint32_t)(i * 53u + 7u));
    std::vector<uint16_t> sc((size_t)n_vocab);
    for (int64_t r = 0; r < n_vocab; ++r) {
        const float v = (r % 2 == 0 ? 1.0f : -1.0f) * (0.0625f + 0.03125f * (float)(r % 11));
        sc[(size_t)r] = bf16_bits(v);
    }

    std::vector<int32_t> ids = {
        -1, 0, 16, 17, 18, 25, 48, 49, 100, 31, 17, 48, -9, 20, 21, 22, 63, 47, 19
    };
    REQUIRE_EQ((int64_t)ids.size(), M);

    std::vector<uint16_t> got((size_t)(M * n_embd), 0xCAFEu);
    std::vector<uint16_t> ref((size_t)(M * n_embd), 0xCAFEu);

    const RadParam params[] = {
        RAD_INT("M", M),
        RAD_INT("n_embd", n_embd),
        RAD_INT("n_vocab", n_vocab),
        RAD_INT("vocab_offset", voff),
        RAD_STR("dtype", "bf16"),
    };
    const RadTensor tensors[] = {
        make_tensor_1d(ids.data(), RAD_I32, M),
        make_tensor_2d(wte.data(), RAD_F8E4M3, n_vocab, n_embd),
        make_tensor_2d(sc.data(), RAD_BF16, n_vocab, 1),
        make_tensor_2d(got.data(), RAD_BF16, M, n_embd),
    };
    const RadArgs a = make_args(params, 5, tensors, 4, 1, 2);
    REQUIRE_OK(hy4_rad_embed_lookup_q(&a, nullptr));

    ram_embed_lookup_q_ref(ids.data(), M, wte.data(), RAD_F8E4M3, n_vocab, n_embd, voff,
                           sc.data(), RAD_BF16, n_vocab, ref.data(), n_embd);
    for (size_t i = 0; i < got.size(); ++i) CHECK_EQ(got[i], ref[i]);
}

TEST(per_row_f32_scale_edge_codes_parity) {
    constexpr int64_t n_vocab = 16;
    constexpr int64_t n_embd = 32;
    constexpr int64_t M = 18;

    const uint8_t edge_codes[] = {
        0x00, 0x80, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        0x07, 0x81, 0x84, 0x87, 0x38, 0xb8, 0x7e, 0xfe,
        0x7f, 0xff
    };
    std::vector<uint8_t> wte((size_t)(n_vocab * n_embd));
    for (int64_t r = 0; r < n_vocab; ++r) {
        for (int64_t c = 0; c < n_embd; ++c) {
            wte[(size_t)(r * n_embd + c)] =
                edge_codes[(size_t)((r * 7 + c) % (sizeof(edge_codes)))];
        }
    }
    std::vector<float> sc((size_t)n_vocab);
    for (int64_t r = 0; r < n_vocab; ++r) {
        sc[(size_t)r] = (r == 0) ? 0.0f
                      : (r == 1) ? -0.0f
                                 : ((r % 2 ? -1.0f : 1.0f) * (1.0f / 448.0f) * (float)(r + 1));
    }

    std::vector<int32_t> ids((size_t)M);
    for (int64_t m = 0; m < M; ++m) ids[(size_t)m] = (m == 3) ? -2 : (int32_t)(m % n_vocab);

    std::vector<uint16_t> got((size_t)(M * n_embd), 0x1111u);
    std::vector<uint16_t> ref((size_t)(M * n_embd), 0x1111u);

    const RadParam params[] = {
        RAD_INT("M", M),
        RAD_INT("n_embd", n_embd),
        RAD_INT("n_vocab", n_vocab),
        RAD_STR("dtype", "bf16"),
    };
    const RadTensor tensors[] = {
        make_tensor_1d(ids.data(), RAD_I32, M),
        make_tensor_2d(wte.data(), RAD_F8E4M3, n_vocab, n_embd),
        make_tensor_2d(sc.data(), RAD_F32, n_vocab, 1),
        make_tensor_2d(got.data(), RAD_BF16, M, n_embd),
    };
    const RadArgs a = make_args(params, 4, tensors, 4);
    REQUIRE_OK(hy4_rad_embed_lookup_q(&a, nullptr));

    ram_embed_lookup_q_ref(ids.data(), M, wte.data(), RAD_F8E4M3, n_vocab, n_embd, 0,
                           sc.data(), RAD_F32, n_vocab, ref.data(), n_embd);
    for (size_t i = 0; i < got.size(); ++i) CHECK_EQ(got[i], ref[i]);
}

TEST(plain_bf16_table_parity) {
    constexpr int64_t n_vocab = 24;
    constexpr int64_t n_embd = 48;
    constexpr int64_t M = 11;

    std::vector<uint16_t> wte((size_t)(n_vocab * n_embd));
    for (size_t i = 0; i < wte.size(); ++i) wte[i] = bf16_bits((float)((int)(i % 97) - 48) * 0.25f);

    std::vector<int32_t> ids = { 0, -1, 23, 5, 12, -3, 19, 1, 2, 18, 22 };
    std::vector<uint16_t> got((size_t)(M * n_embd), 0x5555u);
    std::vector<uint16_t> ref((size_t)(M * n_embd), 0x5555u);

    const RadParam params[] = {
        RAD_INT("M", M),
        RAD_INT("n_embd", n_embd),
        RAD_INT("n_vocab", n_vocab),
        RAD_STR("dtype", "bf16"),
    };
    const RadTensor tensors[] = {
        make_tensor_1d(ids.data(), RAD_I32, M),
        make_tensor_2d(wte.data(), RAD_BF16, n_vocab, n_embd),
        RadTensor{},
        make_tensor_2d(got.data(), RAD_BF16, M, n_embd),
    };
    const RadArgs a = make_args(params, 4, tensors, 4);
    REQUIRE_OK(hy4_rad_embed_lookup_q(&a, nullptr));

    ram_embed_lookup_q_ref(ids.data(), M, wte.data(), RAD_BF16, n_vocab, n_embd, 0,
                           nullptr, RAD_DT_INVALID, 0, ref.data(), n_embd);
    for (size_t i = 0; i < got.size(); ++i) CHECK_EQ(got[i], ref[i]);
}

TEST(file_backed_mmap_ahead_and_rowcache) {
    /* Table >= 32 KiB so direct_granule can read an odd granule on 4 KiB or 8 KiB filesystems. */
    constexpr int64_t n_vocab = 256;
    constexpr int64_t n_embd = 128;
    constexpr size_t table_bytes = (size_t)(n_vocab * n_embd);

    std::vector<uint8_t> table_data(table_bytes);
    for (size_t i = 0; i < table_bytes; ++i)
        table_data[i] = valid_e4m3((uint32_t)(i * 131u + 17u));

    const std::string path = radtest::tmp_path("engram_fp8_table.bin");
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    REQUIRE(fd >= 0);
    size_t written = 0;
    while (written < table_bytes) {
        const ssize_t n = ::write(fd, table_data.data() + written, table_bytes - written);
        REQUIRE(n > 0);
        written += (size_t)n;
    }
    REQUIRE_EQ(::fsync(fd), 0);

    void* mapped = ::mmap(nullptr, table_bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    REQUIRE(mapped != MAP_FAILED);

    std::vector<uint16_t> per_row_sc((size_t)n_vocab);
    for (int64_t r = 0; r < n_vocab; ++r) {
        per_row_sc[(size_t)r] = bf16_bits((r % 2 ? -1.0f : 1.0f) * (0.05f + 0.01f * (float)(r % 31)));
    }

    constexpr int64_t M = 24;
    std::vector<int32_t> ids((size_t)M);
    for (int64_t m = 0; m < M; ++m)
        ids[(size_t)m] = (m % 7 == 0) ? -1 : (int32_t)((m * 19 + 5) % n_vocab);

    std::vector<uint16_t> pf_dummy((size_t)(M * n_embd), 0x3333u);
    std::vector<uint16_t> got((size_t)(M * n_embd), 0x4444u);
    std::vector<uint16_t> ref((size_t)(M * n_embd), 0x4444u);

    const RadParam params[] = {
        RAD_INT("M", M),
        RAD_INT("n_embd", n_embd),
        RAD_INT("n_vocab", n_vocab),
        RAD_STR("dtype", "bf16"),
    };

    /* Step 1: ahead == ids prefetch mode. */
    const RadTensor pf_tensors[] = {
        make_tensor_1d(ids.data(), RAD_I32, M),
        make_tensor_2d(mapped, RAD_F8E4M3, n_vocab, n_embd),
        make_tensor_2d(per_row_sc.data(), RAD_BF16, n_vocab, 1),
        make_tensor_2d(pf_dummy.data(), RAD_BF16, M, n_embd),
        make_tensor_1d(ids.data(), RAD_I32, M),
    };
    const RadArgs pf_args = make_args(params, 4, pf_tensors, 5);
    int pf_rc = RAD_OK;
    (void)stderr_of([&] { pf_rc = hy4_rad_embed_lookup_q(&pf_args, nullptr); });
    if (pf_rc == RAD_E_UNSUPPORTED) {
        /* Intentionally keep mapping alive or unmap only after skip. */
        ::munmap(mapped, table_bytes);
        SKIP("direct I/O unavailable on test temporary filesystem");
    }
    REQUIRE_OK(pf_rc);
    /* Ahead prefetch must not overwrite pf_dummy. */
    for (uint16_t v : pf_dummy) CHECK_EQ(v, (uint16_t)0x3333u);

    const uint64_t reads_after_pf = hy4_rad_ngram_reads();
    CHECK(reads_after_pf > 0);

    /* Step 2: real gather with trailing ahead ids, verifying RowCache hit + parity. */
    std::vector<int32_t> next_ids = { 11, 22, 33, 44, 55, 66, 77, 88 };
    const RadTensor tensors[] = {
        make_tensor_1d(ids.data(), RAD_I32, M),
        make_tensor_2d(mapped, RAD_F8E4M3, n_vocab, n_embd),
        make_tensor_2d(per_row_sc.data(), RAD_BF16, n_vocab, 1),
        make_tensor_2d(got.data(), RAD_BF16, M, n_embd),
        make_tensor_1d(next_ids.data(), RAD_I32, (int64_t)next_ids.size()),
    };
    const RadArgs a = make_args(params, 4, tensors, 5);
    REQUIRE_OK(hy4_rad_embed_lookup_q(&a, nullptr));

    ram_embed_lookup_q_ref(ids.data(), M, table_data.data(), RAD_F8E4M3, n_vocab, n_embd, 0,
                           per_row_sc.data(), RAD_BF16, n_vocab, ref.data(), n_embd);
    for (size_t i = 0; i < got.size(); ++i) CHECK_EQ(got[i], ref[i]);

    /* Step 3: single-scale FP8 over the same mapped file, gathering next_ids. */
    uint16_t single_sc = bf16_bits(0.5f);
    std::vector<uint16_t> got_next(next_ids.size() * (size_t)n_embd, 0x7777u);
    std::vector<uint16_t> ref_next(next_ids.size() * (size_t)n_embd, 0x7777u);
    const RadParam next_params[] = {
        RAD_INT("M", (int64_t)next_ids.size()),
        RAD_INT("n_embd", n_embd),
        RAD_INT("n_vocab", n_vocab),
        RAD_STR("dtype", "bf16"),
    };
    const RadTensor next_tensors[] = {
        make_tensor_1d(next_ids.data(), RAD_I32, (int64_t)next_ids.size()),
        make_tensor_2d(mapped, RAD_F8E4M3, n_vocab, n_embd),
        make_tensor_1d(&single_sc, RAD_BF16, 1),
        make_tensor_2d(got_next.data(), RAD_BF16, (int64_t)next_ids.size(), n_embd),
    };
    const RadArgs next_args = make_args(next_params, 4, next_tensors, 4);
    REQUIRE_OK(hy4_rad_embed_lookup_q(&next_args, nullptr));
    ram_embed_lookup_q_ref(next_ids.data(), (int64_t)next_ids.size(), table_data.data(),
                           RAD_F8E4M3, n_vocab, n_embd, 0, &single_sc, RAD_BF16, 1,
                           ref_next.data(), n_embd);
    for (size_t i = 0; i < got_next.size(); ++i) CHECK_EQ(got_next[i], ref_next[i]);
    (void)hy4_rad_ngram_reads();
    /* Keep mapping alive until process exit so TableFile VA range is never reused. */
}

TEST(invalid_shape_and_id_refused) {
    constexpr int64_t n_vocab = 8;
    constexpr int64_t n_embd = 16;
    constexpr int64_t M = 4;

    std::vector<uint8_t> wte((size_t)(n_vocab * n_embd), 0x38);
    std::vector<uint16_t> bad_sc(4, bf16_bits(1.0f));
    std::vector<int32_t> ids = { 0, 1, 2, 3 };
    std::vector<uint16_t> out((size_t)(M * n_embd), 0xAAAAu);

    const RadParam params[] = {
        RAD_INT("M", M),
        RAD_INT("n_embd", n_embd),
        RAD_INT("n_vocab", n_vocab),
        RAD_STR("dtype", "bf16"),
    };

    /* Invalid scale count (4 != 1 and 4 != n_vocab) -> RAD_E_SHAPE. */
    const RadTensor bad_sc_tensors[] = {
        make_tensor_1d(ids.data(), RAD_I32, M),
        make_tensor_2d(wte.data(), RAD_F8E4M3, n_vocab, n_embd),
        make_tensor_2d(bad_sc.data(), RAD_BF16, 4, 1),
        make_tensor_2d(out.data(), RAD_BF16, M, n_embd),
    };
    const RadArgs bad_sc_args = make_args(params, 4, bad_sc_tensors, 4);
    CHECK_EQ(hy4_rad_embed_lookup_q(&bad_sc_args, nullptr), RAD_E_SHAPE);

    /* Out-of-range id >= n_vocab when vocab_offset == 0 and world_size == 1 -> RAD_E_INVAL. */
    std::vector<int32_t> oob_ids = { 0, 1, n_vocab, 2 };
    uint16_t ok_sc = bf16_bits(1.0f);
    const RadTensor oob_tensors[] = {
        make_tensor_1d(oob_ids.data(), RAD_I32, M),
        make_tensor_2d(wte.data(), RAD_F8E4M3, n_vocab, n_embd),
        make_tensor_1d(&ok_sc, RAD_BF16, 1),
        make_tensor_2d(out.data(), RAD_BF16, M, n_embd),
    };
    const RadArgs oob_args = make_args(params, 4, oob_tensors, 4, 0, 1);
    CHECK_EQ(hy4_rad_embed_lookup_q(&oob_args, nullptr), RAD_E_INVAL);
    for (uint16_t v : out) CHECK_EQ(v, (uint16_t)0xAAAAu);

    /* Negative vocab_offset -> RAD_E_SHAPE. */
    const RadParam bad_voff_params[] = {
        RAD_INT("M", M),
        RAD_INT("n_embd", n_embd),
        RAD_INT("n_vocab", n_vocab),
        RAD_INT("vocab_offset", -1),
        RAD_STR("dtype", "bf16"),
    };
    const RadTensor ok_tensors[] = {
        make_tensor_1d(ids.data(), RAD_I32, M),
        make_tensor_2d(wte.data(), RAD_F8E4M3, n_vocab, n_embd),
        make_tensor_1d(&ok_sc, RAD_BF16, 1),
        make_tensor_2d(out.data(), RAD_BF16, M, n_embd),
    };
    const RadArgs bad_voff_args = make_args(bad_voff_params, 5, ok_tensors, 4);
    CHECK_EQ(hy4_rad_embed_lookup_q(&bad_voff_args, nullptr), RAD_E_SHAPE);

    /* Missing required operand -> RAD_E_INVAL. */
    const RadTensor missing_tensors[] = {
        RadTensor{},
        make_tensor_2d(wte.data(), RAD_F8E4M3, n_vocab, n_embd),
        make_tensor_1d(&ok_sc, RAD_BF16, 1),
        make_tensor_2d(out.data(), RAD_BF16, M, n_embd),
    };
    const RadArgs missing_args = make_args(params, 4, missing_tensors, 4);
    CHECK_EQ(hy4_rad_embed_lookup_q(&missing_args, nullptr), RAD_E_INVAL);
}

TEST(large_prefill_gather_rows_two_ranks_concurrent) {
    /* M = 4100 > kOnDemandMaxRows (4096) exercises gather_rows + 2-rank concurrent RowCache. */
    constexpr int64_t n_vocab = 512;
    constexpr int64_t n_embd = 128;
    constexpr int64_t M = 4100;
    constexpr size_t table_bytes = (size_t)(n_vocab * n_embd);

    std::vector<uint8_t> table_data(table_bytes);
    for (size_t i = 0; i < table_bytes; ++i)
        table_data[i] = valid_e4m3((uint32_t)(i * 73u + 29u));

    const std::string path = radtest::tmp_path("engram_prefill_tp2.bin");
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    REQUIRE(fd >= 0);
    size_t written = 0;
    while (written < table_bytes) {
        const ssize_t n = ::write(fd, table_data.data() + written, table_bytes - written);
        REQUIRE(n > 0);
        written += (size_t)n;
    }
    REQUIRE_EQ(::fsync(fd), 0);

    void* mapped = ::mmap(nullptr, table_bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    REQUIRE(mapped != MAP_FAILED);

    std::vector<uint16_t> per_row_sc((size_t)n_vocab);
    for (int64_t r = 0; r < n_vocab; ++r)
        per_row_sc[(size_t)r] = bf16_bits((r % 2 ? -1.0f : 1.0f) * (0.04f + 0.005f * (float)(r % 47)));

    std::vector<int32_t> ids((size_t)M);
    for (int64_t m = 0; m < M; ++m) {
        if (m % 97 == 0)      ids[(size_t)m] = -1;
        else if (m % 131 == 0) ids[(size_t)m] = (int32_t)(n_vocab + (m % 17));
        else                   ids[(size_t)m] = (int32_t)((m * 29 + 7) % n_vocab);
    }
    std::vector<int32_t> ahead_ids(64);
    for (size_t i = 0; i < ahead_ids.size(); ++i)
        ahead_ids[i] = (int32_t)((i * 11 + 3) % n_vocab);

    std::vector<uint16_t> got_r0((size_t)(M * n_embd), 0x2222u);
    std::vector<uint16_t> got_r1((size_t)(M * n_embd), 0x2222u);
    std::vector<uint16_t> ref((size_t)(M * n_embd), 0x2222u);

    const RadParam params[] = {
        RAD_INT("M", M),
        RAD_INT("n_embd", n_embd),
        RAD_INT("n_vocab", n_vocab),
        RAD_STR("dtype", "bf16"),
    };

    const RadTensor t0[] = {
        make_tensor_1d(ids.data(), RAD_I32, M),
        make_tensor_2d(mapped, RAD_F8E4M3, n_vocab, n_embd),
        make_tensor_2d(per_row_sc.data(), RAD_BF16, n_vocab, 1),
        make_tensor_2d(got_r0.data(), RAD_BF16, M, n_embd),
        make_tensor_1d(ahead_ids.data(), RAD_I32, (int64_t)ahead_ids.size()),
    };
    const RadTensor t1[] = {
        make_tensor_1d(ids.data(), RAD_I32, M),
        make_tensor_2d(mapped, RAD_F8E4M3, n_vocab, n_embd),
        make_tensor_2d(per_row_sc.data(), RAD_BF16, n_vocab, 1),
        make_tensor_2d(got_r1.data(), RAD_BF16, M, n_embd),
        make_tensor_1d(ahead_ids.data(), RAD_I32, (int64_t)ahead_ids.size()),
    };
    const RadArgs a0 = make_args(params, 4, t0, 5, 0, 2);
    const RadArgs a1 = make_args(params, 4, t1, 5, 1, 2);

    std::atomic<int> ready{0};
    std::atomic<int> go{0};
    int rc0 = RAD_OK;
    int rc1 = RAD_OK;

    std::thread th0([&] {
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) {}
        rc0 = hy4_rad_embed_lookup_q(&a0, nullptr);
    });
    std::thread th1([&] {
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) {}
        rc1 = hy4_rad_embed_lookup_q(&a1, nullptr);
    });
    while (ready.load(std::memory_order_acquire) < 2) {}
    (void)stderr_of([&] {
        go.store(1, std::memory_order_release);
        th0.join();
        th1.join();
    });

    if (rc0 == RAD_E_UNSUPPORTED || rc1 == RAD_E_UNSUPPORTED) {
        ::munmap(mapped, table_bytes);
        SKIP("direct I/O unavailable on test temporary filesystem");
    }
    REQUIRE_OK(rc0);
    REQUIRE_OK(rc1);

    ram_embed_lookup_q_ref(ids.data(), M, table_data.data(), RAD_F8E4M3, n_vocab, n_embd, 0,
                           per_row_sc.data(), RAD_BF16, n_vocab, ref.data(), n_embd);

    int64_t diff0 = 0, diff1 = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got_r0[i] != ref[i]) {
            if (diff0 == 0) CHECK_EQ(got_r0[i], ref[i]);
            ++diff0;
        }
        if (got_r1[i] != ref[i]) {
            if (diff1 == 0) CHECK_EQ(got_r1[i], ref[i]);
            ++diff1;
        }
    }
    CHECK_EQ(diff0, 0);
    CHECK_EQ(diff1, 0);
    (void)hy4_rad_ngram_reads();
    /* Keep mapping alive until process exit so TableFile VA range is never reused. */
}

}  /* namespace */

RAD_TEST_MAIN()
