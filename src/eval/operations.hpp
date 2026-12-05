#pragma once

#include "chess/defines.hpp"

#include <array>
#include <span>

#if defined(__AVX2__) || defined(__AVX512F__)
    #include <bit>
    #include <cstring>
    #include <immintrin.h>
#else
    #include <algorithm>
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
    #define PLUME_SIMD_AVX512 1
    #if defined(__AVX512VNNI__)
        #define PLUME_SIMD_AVX512_VNNI 1
    #endif
#elif defined(__AVX2__)
    #define PLUME_SIMD_AVX2 1
    #if defined(__AVXVNNI__)
        #define PLUME_SIMD_AVX_VNNI 1
    #endif
#endif

#ifndef PLUME_OP_NAMESPACE
    #define PLUME_OP_NAMESPACE op
#endif

namespace PLUME_OP_NAMESPACE
{

namespace detail
{

[[nodiscard]] consteval std::array<std::array<u16, 8>, 256> build_nnz_table()
{
    std::array<std::array<u16, 8>, 256> table {};
    for (usize mask = 0; mask < 256; ++mask)
    {
        usize idx = 0;
        for (usize bit = 0; bit < 8; ++bit)
            if (mask & (usize {1} << bit)) table[mask][idx++] = static_cast<u16>(bit);
    }
    return table;
}

alignas(64) inline constexpr auto NNZ_TABLE = build_nnz_table();

#if defined(PLUME_SIMD_AVX512)
[[nodiscard]] inline __m512i load_si512(const void* p)
{
    return _mm512_load_si512(p);
}

inline void store_si512(void* p, __m512i v)
{
    _mm512_store_si512(p, v);
}
#endif

#if defined(PLUME_SIMD_AVX2) || defined(PLUME_SIMD_AVX512)
[[nodiscard]] inline __m256i load_si256(const void* p)
{
    return _mm256_load_si256(static_cast<const __m256i*>(p));
}

inline void store_si256(void* p, __m256i v)
{
    _mm256_store_si256(static_cast<__m256i*>(p), v);
}

[[nodiscard]] inline __m128i load_si128(const void* p)
{
    return _mm_load_si128(static_cast<const __m128i*>(p));
}

inline void storeu_si128(void* p, __m128i v)
{
    _mm_storeu_si128(static_cast<__m128i*>(p), v);
}
#endif

} // namespace detail

// Accumulator incremental updates:

template <usize N>
inline void sub_add(i16* __restrict dst, const i16* __restrict src, const i16* __restrict sub1, const i16* __restrict add1)
{
#if defined(PLUME_SIMD_AVX512)
    static_assert(N % 128 == 0, "N must be divisible by 128 for AVX-512");
    for (usize i = 0; i < N; i += 128)
    {
        for (usize u = 0; u < 128; u += 32)
        {
            const __m512i s = detail::load_si512(src + i + u);
            const __m512i d1 = detail::load_si512(sub1 + i + u);
            const __m512i a1 = detail::load_si512(add1 + i + u);
            detail::store_si512(dst + i + u, _mm512_add_epi16(_mm512_sub_epi16(s, d1), a1));
        }
    }
#elif defined(PLUME_SIMD_AVX2)
    static_assert(N % 64 == 0, "N must be divisible by 64 for AVX2");
    for (usize i = 0; i < N; i += 64)
    {
        for (usize u = 0; u < 64; u += 16)
        {
            const __m256i s = detail::load_si256(src + i + u);
            const __m256i d1 = detail::load_si256(sub1 + i + u);
            const __m256i a1 = detail::load_si256(add1 + i + u);
            detail::store_si256(dst + i + u, _mm256_add_epi16(_mm256_sub_epi16(s, d1), a1));
        }
    }
#else
    for (usize i = 0; i < N; ++i) dst[i] = static_cast<i16>(src[i] - sub1[i] + add1[i]);
#endif
}

template <usize N>
inline void sub_sub_add(
    i16* __restrict dst, const i16* __restrict src, const i16* __restrict sub1, const i16* __restrict sub2,
    const i16* __restrict add1
)
{
#if defined(PLUME_SIMD_AVX512)
    static_assert(N % 128 == 0, "N must be divisible by 128 for AVX-512");
    for (usize i = 0; i < N; i += 128)
    {
        for (usize u = 0; u < 128; u += 32)
        {
            const __m512i s = detail::load_si512(src + i + u);
            const __m512i d1 = detail::load_si512(sub1 + i + u);
            const __m512i d2 = detail::load_si512(sub2 + i + u);
            const __m512i a1 = detail::load_si512(add1 + i + u);
            detail::store_si512(dst + i + u, _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(s, d1), d2), a1));
        }
    }
#elif defined(PLUME_SIMD_AVX2)
    static_assert(N % 64 == 0, "N must be divisible by 64 for AVX2");
    for (usize i = 0; i < N; i += 64)
    {
        for (usize u = 0; u < 64; u += 16)
        {
            const __m256i s = detail::load_si256(src + i + u);
            const __m256i d1 = detail::load_si256(sub1 + i + u);
            const __m256i d2 = detail::load_si256(sub2 + i + u);
            const __m256i a1 = detail::load_si256(add1 + i + u);
            detail::store_si256(dst + i + u, _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(s, d1), d2), a1));
        }
    }
#else
    for (usize i = 0; i < N; ++i) dst[i] = static_cast<i16>(src[i] - sub1[i] - sub2[i] + add1[i]);
#endif
}

template <usize N>
inline void sub_sub_add_add(
    i16* __restrict dst, const i16* __restrict src, const i16* __restrict sub1, const i16* __restrict sub2,
    const i16* __restrict add1, const i16* __restrict add2
)
{
#if defined(PLUME_SIMD_AVX512)
    static_assert(N % 128 == 0, "N must be divisible by 128 for AVX-512");
    for (usize i = 0; i < N; i += 128)
    {
        for (usize u = 0; u < 128; u += 32)
        {
            const __m512i s = detail::load_si512(src + i + u);
            const __m512i d1 = detail::load_si512(sub1 + i + u);
            const __m512i d2 = detail::load_si512(sub2 + i + u);
            const __m512i a1 = detail::load_si512(add1 + i + u);
            const __m512i a2 = detail::load_si512(add2 + i + u);
            const __m512i res = _mm512_add_epi16(_mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(s, d1), d2), a1), a2);
            detail::store_si512(dst + i + u, res);
        }
    }
#elif defined(PLUME_SIMD_AVX2)
    static_assert(N % 64 == 0, "N must be divisible by 64 for AVX2");
    for (usize i = 0; i < N; i += 64)
    {
        for (usize u = 0; u < 64; u += 16)
        {
            const __m256i s = detail::load_si256(src + i + u);
            const __m256i d1 = detail::load_si256(sub1 + i + u);
            const __m256i d2 = detail::load_si256(sub2 + i + u);
            const __m256i a1 = detail::load_si256(add1 + i + u);
            const __m256i a2 = detail::load_si256(add2 + i + u);
            const __m256i res = _mm256_add_epi16(_mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(s, d1), d2), a1), a2);
            detail::store_si256(dst + i + u, res);
        }
    }
#else
    for (usize i = 0; i < N; ++i) dst[i] = static_cast<i16>(src[i] - sub1[i] - sub2[i] + add1[i] + add2[i]);
#endif
}

template <usize N>
inline void update_finny_and_copy(
    i16* __restrict dst, i16* __restrict finny_acc, const i16* __restrict src_acc, std::span<const usize> adds,
    std::span<const usize> subs, const i16* __restrict weights
)
{
#if defined(PLUME_SIMD_AVX512)
    constexpr usize NUM_REGS = 8;
    constexpr usize PER = NUM_REGS * 32; // 256 i16 = 8 zmm registers
    static_assert(N % PER == 0, "N must be divisible by 256 for AVX-512");

    for (usize offset = 0; offset < N; offset += PER)
    {
        __m512i regs[NUM_REGS];
        for (usize r = 0; r < NUM_REGS; ++r) regs[r] = detail::load_si512(src_acc + offset + r * 32);

        for (usize add_idx : adds)
        {
            const i16* w = weights + add_idx * N + offset;
            for (usize r = 0; r < NUM_REGS; ++r) regs[r] = _mm512_add_epi16(regs[r], detail::load_si512(w + r * 32));
        }

        for (usize sub_idx : subs)
        {
            const i16* w = weights + sub_idx * N + offset;
            for (usize r = 0; r < NUM_REGS; ++r) regs[r] = _mm512_sub_epi16(regs[r], detail::load_si512(w + r * 32));
        }

        for (usize r = 0; r < NUM_REGS; ++r)
        {
            detail::store_si512(finny_acc + offset + r * 32, regs[r]);
            detail::store_si512(dst + offset + r * 32, regs[r]);
        }
    }
#elif defined(PLUME_SIMD_AVX2)
    constexpr usize NUM_REGS = 8;
    constexpr usize PER = NUM_REGS * 16; // 128 i16 = 8 ymm registers
    static_assert(N % PER == 0, "N must be divisible by 128 for AVX2");

    for (usize offset = 0; offset < N; offset += PER)
    {
        __m256i regs[NUM_REGS];
        for (usize r = 0; r < NUM_REGS; ++r) regs[r] = detail::load_si256(src_acc + offset + r * 16);

        for (usize add_idx : adds)
        {
            const i16* w = weights + add_idx * N + offset;
            for (usize r = 0; r < NUM_REGS; ++r) regs[r] = _mm256_add_epi16(regs[r], detail::load_si256(w + r * 16));
        }

        for (usize sub_idx : subs)
        {
            const i16* w = weights + sub_idx * N + offset;
            for (usize r = 0; r < NUM_REGS; ++r) regs[r] = _mm256_sub_epi16(regs[r], detail::load_si256(w + r * 16));
        }

        for (usize r = 0; r < NUM_REGS; ++r)
        {
            detail::store_si256(finny_acc + offset + r * 16, regs[r]);
            detail::store_si256(dst + offset + r * 16, regs[r]);
        }
    }
#else
    constexpr usize PER = 128;
    static_assert(N % PER == 0, "N must be divisible by PER");

    alignas(64) i16 regs[PER];

    for (usize i = 0; i < N / PER; ++i)
    {
        const usize offset = PER * i;

        for (usize j = 0; j < PER; ++j) regs[j] = src_acc[offset + j];

        for (usize add_idx : adds)
        {
            const i16* w = weights + add_idx * N + offset;
            for (usize j = 0; j < PER; ++j) regs[j] = static_cast<i16>(regs[j] + w[j]);
        }

        for (usize sub_idx : subs)
        {
            const i16* w = weights + sub_idx * N + offset;
            for (usize j = 0; j < PER; ++j) regs[j] = static_cast<i16>(regs[j] - w[j]);
        }

        for (usize j = 0; j < PER; ++j)
        {
            finny_acc[offset + j] = regs[j];
            dst[offset + j] = regs[j];
        }
    }
#endif
}

// Pairwise CReLU quantization:

template <usize HalfN, i16 QA>
[[nodiscard]] inline usize
crelu_pairwise_sparse(u8* __restrict dst, const i16* __restrict src, u16* __restrict nnz_out, usize chunk_base)
{
    static_assert(QA == 255, "mulhi_epi16(a << 7, b) assumes QA <= 255");

#if defined(PLUME_SIMD_AVX512)
    static_assert(HalfN % 64 == 0, "HalfN must be divisible by 64 for AVX-512");

    const __m512i zero = _mm512_setzero_si512();
    const __m512i qa = _mm512_set1_epi16(QA);
    const __m512i perm_idx = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    __m128i base_vec = _mm_set1_epi16(static_cast<i16>(chunk_base));
    const __m128i inc8 = _mm_set1_epi16(8);

    usize nnz_count = 0;

    for (usize i = 0; i < HalfN; i += 64)
    {
        const __m512i a0 = _mm512_min_epi16(_mm512_max_epi16(detail::load_si512(src + i), zero), qa);
        const __m512i b0 = _mm512_min_epi16(_mm512_max_epi16(detail::load_si512(src + i + HalfN), zero), qa);
        const __m512i p0 = _mm512_mulhi_epi16(_mm512_slli_epi16(a0, 7), b0);

        const __m512i a1 = _mm512_min_epi16(_mm512_max_epi16(detail::load_si512(src + i + 32), zero), qa);
        const __m512i b1 = _mm512_min_epi16(_mm512_max_epi16(detail::load_si512(src + i + 32 + HalfN), zero), qa);
        const __m512i p1 = _mm512_mulhi_epi16(_mm512_slli_epi16(a1, 7), b1);

        const __m512i packed = _mm512_permutexvar_epi64(perm_idx, _mm512_packus_epi16(p0, p1));
        detail::store_si512(dst + i, packed);

        const u32 mask16 = static_cast<u32>(_mm512_cmpneq_epi32_mask(packed, zero));
        const u32 lo_mask = mask16 & 0xFFu;
        const u32 hi_mask = mask16 >> 8;

        const __m128i lo_off = detail::load_si128(detail::NNZ_TABLE[lo_mask].data());
        detail::storeu_si128(nnz_out + nnz_count, _mm_add_epi16(base_vec, lo_off));
        nnz_count += static_cast<usize>(std::popcount(lo_mask));
        base_vec = _mm_add_epi16(base_vec, inc8);

        const __m128i hi_off = detail::load_si128(detail::NNZ_TABLE[hi_mask].data());
        detail::storeu_si128(nnz_out + nnz_count, _mm_add_epi16(base_vec, hi_off));
        nnz_count += static_cast<usize>(std::popcount(hi_mask));
        base_vec = _mm_add_epi16(base_vec, inc8);
    }

    return nnz_count;

#elif defined(PLUME_SIMD_AVX2)
    static_assert(HalfN % 32 == 0, "HalfN must be divisible by 32 for AVX2");

    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(QA);
    __m128i base_vec = _mm_set1_epi16(static_cast<i16>(chunk_base));
    const __m128i inc8 = _mm_set1_epi16(8);

    usize nnz_count = 0;

    for (usize i = 0; i < HalfN; i += 32)
    {
        const __m256i a0 = _mm256_min_epi16(_mm256_max_epi16(detail::load_si256(src + i), zero), qa);
        const __m256i b0 = _mm256_min_epi16(_mm256_max_epi16(detail::load_si256(src + i + HalfN), zero), qa);
        const __m256i p0 = _mm256_mulhi_epi16(_mm256_slli_epi16(a0, 7), b0);

        const __m256i a1 = _mm256_min_epi16(_mm256_max_epi16(detail::load_si256(src + i + 16), zero), qa);
        const __m256i b1 = _mm256_min_epi16(_mm256_max_epi16(detail::load_si256(src + i + 16 + HalfN), zero), qa);
        const __m256i p1 = _mm256_mulhi_epi16(_mm256_slli_epi16(a1, 7), b1);

        // Restore sequential [0..31] order after in-lane packus_epi16
        const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
        detail::store_si256(dst + i, packed);

        const u32 eq_mask = static_cast<u32>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(packed, zero))));
        const u32 nz_mask = (~eq_mask) & 0xFFu;

        const __m128i off = detail::load_si128(detail::NNZ_TABLE[nz_mask].data());
        detail::storeu_si128(nnz_out + nnz_count, _mm_add_epi16(base_vec, off));
        nnz_count += static_cast<usize>(std::popcount(nz_mask));
        base_vec = _mm_add_epi16(base_vec, inc8);
    }

    return nnz_count;

#else
    static_assert(HalfN % 4 == 0, "HalfN must be divisible by 4");

    usize nnz_count = 0;

    for (usize i = 0; i < HalfN; i += 4)
    {
        u8 any = 0;
        for (usize k = 0; k < 4; ++k)
        {
            const i32 a = static_cast<i32>(std::clamp<i16>(src[i + k], 0, QA));
            const i32 b = static_cast<i32>(std::clamp<i16>(src[i + k + HalfN], 0, QA));
            const u8 v = static_cast<u8>((a * b) >> 9);
            dst[i + k] = v;
            any |= v;
        }
        if (any != 0) nnz_out[nnz_count++] = static_cast<u16>(chunk_base + (i >> 2));
    }

    return nnz_count;
#endif
}

// Sparse L1 forward:

template <usize M, usize K, i16 QA, i16 QB>
inline void forward_l1_sparse(
    f32* __restrict hl2_dst, const u8* __restrict act, const u16* __restrict nnz, usize nnz_count, const i8* __restrict weights_t,
    const f32* __restrict biases
)
{
    static_assert(M % 4 == 0, "M must be divisible by 4");
    static_assert(K == 16, "Specialized for L1_OUT == 16");

    constexpr f32 INV_SCALE = 512.0f / static_cast<f32>(static_cast<i32>(QA) * static_cast<i32>(QA) * static_cast<i32>(QB));
    constexpr usize CHUNK_STRIDE = K * 4; // 64 bytes

#if defined(PLUME_SIMD_AVX512_VNNI)
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    __m512i acc3 = _mm512_setzero_si512();

    usize i = 0;
    for (; i + 3 < nnz_count; i += 4)
    {
        const usize idx0 = nnz[i];
        const usize idx1 = nnz[i + 1];
        const usize idx2 = nnz[i + 2];
        const usize idx3 = nnz[i + 3];
        i32 a0_val, a1_val, a2_val, a3_val;
        std::memcpy(&a0_val, act + idx0 * 4, sizeof(a0_val));
        std::memcpy(&a1_val, act + idx1 * 4, sizeof(a1_val));
        std::memcpy(&a2_val, act + idx2 * 4, sizeof(a2_val));
        std::memcpy(&a3_val, act + idx3 * 4, sizeof(a3_val));

        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_set1_epi32(a0_val), detail::load_si512(weights_t + idx0 * CHUNK_STRIDE));
        acc1 = _mm512_dpbusd_epi32(acc1, _mm512_set1_epi32(a1_val), detail::load_si512(weights_t + idx1 * CHUNK_STRIDE));
        acc2 = _mm512_dpbusd_epi32(acc2, _mm512_set1_epi32(a2_val), detail::load_si512(weights_t + idx2 * CHUNK_STRIDE));
        acc3 = _mm512_dpbusd_epi32(acc3, _mm512_set1_epi32(a3_val), detail::load_si512(weights_t + idx3 * CHUNK_STRIDE));
    }
    for (; i < nnz_count; ++i)
    {
        const usize idx0 = nnz[i];
        i32 a0_val;
        std::memcpy(&a0_val, act + idx0 * 4, sizeof(a0_val));
        acc0 = _mm512_dpbusd_epi32(acc0, _mm512_set1_epi32(a0_val), detail::load_si512(weights_t + idx0 * CHUNK_STRIDE));
    }

    const __m512i acc = _mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
    const __m512 v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(INV_SCALE), _mm512_load_ps(biases));
    const __m512 c = _mm512_min_ps(_mm512_max_ps(v, _mm512_setzero_ps()), _mm512_set1_ps(1.0f));
    _mm512_store_ps(hl2_dst, c);
    _mm512_store_ps(hl2_dst + K, _mm512_mul_ps(c, c));

#elif defined(PLUME_SIMD_AVX512)
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    __m512i acc3 = _mm512_setzero_si512();

    usize i = 0;
    for (; i + 3 < nnz_count; i += 4)
    {
        const usize idx0 = nnz[i];
        const usize idx1 = nnz[i + 1];
        const usize idx2 = nnz[i + 2];
        const usize idx3 = nnz[i + 3];
        i32 a0_val, a1_val, a2_val, a3_val;
        std::memcpy(&a0_val, act + idx0 * 4, sizeof(a0_val));
        std::memcpy(&a1_val, act + idx1 * 4, sizeof(a1_val));
        std::memcpy(&a2_val, act + idx2 * 4, sizeof(a2_val));
        std::memcpy(&a3_val, act + idx3 * 4, sizeof(a3_val));

        const __m512i p0 = _mm512_maddubs_epi16(_mm512_set1_epi32(a0_val), detail::load_si512(weights_t + idx0 * CHUNK_STRIDE));
        const __m512i p1 = _mm512_maddubs_epi16(_mm512_set1_epi32(a1_val), detail::load_si512(weights_t + idx1 * CHUNK_STRIDE));
        const __m512i p2 = _mm512_maddubs_epi16(_mm512_set1_epi32(a2_val), detail::load_si512(weights_t + idx2 * CHUNK_STRIDE));
        const __m512i p3 = _mm512_maddubs_epi16(_mm512_set1_epi32(a3_val), detail::load_si512(weights_t + idx3 * CHUNK_STRIDE));
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(p0, ones));
        acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(p1, ones));
        acc2 = _mm512_add_epi32(acc2, _mm512_madd_epi16(p2, ones));
        acc3 = _mm512_add_epi32(acc3, _mm512_madd_epi16(p3, ones));
    }
    for (; i < nnz_count; ++i)
    {
        const usize idx0 = nnz[i];
        i32 a0_val;
        std::memcpy(&a0_val, act + idx0 * 4, sizeof(a0_val));
        const __m512i p0 = _mm512_maddubs_epi16(_mm512_set1_epi32(a0_val), detail::load_si512(weights_t + idx0 * CHUNK_STRIDE));
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(p0, ones));
    }

    const __m512i acc = _mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
    const __m512 v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(INV_SCALE), _mm512_load_ps(biases));
    const __m512 c = _mm512_min_ps(_mm512_max_ps(v, _mm512_setzero_ps()), _mm512_set1_ps(1.0f));
    _mm512_store_ps(hl2_dst, c);
    _mm512_store_ps(hl2_dst + K, _mm512_mul_ps(c, c));

#elif defined(PLUME_SIMD_AVX_VNNI)
    __m256i acc0a = _mm256_setzero_si256();
    __m256i acc1a = _mm256_setzero_si256();
    __m256i acc0b = _mm256_setzero_si256();
    __m256i acc1b = _mm256_setzero_si256();

    usize i = 0;
    for (; i + 1 < nnz_count; i += 2)
    {
        const usize idx0 = nnz[i];
        const usize idx1 = nnz[i + 1];
        i32 a0_val, a1_val;
        std::memcpy(&a0_val, act + idx0 * 4, sizeof(a0_val));
        std::memcpy(&a1_val, act + idx1 * 4, sizeof(a1_val));
        const __m256i a0 = _mm256_set1_epi32(a0_val);
        const __m256i a1 = _mm256_set1_epi32(a1_val);
        const i8* w0 = weights_t + idx0 * CHUNK_STRIDE;
        const i8* w1 = weights_t + idx1 * CHUNK_STRIDE;
        acc0a = _mm256_dpbusd_epi32(acc0a, a0, detail::load_si256(w0));
        acc1a = _mm256_dpbusd_epi32(acc1a, a0, detail::load_si256(w0 + 32));
        acc0b = _mm256_dpbusd_epi32(acc0b, a1, detail::load_si256(w1));
        acc1b = _mm256_dpbusd_epi32(acc1b, a1, detail::load_si256(w1 + 32));
    }
    if (i < nnz_count)
    {
        const usize idx0 = nnz[i];
        i32 a0_val;
        std::memcpy(&a0_val, act + idx0 * 4, sizeof(a0_val));
        const __m256i a0 = _mm256_set1_epi32(a0_val);
        const i8* w0 = weights_t + idx0 * CHUNK_STRIDE;
        acc0a = _mm256_dpbusd_epi32(acc0a, a0, detail::load_si256(w0));
        acc1a = _mm256_dpbusd_epi32(acc1a, a0, detail::load_si256(w0 + 32));
    }

    const __m256i acc0 = _mm256_add_epi32(acc0a, acc0b);
    const __m256i acc1 = _mm256_add_epi32(acc1a, acc1b);

    const __m256 scale = _mm256_set1_ps(INV_SCALE);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    #ifdef __FMA__
    const __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), scale, _mm256_load_ps(biases));
    const __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), scale, _mm256_load_ps(biases + 8));
    #else
    const __m256 v0 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc0), scale), _mm256_load_ps(biases));
    const __m256 v1 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc1), scale), _mm256_load_ps(biases + 8));
    #endif
    const __m256 c0 = _mm256_min_ps(_mm256_max_ps(v0, zero), one);
    const __m256 c1 = _mm256_min_ps(_mm256_max_ps(v1, zero), one);
    _mm256_store_ps(hl2_dst, c0);
    _mm256_store_ps(hl2_dst + 8, c1);
    _mm256_store_ps(hl2_dst + K, _mm256_mul_ps(c0, c0));
    _mm256_store_ps(hl2_dst + K + 8, _mm256_mul_ps(c1, c1));

#elif defined(PLUME_SIMD_AVX2)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc0a = _mm256_setzero_si256();
    __m256i acc1a = _mm256_setzero_si256();
    __m256i acc0b = _mm256_setzero_si256();
    __m256i acc1b = _mm256_setzero_si256();

    usize i = 0;
    for (; i + 1 < nnz_count; i += 2)
    {
        const usize idx0 = nnz[i];
        const usize idx1 = nnz[i + 1];
        i32 a0_val, a1_val;
        std::memcpy(&a0_val, act + idx0 * 4, sizeof(a0_val));
        std::memcpy(&a1_val, act + idx1 * 4, sizeof(a1_val));
        const __m256i a0 = _mm256_set1_epi32(a0_val);
        const __m256i a1 = _mm256_set1_epi32(a1_val);
        const i8* w0 = weights_t + idx0 * CHUNK_STRIDE;
        const i8* w1 = weights_t + idx1 * CHUNK_STRIDE;

        const __m256i p0a = _mm256_maddubs_epi16(a0, detail::load_si256(w0));
        const __m256i p1a = _mm256_maddubs_epi16(a0, detail::load_si256(w0 + 32));
        const __m256i p0b = _mm256_maddubs_epi16(a1, detail::load_si256(w1));
        const __m256i p1b = _mm256_maddubs_epi16(a1, detail::load_si256(w1 + 32));
        acc0a = _mm256_add_epi32(acc0a, _mm256_madd_epi16(p0a, ones));
        acc1a = _mm256_add_epi32(acc1a, _mm256_madd_epi16(p1a, ones));
        acc0b = _mm256_add_epi32(acc0b, _mm256_madd_epi16(p0b, ones));
        acc1b = _mm256_add_epi32(acc1b, _mm256_madd_epi16(p1b, ones));
    }
    if (i < nnz_count)
    {
        const usize idx0 = nnz[i];
        i32 a0_val;
        std::memcpy(&a0_val, act + idx0 * 4, sizeof(a0_val));
        const __m256i a0 = _mm256_set1_epi32(a0_val);
        const i8* w0 = weights_t + idx0 * CHUNK_STRIDE;

        const __m256i p0a = _mm256_maddubs_epi16(a0, detail::load_si256(w0));
        const __m256i p1a = _mm256_maddubs_epi16(a0, detail::load_si256(w0 + 32));
        acc0a = _mm256_add_epi32(acc0a, _mm256_madd_epi16(p0a, ones));
        acc1a = _mm256_add_epi32(acc1a, _mm256_madd_epi16(p1a, ones));
    }

    const __m256i acc0 = _mm256_add_epi32(acc0a, acc0b);
    const __m256i acc1 = _mm256_add_epi32(acc1a, acc1b);

    const __m256 scale = _mm256_set1_ps(INV_SCALE);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    #ifdef __FMA__
    const __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), scale, _mm256_load_ps(biases));
    const __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), scale, _mm256_load_ps(biases + 8));
    #else
    const __m256 v0 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc0), scale), _mm256_load_ps(biases));
    const __m256 v1 = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc1), scale), _mm256_load_ps(biases + 8));
    #endif
    const __m256 c0 = _mm256_min_ps(_mm256_max_ps(v0, zero), one);
    const __m256 c1 = _mm256_min_ps(_mm256_max_ps(v1, zero), one);
    _mm256_store_ps(hl2_dst, c0);
    _mm256_store_ps(hl2_dst + 8, c1);
    _mm256_store_ps(hl2_dst + K, _mm256_mul_ps(c0, c0));
    _mm256_store_ps(hl2_dst + K + 8, _mm256_mul_ps(c1, c1));

#else
    std::array<i32, K> acc {};

    for (usize i = 0; i < nnz_count; ++i)
    {
        const usize idx = nnz[i];
        const u8* a = act + idx * 4;
        const i8* w = weights_t + idx * CHUNK_STRIDE;
        for (usize o = 0; o < K; ++o)
        {
            const i8* wo = w + o * 4;
            acc[o] += static_cast<i32>(a[0]) * static_cast<i32>(wo[0]) + static_cast<i32>(a[1]) * static_cast<i32>(wo[1]) +
                      static_cast<i32>(a[2]) * static_cast<i32>(wo[2]) + static_cast<i32>(a[3]) * static_cast<i32>(wo[3]);
        }
    }

    for (usize o = 0; o < K; ++o)
    {
        const f32 v1 = static_cast<f32>(acc[o]) * INV_SCALE + biases[o];
        const f32 c = std::clamp(v1, 0.0f, 1.0f);
        hl2_dst[o] = c;
        hl2_dst[o + K] = c * c;
    }
#endif
}

// L2 + L3 forward with transposed L2 weights:

template <usize M, usize K>
[[nodiscard]] inline f32 forward_l2_l3(
    const f32* __restrict hl2, const f32* __restrict l2_weights_t, const f32* __restrict l2_biases,
    const f32* __restrict l3_weights, f32 l3_bias
)
{
    static_assert(K == 32, "Specialized for L2_OUT == 32");

#if defined(PLUME_SIMD_AVX512)
    __m512 acc0 = _mm512_load_ps(l2_biases);
    __m512 acc1 = _mm512_load_ps(l2_biases + 16);

    for (usize i = 0; i < M; ++i)
    {
        const f32 x = hl2[i];
        if (x == 0.0f) continue;
        const __m512 vx = _mm512_set1_ps(x);
        const f32* w = l2_weights_t + i * K;
        acc0 = _mm512_fmadd_ps(vx, _mm512_load_ps(w), acc0);
        acc1 = _mm512_fmadd_ps(vx, _mm512_load_ps(w + 16), acc1);
    }

    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 c0 = _mm512_min_ps(_mm512_max_ps(acc0, zero), one);
    const __m512 c1 = _mm512_min_ps(_mm512_max_ps(acc1, zero), one);

    __m512 sum = _mm512_mul_ps(_mm512_mul_ps(c0, c0), _mm512_load_ps(l3_weights));
    sum = _mm512_fmadd_ps(_mm512_mul_ps(c1, c1), _mm512_load_ps(l3_weights + 16), sum);
    return l3_bias + _mm512_reduce_add_ps(sum);

#elif defined(PLUME_SIMD_AVX2)
    __m256 acc0 = _mm256_load_ps(l2_biases);
    __m256 acc1 = _mm256_load_ps(l2_biases + 8);
    __m256 acc2 = _mm256_load_ps(l2_biases + 16);
    __m256 acc3 = _mm256_load_ps(l2_biases + 24);

    for (usize i = 0; i < M; ++i)
    {
        const f32 x = hl2[i];
        if (x == 0.0f) continue;
        const __m256 vx = _mm256_set1_ps(x);
        const f32* w = l2_weights_t + i * K;
    #ifdef __FMA__
        acc0 = _mm256_fmadd_ps(vx, _mm256_load_ps(w), acc0);
        acc1 = _mm256_fmadd_ps(vx, _mm256_load_ps(w + 8), acc1);
        acc2 = _mm256_fmadd_ps(vx, _mm256_load_ps(w + 16), acc2);
        acc3 = _mm256_fmadd_ps(vx, _mm256_load_ps(w + 24), acc3);
    #else
        acc0 = _mm256_add_ps(_mm256_mul_ps(vx, _mm256_load_ps(w)), acc0);
        acc1 = _mm256_add_ps(_mm256_mul_ps(vx, _mm256_load_ps(w + 8)), acc1);
        acc2 = _mm256_add_ps(_mm256_mul_ps(vx, _mm256_load_ps(w + 16)), acc2);
        acc3 = _mm256_add_ps(_mm256_mul_ps(vx, _mm256_load_ps(w + 24)), acc3);
    #endif
    }

    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 c0 = _mm256_min_ps(_mm256_max_ps(acc0, zero), one);
    const __m256 c1 = _mm256_min_ps(_mm256_max_ps(acc1, zero), one);
    const __m256 c2 = _mm256_min_ps(_mm256_max_ps(acc2, zero), one);
    const __m256 c3 = _mm256_min_ps(_mm256_max_ps(acc3, zero), one);

    __m256 sum = _mm256_mul_ps(_mm256_mul_ps(c0, c0), _mm256_load_ps(l3_weights));
    #ifdef __FMA__
    sum = _mm256_fmadd_ps(_mm256_mul_ps(c1, c1), _mm256_load_ps(l3_weights + 8), sum);
    sum = _mm256_fmadd_ps(_mm256_mul_ps(c2, c2), _mm256_load_ps(l3_weights + 16), sum);
    sum = _mm256_fmadd_ps(_mm256_mul_ps(c3, c3), _mm256_load_ps(l3_weights + 24), sum);
    #else
    sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_mul_ps(c1, c1), _mm256_load_ps(l3_weights + 8)));
    sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_mul_ps(c2, c2), _mm256_load_ps(l3_weights + 16)));
    sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_mul_ps(c3, c3), _mm256_load_ps(l3_weights + 24)));
    #endif

    // Horizontal sum of 8 floats
    const __m128 lo = _mm256_castps256_ps128(sum);
    const __m128 hi = _mm256_extractf128_ps(sum, 1);
    const __m128 s4 = _mm_add_ps(lo, hi);
    const __m128 shuf = _mm_movehdup_ps(s4);
    const __m128 s2 = _mm_add_ps(s4, shuf);
    const __m128 s1 = _mm_add_ss(s2, _mm_movehl_ps(s2, s2));
    return l3_bias + _mm_cvtss_f32(s1);

#else
    std::array<f32, K> acc;
    for (usize o = 0; o < K; ++o) acc[o] = l2_biases[o];

    for (usize i = 0; i < M; ++i)
    {
        const f32 x = hl2[i];
        if (x == 0.0f) continue;
        const f32* w = l2_weights_t + i * K;
        for (usize o = 0; o < K; ++o) acc[o] += x * w[o];
    }

    f32 out = l3_bias;
    for (usize o = 0; o < K; ++o)
    {
        const f32 c = std::clamp(acc[o], 0.0f, 1.0f);
        out += (c * c) * l3_weights[o];
    }
    return out;
#endif
}

} // namespace PLUME_OP_NAMESPACE

#ifdef PLUME_SIMD_AVX512
    #undef PLUME_SIMD_AVX512
#endif
#ifdef PLUME_SIMD_AVX512_VNNI
    #undef PLUME_SIMD_AVX512_VNNI
#endif
#ifdef PLUME_SIMD_AVX2
    #undef PLUME_SIMD_AVX2
#endif
#ifdef PLUME_SIMD_AVX_VNNI
    #undef PLUME_SIMD_AVX_VNNI
#endif
