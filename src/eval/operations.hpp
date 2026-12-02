#pragma once

#include "chess/defines.hpp"

#include <algorithm>
#include <span>

namespace op
{

template <usize N>
inline void sub_add(i16* __restrict dst, const i16* __restrict src, const i16* __restrict sub1, const i16* __restrict add1)
{
    for (usize i = 0; i < N; ++i) dst[i] = static_cast<i16>(src[i] - sub1[i] + add1[i]);
}

template <usize N>
inline void sub_sub_add(
    i16* __restrict dst, const i16* __restrict src, const i16* __restrict sub1, const i16* __restrict sub2,
    const i16* __restrict add1
)
{
    for (usize i = 0; i < N; ++i) dst[i] = static_cast<i16>(src[i] - sub1[i] - sub2[i] + add1[i]);
}

template <usize N>
inline void sub_sub_add_add(
    i16* __restrict dst, const i16* __restrict src, const i16* __restrict sub1, const i16* __restrict sub2,
    const i16* __restrict add1, const i16* __restrict add2
)
{
    for (usize i = 0; i < N; ++i) dst[i] = static_cast<i16>(src[i] - sub1[i] - sub2[i] + add1[i] + add2[i]);
}

template <usize N>
inline void update_finny_and_copy(
    i16* __restrict dst, i16* __restrict finny_acc, const i16* __restrict src_acc, std::span<const usize> adds,
    std::span<const usize> subs, const i16* __restrict weights
)
{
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
}

template <usize HalfN, i16 QA>
inline void crelu_pairwise(u16* __restrict dst, const i16* __restrict src)
{
    for (usize i = 0; i < HalfN; ++i)
    {
        const u16 a = static_cast<u16>(std::clamp<i16>(src[i], 0, QA));
        const u16 b = static_cast<u16>(std::clamp<i16>(src[i + HalfN], 0, QA));
        dst[i] = static_cast<u16>(a * b);
    }
}

template <usize M, usize K, i16 QA, i16 QB>
inline void
forward_l1(f32* __restrict hl2_dst, const u16* __restrict act, const i8* __restrict weights, const f32* __restrict biases)
{
    constexpr f32 INV_SCALE = 1.0f / static_cast<f32>(static_cast<i32>(QA) * static_cast<i32>(QA) * static_cast<i32>(QB));

    for (usize o = 0; o < K; ++o)
    {
        const i8* w = weights + o * M;
        i32 sum = 0;
        for (usize i = 0; i < M; ++i) sum += static_cast<i32>(act[i]) * static_cast<i32>(w[i]);

        const f32 v1 = static_cast<f32>(sum) * INV_SCALE + biases[o];
        const f32 c = std::clamp(v1, 0.0f, 1.0f);
        hl2_dst[o] = c;
        hl2_dst[o + K] = c * c;
    }
}

template <usize M, usize K>
[[nodiscard]] inline f32 forward_l2_l3(
    const f32* __restrict hl2, const f32* __restrict l2_weights, const f32* __restrict l2_biases,
    const f32* __restrict l3_weights, f32 l3_bias
)
{
    f32 out = l3_bias;
    for (usize o = 0; o < K; ++o)
    {
        const f32* w2 = l2_weights + o * M;
        f32 sum = l2_biases[o];
        for (usize i = 0; i < M; ++i) sum += hl2[i] * w2[i];

        const f32 c = std::clamp(sum, 0.0f, 1.0f);
        out += (c * c) * l3_weights[o];
    }
    return out;
}

} // namespace op
