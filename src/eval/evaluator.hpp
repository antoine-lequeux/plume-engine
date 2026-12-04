#pragma once

#include "chess/position.hpp"
#include "features.hpp"
#include "network.hpp"

#include <array>
#include <cstddef>

namespace nnue
{

struct alignas(64) ValueNetwork
{
    std::array<Accumulator<i16, FT_SIZE>, NUM_INPUTS> l0_weights;
    Accumulator<i16, FT_SIZE> l0_biases;
    std::array<std::array<std::array<i8, FT_SIZE>, L1_OUT>, NUM_OUTPUT_BUCKETS> l1_weights;
    std::array<std::array<f32, L1_OUT>, NUM_OUTPUT_BUCKETS> l1_biases;
    std::array<std::array<std::array<f32, 2 * L1_OUT>, L2_OUT>, NUM_OUTPUT_BUCKETS> l2_weights;
    std::array<std::array<f32, L2_OUT>, NUM_OUTPUT_BUCKETS> l2_biases;
    std::array<std::array<f32, L2_OUT>, NUM_OUTPUT_BUCKETS> l3_weights;
    std::array<f32, NUM_OUTPUT_BUCKETS> l3_biases;
};

static_assert(sizeof(ValueNetwork) == 37983808, "ValueNetwork layout does not match binary size");
static_assert(offsetof(ValueNetwork, l1_biases) % 64 == 0, "l1_biases must be 64-byte aligned");
static_assert(offsetof(ValueNetwork, l2_biases) % 64 == 0, "l2_biases must be 64-byte aligned");
static_assert(offsetof(ValueNetwork, l3_weights) % 64 == 0, "l3_weights must be 64-byte aligned");

struct alignas(64) PreparedWeights
{
    std::array<std::array<std::array<i8, L1_OUT * 4>, FT_SIZE / 4>, NUM_OUTPUT_BUCKETS> l1_weights_t;
    std::array<std::array<std::array<f32, L2_OUT>, 2 * L1_OUT>, NUM_OUTPUT_BUCKETS> l2_weights_t;

    [[nodiscard]] static PreparedWeights prepare(const ValueNetwork& net)
    {
        PreparedWeights pw {};
        for (usize b = 0; b < NUM_OUTPUT_BUCKETS; ++b)
        {
            for (usize c = 0; c < FT_SIZE / 4; ++c)
            {
                for (usize o = 0; o < L1_OUT; ++o)
                    for (usize lane = 0; lane < 4; ++lane)
                        pw.l1_weights_t[b][c][o * 4 + lane] = net.l1_weights[b][o][c * 4 + lane];
            }
            for (usize i = 0; i < 2 * L1_OUT; ++i)
                for (usize o = 0; o < L2_OUT; ++o) pw.l2_weights_t[b][i][o] = net.l2_weights[b][o][i];
        }
        return pw;
    }
};

struct alignas(64) FinnyEntry
{
    Accumulator<i16, FT_SIZE> acc;
    PieceArray<Bitboard> pieces {};
    bool initialized = false;

    [[nodiscard]] constexpr bool operator==(const FinnyEntry&) const = default;
};

struct alignas(64) StackEntry
{
    ColorArray<Accumulator<i16, FT_SIZE>> acc;
    ColorArray<u64> hash {};
    ColorArray<bool> valid {};
};

struct alignas(64) EvaluatorState
{
    static constexpr usize MAX_PLY = 512;
    static constexpr usize MAX_INCREMENTAL_STEPS = 4;

    ColorArray<std::array<FinnyEntry, NUM_FINNY_BUCKETS>> finny {};
    std::array<StackEntry, MAX_PLY> stack {};
};

namespace detail
{

[[nodiscard]] inline const ValueNetwork& value_network()
{
    __ASSERT__(VALUE_DATA_SIZE == sizeof(ValueNetwork));
    return *reinterpret_cast<const ValueNetwork*>(VALUE_DATA);
}

alignas(64) extern EvaluatorState g_evaluator;
alignas(64) extern const PreparedWeights g_prepared;

} // namespace detail

namespace dispatch
{

#ifdef PLUME_RUNTIME_DISPATCH
[[nodiscard]] Score evaluate_scalar(const Position& pos);
[[nodiscard]] Score evaluate_avx2(const Position& pos);
[[nodiscard]] Score evaluate_avx_vnni(const Position& pos);
[[nodiscard]] Score evaluate_avx512(const Position& pos);
[[nodiscard]] Score evaluate_avx512_vnni(const Position& pos);
#else
[[nodiscard]] Score evaluate_native(const Position& pos);
#endif

} // namespace dispatch

} // namespace nnue
