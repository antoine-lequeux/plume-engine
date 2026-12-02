#pragma once

#include "chess/position.hpp"

#include <array>

namespace nnue
{

constexpr usize FT_SIZE = 1536;
constexpr usize HALF_FT_SIZE = FT_SIZE / 2;

constexpr usize NUM_INPUT_BUCKETS = 16;
constexpr usize NUM_FEATURES = 768;
constexpr usize NUM_INPUTS = NUM_INPUT_BUCKETS * NUM_FEATURES;
constexpr usize NUM_FINNY_BUCKETS = NUM_INPUT_BUCKETS * 2;

constexpr usize NUM_OUTPUT_BUCKETS = 8;
constexpr usize L1_OUT = 16;
constexpr usize L2_OUT = 32;

constexpr i16 QA = 255;
constexpr i16 QB = 64;
constexpr i32 SCALE = 100;

template <typename T, usize N>
struct alignas(64) Accumulator
{
    std::array<T, N> vals;

    [[nodiscard]] constexpr T& operator[](usize idx)
    {
        __ASSERT__(idx < N);
        return vals[idx];
    }

    [[nodiscard]] constexpr const T& operator[](usize idx) const
    {
        __ASSERT__(idx < N);
        return vals[idx];
    }

    [[nodiscard]] constexpr T* data() { return vals.data(); }
    [[nodiscard]] constexpr const T* data() const { return vals.data(); }

    [[nodiscard]] constexpr bool operator==(const Accumulator&) const = default;
};

static_assert(std::is_standard_layout_v<Accumulator<i16, FT_SIZE>>);
static_assert(sizeof(Accumulator<i16, FT_SIZE>) == FT_SIZE * sizeof(i16));

// clang-format off
inline constexpr std::array<u8, 32> BUCKET_LAYOUT = {
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  8,  9,  9,
     8,  8,  9,  9,
    10, 10, 11, 11,
    10, 10, 11, 11,
    12, 12, 13, 13,
    14, 14, 15, 15,
};
// clang-format on

struct KingBucketInfo
{
    u16 bucket_offset;
    u8 flip;
    u8 finny_idx;

    [[nodiscard]] constexpr bool operator==(const KingBucketInfo&) const = default;
};

[[nodiscard]] consteval ColorArray<SquareArray<KingBucketInfo>> build_king_bucket_info()
{
    ColorArray<SquareArray<KingBucketInfo>> table {};
    for (Color persp : Color::all())
    {
        for (Square ksq : Square::all())
        {
            const u8 mirror = (ksq.raw & 7) >= 4 ? 1 : 0;
            const u8 flip = static_cast<u8>((persp == Color::BLACK ? 56 : 0) ^ (mirror ? 7 : 0));
            const u8 rel_sq = ksq.raw ^ flip;
            const usize layout_idx = static_cast<usize>(((rel_sq >> 3) << 2) | (rel_sq & 3));
            const u8 bucket = BUCKET_LAYOUT[layout_idx];
            const u16 bucket_offset = static_cast<u16>(bucket) * static_cast<u16>(NUM_FEATURES);
            const u8 finny_idx = static_cast<u8>((mirror << 4) | bucket);

            table[persp][ksq] = KingBucketInfo {bucket_offset, flip, finny_idx};
        }
    }
    return table;
}

[[nodiscard]] consteval ColorArray<PieceArray<u16>> build_piece_offsets()
{
    ColorArray<PieceArray<u16>> table {};
    for (Color persp : Color::all())
    {
        for (Piece p : Piece::all())
        {
            const u8 rel_c = p.color().raw ^ persp.raw;
            const u8 pt = p.piece_type().raw;
            table[persp][p] = static_cast<u16>((rel_c * 6 + pt) * 64);
        }
    }
    return table;
}

inline constexpr ColorArray<SquareArray<KingBucketInfo>> KING_BUCKET_INFO = build_king_bucket_info();
inline constexpr ColorArray<PieceArray<u16>> PIECE_OFFSET = build_piece_offsets();

[[nodiscard]] constexpr KingBucketInfo king_bucket_info(Color persp, Square ksq)
{
    __ASSERT__(persp.raw < 2);
    __ASSERT__(ksq.raw < 64);
    return KING_BUCKET_INFO[persp][ksq];
}

[[nodiscard]] constexpr usize feature_index(Color persp, KingBucketInfo info, Piece p, Square sq)
{
    __ASSERT__(persp.raw < 2);
    __ASSERT__(p.raw < 12);
    __ASSERT__(sq.raw < 64);
    const usize idx = static_cast<usize>(info.bucket_offset) + PIECE_OFFSET[persp][p] + (sq.raw ^ info.flip);
    __ASSERT__(idx < NUM_INPUTS);
    return idx;
}

[[nodiscard]] inline usize output_bucket(const Position& pos)
{
    const u32 count = pos.occupancy().popcount();
    __ASSERT__(count >= 2 && count <= 32);
    return static_cast<usize>((count - 2) / 4);
}

} // namespace nnue
