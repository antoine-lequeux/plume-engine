#pragma once

#include "defines.hpp"

struct Magic
{
    Bitboard mask;
    u64 magic;
    const Bitboard* attacks;
    u32 shift;

    [[nodiscard]] constexpr usize index(Bitboard occ) const { return static_cast<usize>(((occ & mask).raw * magic) >> shift); }

    [[nodiscard]] constexpr bool operator==(const Magic&) const = default;
};

extern SquareArray<Magic> ROOK_MAGICS;
extern SquareArray<Magic> BISHOP_MAGICS;

void init_magic();
