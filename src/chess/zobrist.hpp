#pragma once

#include "defines.hpp"

class Position;

namespace zobrist
{
class PRNG
{
    u64 s;

public:

    constexpr explicit PRNG(u64 seed) : s(seed) {}

    constexpr u64 rand()
    {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }
};

struct ZobristData
{
    PieceArray<SquareArray<u64>> piece_keys {};
    CastlingArray<u64> castling_keys {};
    SquareArray<u64> ep_keys {};
    u64 side_key {};
};

[[nodiscard]] consteval ZobristData generate_zobrist_keys()
{
    ZobristData data {};
    PRNG rng(12345678);

    for (Piece p : Piece::all())
        for (Square sq : Square::all()) data.piece_keys[p][sq] = rng.rand();

    for (CastlingRights right : CastlingRights::all()) data.castling_keys[right] = rng.rand();

    for (Square sq : Square::all()) data.ep_keys[sq] = rng.rand();

    data.side_key = rng.rand();

    return data;
}

inline constexpr ZobristData ZOBRIST_DATA = generate_zobrist_keys();

inline constexpr const PieceArray<SquareArray<u64>>& PIECE_KEYS = ZOBRIST_DATA.piece_keys;
inline constexpr const CastlingArray<u64>& CASTLING_KEYS = ZOBRIST_DATA.castling_keys;
inline constexpr const SquareArray<u64>& EP_KEYS = ZOBRIST_DATA.ep_keys;
inline constexpr u64 SIDE_KEY = ZOBRIST_DATA.side_key;

[[nodiscard]] constexpr u64 piece_key(Piece p, Square sq)
{
    __ASSERT__(p.raw < 12);
    __ASSERT__(sq.raw < 64);
    return PIECE_KEYS[p][sq];
}

[[nodiscard]] constexpr u64 castling_key(CastlingRights cr)
{
    __ASSERT__(cr.raw < 16);
    return CASTLING_KEYS[cr];
}

[[nodiscard]] constexpr u64 ep_key(Square sq)
{
    __ASSERT__(sq.raw < 64);
    return EP_KEYS[sq];
}

[[nodiscard]] constexpr u64 side_key()
{
    return SIDE_KEY;
}

[[nodiscard]] u64 compute_hash(const Position& pos);
} // namespace zobrist