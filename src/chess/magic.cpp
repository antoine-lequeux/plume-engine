#include "magic.hpp"

SquareArray<Magic> ROOK_MAGICS {};
SquareArray<Magic> BISHOP_MAGICS {};

namespace
{

constexpr usize ROOK_TABLE_SIZE = 0x19000;
constexpr usize BISHOP_TABLE_SIZE = 0x1480;

Bitboard ROOK_TABLE[ROOK_TABLE_SIZE];
Bitboard BISHOP_TABLE[BISHOP_TABLE_SIZE];

// clang-format off

constexpr SquareArray<u64> ROOK_MAGIC_NUMBERS {std::array<u64, 64> {
    0x0080001020400080, 0x0040001000200040, 0x0080081000200080, 0x0080040800100080, 0x0080020400080080,
    0x0080010200040080, 0x0080008001000200, 0x0080002040800100, 0x0000800020400080, 0x0000400020005000,
    0x0000801000200080, 0x0000800800100080, 0x0000800400080080, 0x0000800200040080, 0x0000800100020080,
    0x0000800040800100, 0x0000208000400080, 0x0000404000201000, 0x0000808010002000, 0x0000808008001000,
    0x0000808004000800, 0x0000808002000400, 0x0000010100020004, 0x0000020000408104, 0x0000208080004000,
    0x0000200040005000, 0x0000100080200080, 0x0000080080100080, 0x0000040080080080, 0x0000020080040080,
    0x0000010080800200, 0x0000800080004100, 0x0000204000800080, 0x0000200040401000, 0x0000100080802000,
    0x0000080080801000, 0x0000040080800800, 0x0000020080800400, 0x0000020001010004, 0x0000800040800100,
    0x0000204000808000, 0x0000200040008080, 0x0000100020008080, 0x0000080010008080, 0x0000040008008080,
    0x0000020004008080, 0x0000010002008080, 0x0000004081020004, 0x0000204000800080, 0x0000200040008080,
    0x0000100020008080, 0x0000080010008080, 0x0000040008008080, 0x0000020004008080, 0x0000800100020080,
    0x0000800041000080, 0x00FFFCDDFCED714A, 0x007FFCDDFCED714A, 0x003FFFCDFFD88096, 0x0000040810002101,
    0x0001000204080011, 0x0001000204000801, 0x0001000082000401, 0x0001FFFAABFAD1A2
}};

constexpr SquareArray<u64> BISHOP_MAGIC_NUMBERS {std::array<u64, 64> {
    0x0002020202020200, 0x0002020202020000, 0x0004010202000000, 0x0004040080000000, 0x0001104000000000,
    0x0000821040000000, 0x0000410410400000, 0x0000104104104000, 0x0000040404040400, 0x0000020202020200,
    0x0000040102020000, 0x0000040400800000, 0x0000011040000000, 0x0000008210400000, 0x0000004104104000,
    0x0000002082082000, 0x0004000808080800, 0x0002000404040400, 0x0001000202020200, 0x0000800802004000,
    0x0000800400A00000, 0x0000200100884000, 0x0000400082082000, 0x0000200041041000, 0x0002080010101000,
    0x0001040008080800, 0x0000208004010400, 0x0000404004010200, 0x0000840000802000, 0x0000404002011000,
    0x0000808001041000, 0x0000404000820800, 0x0001041000202000, 0x0000820800101000, 0x0000104400080800,
    0x0000020080080080, 0x0000404040040100, 0x0000808100020100, 0x0001010100020800, 0x0000808080010400,
    0x0000820820004000, 0x0000410410002000, 0x0000082088001000, 0x0000002011000800, 0x0000080100400400,
    0x0001010101000200, 0x0002020202000400, 0x0001010101000200, 0x0000410410400000, 0x0000208208200000,
    0x0000002084100000, 0x0000000020880000, 0x0000001002020000, 0x0000040408020000, 0x0004040404040000,
    0x0002020202020000, 0x0000104104104000, 0x0000002082082000, 0x0000000020841000, 0x0000000000208800,
    0x0000000010020200, 0x0000000404080200, 0x0000040404040400, 0x0002020202020200
}};

// clang-format on

constexpr Bitboard rook_mask(Square sq)
{
    Bitboard mask = Bitboard::EMPTY;
    constexpr std::array<Direction, 4> ORTHOGONAL = {Direction::N, Direction::S, Direction::E, Direction::W};
    for (Direction d : ORTHOGONAL)
    {
        Bitboard curr = Bitboard::from_square(sq).shift(d);
        while (curr.shift(d).is_not_empty())
        {
            mask |= curr;
            curr = curr.shift(d);
        }
    }
    return mask;
}

constexpr Bitboard bishop_mask(Square sq)
{
    Bitboard mask = Bitboard::EMPTY;
    constexpr std::array<Direction, 4> DIAGONAL = {Direction::NE, Direction::NW, Direction::SE, Direction::SW};
    for (Direction d : DIAGONAL)
    {
        Bitboard curr = Bitboard::from_square(sq).shift(d);
        while (curr.shift(d).is_not_empty())
        {
            mask |= curr;
            curr = curr.shift(d);
        }
    }
    return mask;
}

constexpr Bitboard rook_attacks_slow(Square sq, Bitboard occ)
{
    Bitboard attacks = Bitboard::EMPTY;
    constexpr std::array<Direction, 4> ORTHOGONAL = {Direction::N, Direction::S, Direction::E, Direction::W};
    for (Direction d : ORTHOGONAL)
    {
        Bitboard curr = Bitboard::from_square(sq).shift(d);
        while (curr.is_not_empty())
        {
            attacks |= curr;
            if ((curr & occ).is_not_empty()) break;
            curr = curr.shift(d);
        }
    }
    return attacks;
}

constexpr Bitboard bishop_attacks_slow(Square sq, Bitboard occ)
{
    Bitboard attacks = Bitboard::EMPTY;
    constexpr std::array<Direction, 4> DIAGONAL = {Direction::NE, Direction::NW, Direction::SE, Direction::SW};
    for (Direction d : DIAGONAL)
    {
        Bitboard curr = Bitboard::from_square(sq).shift(d);
        while (curr.is_not_empty())
        {
            attacks |= curr;
            if ((curr & occ).is_not_empty()) break;
            curr = curr.shift(d);
        }
    }
    return attacks;
}

constexpr Bitboard index_to_occupancy(usize index, Bitboard mask)
{
    Bitboard occ = Bitboard::EMPTY;
    u32 j = 0;
    while (mask.is_not_empty())
    {
        const Square sq = mask.pop_lsb();
        if ((index & (1ULL << j)) != 0) occ |= sq;
        j++;
    }
    return occ;
}

} // namespace

void init_magic()
{
    Bitboard* rook_ptr = ROOK_TABLE;
    Bitboard* bishop_ptr = BISHOP_TABLE;

    for (Square sq : Square::all())
    {
        Magic& rook_m = ROOK_MAGICS[sq];
        rook_m.mask = rook_mask(sq);
        rook_m.magic = ROOK_MAGIC_NUMBERS[sq];
        rook_m.shift = static_cast<u32>(64 - rook_m.mask.popcount());
        rook_m.attacks = rook_ptr;

        const usize rook_size = 1ULL << rook_m.mask.popcount();
        for (usize i = 0; i < rook_size; i++)
        {
            const Bitboard occ = index_to_occupancy(i, rook_m.mask);
            const usize idx = rook_m.index(occ);
            rook_ptr[idx] = rook_attacks_slow(sq, occ);
        }
        rook_ptr += rook_size;

        Magic& bishop_m = BISHOP_MAGICS[sq];
        bishop_m.mask = bishop_mask(sq);
        bishop_m.magic = BISHOP_MAGIC_NUMBERS[sq];
        bishop_m.shift = static_cast<u32>(64 - bishop_m.mask.popcount());
        bishop_m.attacks = bishop_ptr;

        const usize bishop_size = 1ULL << bishop_m.mask.popcount();
        for (usize i = 0; i < bishop_size; i++)
        {
            const Bitboard occ = index_to_occupancy(i, bishop_m.mask);
            const usize idx = bishop_m.index(occ);
            bishop_ptr[idx] = bishop_attacks_slow(sq, occ);
        }
        bishop_ptr += bishop_size;
    }
}
