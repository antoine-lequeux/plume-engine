#pragma once

#include "defines.hpp"
#include "magic.hpp"

namespace priv
{

constexpr Bitboard ray(Square sq, Direction d)
{
    Bitboard result = Bitboard::EMPTY;
    Bitboard curr = Bitboard::from_square(sq).shift(d);
    while (curr)
    {
        result |= curr;
        curr = curr.shift(d);
    }
    return result;
}

constexpr SquareArray<Bitboard> build_knight_attacks()
{
    SquareArray<Bitboard> attacks {};
    for (Square sq : Square::all())
    {
        const Bitboard b = Bitboard::from_square(sq);
        attacks[sq] = b.shift(Direction::N).shift(Direction::NE) | b.shift(Direction::N).shift(Direction::NW) |
                      b.shift(Direction::S).shift(Direction::SE) | b.shift(Direction::S).shift(Direction::SW) |
                      b.shift(Direction::E).shift(Direction::NE) | b.shift(Direction::E).shift(Direction::SE) |
                      b.shift(Direction::W).shift(Direction::NW) | b.shift(Direction::W).shift(Direction::SW);
    }
    return attacks;
}

constexpr SquareArray<Bitboard> build_king_attacks()
{
    SquareArray<Bitboard> attacks {};
    for (Square sq : Square::all())
    {
        const Bitboard b = Bitboard::from_square(sq);
        attacks[sq] = b.shift(Direction::N) | b.shift(Direction::S) | b.shift(Direction::E) | b.shift(Direction::W) |
                      b.shift(Direction::NE) | b.shift(Direction::NW) | b.shift(Direction::SE) | b.shift(Direction::SW);
    }
    return attacks;
}

constexpr ColorArray<SquareArray<Bitboard>> build_pawn_attacks()
{
    ColorArray<SquareArray<Bitboard>> attacks {};
    for (Square sq : Square::all())
    {
        const Bitboard b = Bitboard::from_square(sq);
        attacks[Color::WHITE][sq] = b.shift(Direction::NE) | b.shift(Direction::NW);
        attacks[Color::BLACK][sq] = b.shift(Direction::SE) | b.shift(Direction::SW);
    }
    return attacks;
}

constexpr SquareArray<Bitboard> build_rook_empty_attacks()
{
    SquareArray<Bitboard> attacks {};
    for (Square sq : Square::all())
        attacks[sq] = ray(sq, Direction::N) | ray(sq, Direction::S) | ray(sq, Direction::E) | ray(sq, Direction::W);
    return attacks;
}

constexpr SquareArray<Bitboard> build_bishop_empty_attacks()
{
    SquareArray<Bitboard> attacks {};
    for (Square sq : Square::all())
        attacks[sq] = ray(sq, Direction::NE) | ray(sq, Direction::NW) | ray(sq, Direction::SE) | ray(sq, Direction::SW);
    return attacks;
}

constexpr SquareArray<SquareArray<Bitboard>> build_between()
{
    SquareArray<SquareArray<Bitboard>> table {};
    for (Square from : Square::all())
    {
        for (Direction d : Direction::all())
        {
            Bitboard between = Bitboard::EMPTY;
            Bitboard curr = Bitboard::from_square(from).shift(d);
            while (curr)
            {
                table[from][curr.lsb()] = between;
                between |= curr;
                curr = curr.shift(d);
            }
        }
    }
    return table;
}

constexpr SquareArray<SquareArray<Bitboard>> build_line()
{
    SquareArray<SquareArray<Bitboard>> table {};
    for (Square from : Square::all())
    {
        for (Direction d : Direction::all())
        {
            const Bitboard full_line = ray(from, d) | Bitboard::from_square(from) | ray(from, -d);
            Bitboard curr = Bitboard::from_square(from).shift(d);
            while (curr)
            {
                table[from][curr.lsb()] = full_line;
                curr = curr.shift(d);
            }
        }
    }
    return table;
}

constexpr SquareArray<CastlingRights> build_castling_masks()
{
    SquareArray<CastlingRights> masks {};
    masks.fill(CastlingRights::ALL);

    masks[Square::E1] = ~CastlingRights::WHITE;
    masks[Square::H1] = ~CastlingRights::WHITE_OO;
    masks[Square::A1] = ~CastlingRights::WHITE_OOO;

    masks[Square::E8] = ~CastlingRights::BLACK;
    masks[Square::H8] = ~CastlingRights::BLACK_OO;
    masks[Square::A8] = ~CastlingRights::BLACK_OOO;

    return masks;
}

inline constexpr auto KNIGHT_ATTACKS = build_knight_attacks();
inline constexpr auto KING_ATTACKS = build_king_attacks();
inline constexpr auto PAWN_ATTACKS = build_pawn_attacks();
inline constexpr auto ROOK_EMPTY_ATTACKS = build_rook_empty_attacks();
inline constexpr auto BISHOP_EMPTY_ATTACKS = build_bishop_empty_attacks();
inline constexpr auto BETWEEN = build_between();
inline constexpr auto LINE = build_line();
inline constexpr auto CASTLING_MASKS = build_castling_masks();

} // namespace priv

namespace attacks
{

[[nodiscard]] constexpr Bitboard knight(Square sq)
{
    __ASSERT__(sq.raw < 64);
    return priv::KNIGHT_ATTACKS[sq];
}

[[nodiscard]] constexpr Bitboard king(Square sq)
{
    __ASSERT__(sq.raw < 64);
    return priv::KING_ATTACKS[sq];
}

// Squares attacked by a pawn of this color on 'sq'
[[nodiscard]] constexpr Bitboard pawn(Square sq, Color color)
{
    __ASSERT__(sq.raw < 64);
    __ASSERT__(color.raw < 2);
    return priv::PAWN_ATTACKS[color][sq];
}

[[nodiscard]] constexpr Bitboard rook_empty(Square sq)
{
    __ASSERT__(sq.raw < 64);
    return priv::ROOK_EMPTY_ATTACKS[sq];
}

[[nodiscard]] constexpr Bitboard bishop_empty(Square sq)
{
    __ASSERT__(sq.raw < 64);
    return priv::BISHOP_EMPTY_ATTACKS[sq];
}

[[nodiscard]] inline Bitboard rook(Square sq, Bitboard occ)
{
    __ASSERT__(sq.raw < 64);
    const Magic& m = ROOK_MAGICS[sq];
    return m.attacks[m.index(occ)];
}

[[nodiscard]] inline Bitboard bishop(Square sq, Bitboard occ)
{
    __ASSERT__(sq.raw < 64);
    const Magic& m = BISHOP_MAGICS[sq];
    return m.attacks[m.index(occ)];
}

[[nodiscard]] inline Bitboard queen(Square sq, Bitboard occ)
{
    __ASSERT__(sq.raw < 64);
    return rook(sq, occ) | bishop(sq, occ);
}
} // namespace attacks

// Squares strictly between two aligned squares
[[nodiscard]] constexpr Bitboard squares_between(Square from, Square to)
{
    __ASSERT__(from.raw < 64);
    __ASSERT__(to.raw < 64);
    return priv::BETWEEN[from][to];
}

// All squares on the line through two aligned squares, including those squares
[[nodiscard]] constexpr Bitboard line_through(Square from, Square to)
{
    __ASSERT__(from.raw < 64);
    __ASSERT__(to.raw < 64);
    return priv::LINE[from][to];
}

[[nodiscard]] constexpr CastlingRights castling_mask(Square sq)
{
    __ASSERT__(sq.raw < 64);
    return priv::CASTLING_MASKS[sq];
}
