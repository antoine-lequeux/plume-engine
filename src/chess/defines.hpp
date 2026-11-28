#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <type_traits>

using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using usize = std::size_t;

using f32 = float;
using f64 = double;

using Score = i16;
using Ply = i32;

constexpr Score INF = 12000;
constexpr Score MATE_VALUE = 11000;
constexpr Score MATE_THRESHOLD = MATE_VALUE - 1000;
constexpr Score NO_EVAL = -INF;
constexpr Ply MAX_PLY = 128;

#if defined(NDEBUG)
    #define __ASSERT__(condition) [[assume(condition)]]
#else
    #define __ASSERT__(condition) assert(condition)
#endif

struct Color
{
    u8 raw;

    constexpr Color() = default;
    explicit constexpr Color(u8 v) : raw(v) {}

    static const Color WHITE;
    static const Color BLACK;

    [[nodiscard]] constexpr usize as_index(this Color self)
    {
        __ASSERT__(self.raw < 2);
        return static_cast<usize>(self.raw);
    }

    [[nodiscard]] static constexpr const std::array<Color, 2>& all();

    [[nodiscard]] constexpr Color operator!(this Color self)
    {
        __ASSERT__(self.raw < 2);
        return Color(self.raw ^ 1);
    }

    [[nodiscard]] constexpr bool operator==(const Color&) const = default;
};

inline constexpr Color Color::WHITE {0};
inline constexpr Color Color::BLACK {1};

inline constexpr const std::array<Color, 2>& Color::all()
{
    static constexpr std::array<Color, 2> ALL = {Color::WHITE, Color::BLACK};
    return ALL;
}

struct Direction
{
    i8 raw;

    constexpr Direction() = default;
    explicit constexpr Direction(i8 v) : raw(v) {}

    static const Direction N;
    static const Direction E;
    static const Direction S;
    static const Direction W;

    static const Direction NE;
    static const Direction NW;
    static const Direction SE;
    static const Direction SW;

    [[nodiscard]] static constexpr const std::array<Direction, 8>& all();

    [[nodiscard]] constexpr Direction operator*(this Direction self, i8 scale) { return Direction(self.raw * scale); }

    [[nodiscard]] constexpr Direction operator-(this Direction self) { return Direction(static_cast<i8>(-self.raw)); }

    [[nodiscard]] constexpr bool operator==(const Direction&) const = default;
};

inline constexpr Direction Direction::N {8};
inline constexpr Direction Direction::E {1};
inline constexpr Direction Direction::S {-8};
inline constexpr Direction Direction::W {-1};

inline constexpr Direction Direction::NE {9};
inline constexpr Direction Direction::NW {7};
inline constexpr Direction Direction::SE {-7};
inline constexpr Direction Direction::SW {-9};

inline constexpr const std::array<Direction, 8>& Direction::all()
{
    static constexpr std::array<Direction, 8> ALL = {Direction::N,  Direction::S,  Direction::E,  Direction::W,
                                                     Direction::NE, Direction::NW, Direction::SE, Direction::SW};
    return ALL;
}

[[nodiscard]] constexpr Direction pawn_push(Color c)
{
    return c == Color::WHITE ? Direction::N : Direction::S;
}

struct PieceType
{
    u8 raw;

    constexpr PieceType() = default;
    explicit constexpr PieceType(u8 v) : raw(v) {}

    static const PieceType PAWN;
    static const PieceType KNIGHT;
    static const PieceType BISHOP;
    static const PieceType ROOK;
    static const PieceType QUEEN;
    static const PieceType KING;
    static const PieceType NONE;

    [[nodiscard]] constexpr usize as_index(this PieceType self)
    {
        __ASSERT__(self.raw < 6);
        return static_cast<usize>(self.raw);
    }

    [[nodiscard]] static constexpr const std::array<PieceType, 6>& all();

    [[nodiscard]] constexpr u8 operator-(this PieceType self, PieceType rhs) { return self.raw - rhs.raw; }

    [[nodiscard]] constexpr bool operator==(const PieceType&) const = default;
};

inline constexpr PieceType PieceType::PAWN {0};
inline constexpr PieceType PieceType::KNIGHT {1};
inline constexpr PieceType PieceType::BISHOP {2};
inline constexpr PieceType PieceType::ROOK {3};
inline constexpr PieceType PieceType::QUEEN {4};
inline constexpr PieceType PieceType::KING {5};
inline constexpr PieceType PieceType::NONE {6};

inline constexpr const std::array<PieceType, 6>& PieceType::all()
{
    static constexpr std::array<PieceType, 6> ALL = {PieceType::PAWN, PieceType::KNIGHT, PieceType::BISHOP,
                                                     PieceType::ROOK, PieceType::QUEEN,  PieceType::KING};
    return ALL;
}

struct Piece
{
    u8 raw;

    constexpr Piece() = default;
    explicit constexpr Piece(u8 v) : raw(v) {}

    static const Piece WHITE_PAWN;
    static const Piece WHITE_KNIGHT;
    static const Piece WHITE_BISHOP;
    static const Piece WHITE_ROOK;
    static const Piece WHITE_QUEEN;
    static const Piece WHITE_KING;

    static const Piece BLACK_PAWN;
    static const Piece BLACK_KNIGHT;
    static const Piece BLACK_BISHOP;
    static const Piece BLACK_ROOK;
    static const Piece BLACK_QUEEN;
    static const Piece BLACK_KING;

    static const Piece NONE;

    [[nodiscard]] static constexpr Piece make(Color c, PieceType pt) { return Piece(static_cast<u8>(c.raw * 6 + pt.raw)); }

    [[nodiscard]] constexpr Color color(this Piece self)
    {
        __ASSERT__(self.raw != Piece::NONE.raw);
        __ASSERT__(self.raw < 12);
        return self.raw >= 6 ? Color::BLACK : Color::WHITE;
    }

    [[nodiscard]] constexpr PieceType piece_type(this Piece self)
    {
        __ASSERT__(self.raw <= 12);
        const u8 pt_val = self.raw >= 6 ? self.raw - 6 : self.raw;
        return PieceType(pt_val);
    }

    [[nodiscard]] constexpr char as_char(this Piece self)
    {
        constexpr std::string_view CHARS = "PNBRQKpnbrqk.";
        __ASSERT__(self.raw < 13);
        return CHARS[self.raw];
    }

    [[nodiscard]] constexpr usize as_index(this Piece self)
    {
        __ASSERT__(self.raw < 13);
        return static_cast<usize>(self.raw);
    }

    [[nodiscard]] static constexpr const std::array<Piece, 12>& all();

    [[nodiscard]] constexpr bool operator==(const Piece&) const = default;
};

inline constexpr Piece Piece::WHITE_PAWN {0};
inline constexpr Piece Piece::WHITE_KNIGHT {1};
inline constexpr Piece Piece::WHITE_BISHOP {2};
inline constexpr Piece Piece::WHITE_ROOK {3};
inline constexpr Piece Piece::WHITE_QUEEN {4};
inline constexpr Piece Piece::WHITE_KING {5};

inline constexpr Piece Piece::BLACK_PAWN {6};
inline constexpr Piece Piece::BLACK_KNIGHT {7};
inline constexpr Piece Piece::BLACK_BISHOP {8};
inline constexpr Piece Piece::BLACK_ROOK {9};
inline constexpr Piece Piece::BLACK_QUEEN {10};
inline constexpr Piece Piece::BLACK_KING {11};

inline constexpr Piece Piece::NONE {12};

inline constexpr const std::array<Piece, 12>& Piece::all()
{
    static constexpr std::array<Piece, 12> ALL = {Piece::WHITE_PAWN, Piece::WHITE_KNIGHT, Piece::WHITE_BISHOP,
                                                  Piece::WHITE_ROOK, Piece::WHITE_QUEEN,  Piece::WHITE_KING,
                                                  Piece::BLACK_PAWN, Piece::BLACK_KNIGHT, Piece::BLACK_BISHOP,
                                                  Piece::BLACK_ROOK, Piece::BLACK_QUEEN,  Piece::BLACK_KING};
    return ALL;
}

[[nodiscard]] constexpr char piece_to_char(Piece p)
{
    constexpr char CHARS[] = "PNBRQKpnbrqk.";
    return CHARS[p.as_index()];
}

struct File
{
    u8 raw;

    constexpr File() = default;
    explicit constexpr File(u8 v) : raw(v) {}

    static const File A;
    static const File B;
    static const File C;
    static const File D;
    static const File E;
    static const File F;
    static const File G;
    static const File H;

    [[nodiscard]] static constexpr const std::array<File, 8>& all();

    [[nodiscard]] constexpr usize as_index(this File self)
    {
        __ASSERT__(self.raw < 8);
        return static_cast<usize>(self.raw);
    }

    [[nodiscard]] constexpr auto operator<=>(const File&) const = default;
};

inline constexpr File File::A {0};
inline constexpr File File::B {1};
inline constexpr File File::C {2};
inline constexpr File File::D {3};
inline constexpr File File::E {4};
inline constexpr File File::F {5};
inline constexpr File File::G {6};
inline constexpr File File::H {7};

inline constexpr const std::array<File, 8>& File::all()
{
    static constexpr std::array<File, 8> ALL = {File::A, File::B, File::C, File::D, File::E, File::F, File::G, File::H};
    return ALL;
}

struct Rank
{
    u8 raw;

    constexpr Rank() = default;
    explicit constexpr Rank(u8 v) : raw(v) {}

    static const Rank R1;
    static const Rank R2;
    static const Rank R3;
    static const Rank R4;
    static const Rank R5;
    static const Rank R6;
    static const Rank R7;
    static const Rank R8;

    [[nodiscard]] static constexpr const std::array<Rank, 8>& all();

    [[nodiscard]] constexpr usize as_index(this Rank self)
    {
        __ASSERT__(self.raw < 8);
        return static_cast<usize>(self.raw);
    }

    [[nodiscard]] constexpr Rank relative_to(this Rank self, Color c) { return Rank(self.raw ^ (c.raw * 7)); }

    [[nodiscard]] constexpr auto operator<=>(const Rank&) const = default;
};

inline constexpr Rank Rank::R1 {0};
inline constexpr Rank Rank::R2 {1};
inline constexpr Rank Rank::R3 {2};
inline constexpr Rank Rank::R4 {3};
inline constexpr Rank Rank::R5 {4};
inline constexpr Rank Rank::R6 {5};
inline constexpr Rank Rank::R7 {6};
inline constexpr Rank Rank::R8 {7};

inline constexpr const std::array<Rank, 8>& Rank::all()
{
    static constexpr std::array<Rank, 8> ALL = {Rank::R1, Rank::R2, Rank::R3, Rank::R4, Rank::R5, Rank::R6, Rank::R7, Rank::R8};
    return ALL;
}

struct Square
{
    u8 raw;

    constexpr Square() = default;
    explicit constexpr Square(u8 v) : raw(v) {}

    static const Square A1, B1, C1, D1, E1, F1, G1, H1;
    static const Square A2, B2, C2, D2, E2, F2, G2, H2;
    static const Square A3, B3, C3, D3, E3, F3, G3, H3;
    static const Square A4, B4, C4, D4, E4, F4, G4, H4;
    static const Square A5, B5, C5, D5, E5, F5, G5, H5;
    static const Square A6, B6, C6, D6, E6, F6, G6, H6;
    static const Square A7, B7, C7, D7, E7, F7, G7, H7;
    static const Square A8, B8, C8, D8, E8, F8, G8, H8;
    static const Square NONE;

    [[nodiscard]] constexpr usize as_index(this Square self)
    {
        __ASSERT__(self.raw < 64);
        return static_cast<usize>(self.raw);
    }

    [[nodiscard]] static constexpr Square make(File f, Rank r)
    {
        __ASSERT__(f.raw < 8);
        __ASSERT__(r.raw < 8);
        return Square(static_cast<u8>((r.raw << 3) | f.raw));
    }

    // Get the square between s1 and s2: midpoint(e2, e4) = e3
    [[nodiscard]] static constexpr Square midpoint(Square s1, Square s2)
    {
        __ASSERT__(s1.raw < 64);
        __ASSERT__(s2.raw < 64);
        return Square(static_cast<u8>((s1.raw + s2.raw) >> 1));
    }

    [[nodiscard]] constexpr File file(this Square self)
    {
        __ASSERT__(self.raw < 64);
        return File(self.raw & 7);
    }
    [[nodiscard]] constexpr Rank rank(this Square self)
    {
        __ASSERT__(self.raw < 64);
        return Rank(self.raw >> 3);
    }

    [[nodiscard]] constexpr Square relative_to(this Square self, Color c)
    {
        __ASSERT__(self.raw < 64);
        __ASSERT__(c.raw < 2);
        return Square(self.raw ^ (c.raw * 56));
    }

    [[nodiscard]] constexpr Square flip_horizontal(this Square self)
    {
        __ASSERT__(self.raw < 64);
        return Square(self.raw ^ 7);
    }

    [[nodiscard]] static constexpr const std::array<Square, 64>& all();

    [[nodiscard]] constexpr Square operator+(this Square self, Direction d)
    {
        __ASSERT__(self.raw < 64);
        return Square(static_cast<u8>(self.raw + d.raw));
    }

    [[nodiscard]] constexpr Square operator-(this Square self, Direction d)
    {
        __ASSERT__(self.raw < 64);
        return Square(static_cast<u8>(self.raw - d.raw));
    }

    [[nodiscard]] constexpr auto operator<=>(const Square&) const = default;
};

inline constexpr Square Square::A1 {0};
inline constexpr Square Square::B1 {1};
inline constexpr Square Square::C1 {2};
inline constexpr Square Square::D1 {3};
inline constexpr Square Square::E1 {4};
inline constexpr Square Square::F1 {5};
inline constexpr Square Square::G1 {6};
inline constexpr Square Square::H1 {7};

inline constexpr Square Square::A2 {8};
inline constexpr Square Square::B2 {9};
inline constexpr Square Square::C2 {10};
inline constexpr Square Square::D2 {11};
inline constexpr Square Square::E2 {12};
inline constexpr Square Square::F2 {13};
inline constexpr Square Square::G2 {14};
inline constexpr Square Square::H2 {15};

inline constexpr Square Square::A3 {16};
inline constexpr Square Square::B3 {17};
inline constexpr Square Square::C3 {18};
inline constexpr Square Square::D3 {19};
inline constexpr Square Square::E3 {20};
inline constexpr Square Square::F3 {21};
inline constexpr Square Square::G3 {22};
inline constexpr Square Square::H3 {23};

inline constexpr Square Square::A4 {24};
inline constexpr Square Square::B4 {25};
inline constexpr Square Square::C4 {26};
inline constexpr Square Square::D4 {27};
inline constexpr Square Square::E4 {28};
inline constexpr Square Square::F4 {29};
inline constexpr Square Square::G4 {30};
inline constexpr Square Square::H4 {31};

inline constexpr Square Square::A5 {32};
inline constexpr Square Square::B5 {33};
inline constexpr Square Square::C5 {34};
inline constexpr Square Square::D5 {35};
inline constexpr Square Square::E5 {36};
inline constexpr Square Square::F5 {37};
inline constexpr Square Square::G5 {38};
inline constexpr Square Square::H5 {39};

inline constexpr Square Square::A6 {40};
inline constexpr Square Square::B6 {41};
inline constexpr Square Square::C6 {42};
inline constexpr Square Square::D6 {43};
inline constexpr Square Square::E6 {44};
inline constexpr Square Square::F6 {45};
inline constexpr Square Square::G6 {46};
inline constexpr Square Square::H6 {47};

inline constexpr Square Square::A7 {48};
inline constexpr Square Square::B7 {49};
inline constexpr Square Square::C7 {50};
inline constexpr Square Square::D7 {51};
inline constexpr Square Square::E7 {52};
inline constexpr Square Square::F7 {53};
inline constexpr Square Square::G7 {54};
inline constexpr Square Square::H7 {55};

inline constexpr Square Square::A8 {56};
inline constexpr Square Square::B8 {57};
inline constexpr Square Square::C8 {58};
inline constexpr Square Square::D8 {59};
inline constexpr Square Square::E8 {60};
inline constexpr Square Square::F8 {61};
inline constexpr Square Square::G8 {62};
inline constexpr Square Square::H8 {63};

inline constexpr Square Square::NONE {64};

inline constexpr const std::array<Square, 64>& Square::all()
{
    static constexpr std::array<Square, 64> ALL = [] {
        std::array<Square, 64> res {};
        for (u8 i = 0; i < 64; ++i) res[i] = Square(i);
        return res;
    }();
    return ALL;
}

struct CastlingRights
{
    u8 raw;

    static const CastlingRights NONE;
    static const CastlingRights WHITE_OO;
    static const CastlingRights WHITE_OOO;
    static const CastlingRights BLACK_OO;
    static const CastlingRights BLACK_OOO;
    static const CastlingRights WHITE;
    static const CastlingRights BLACK;
    static const CastlingRights ALL;

    constexpr CastlingRights() = default;
    explicit constexpr CastlingRights(u8 r) : raw(r) {}

    [[nodiscard]] constexpr usize as_index(this CastlingRights self)
    {
        __ASSERT__(self.raw < 16);
        return static_cast<usize>(self.raw);
    }

    [[nodiscard]] constexpr bool is_empty(this CastlingRights self) { return self.raw == 0; }
    [[nodiscard]] constexpr bool has(this CastlingRights self, CastlingRights right) { return (self.raw & right.raw) != 0; }

    [[nodiscard]] static constexpr const std::array<CastlingRights, 16>& all();

    [[nodiscard]] constexpr CastlingRights operator|(this CastlingRights a, CastlingRights b)
    {
        return CastlingRights(a.raw | b.raw);
    }

    [[nodiscard]] constexpr CastlingRights operator&(this CastlingRights a, CastlingRights b)
    {
        return CastlingRights(a.raw & b.raw);
    }

    [[nodiscard]] constexpr CastlingRights operator~(this CastlingRights a);

    constexpr CastlingRights& operator|=(CastlingRights b)
    {
        raw |= b.raw;
        return *this;
    }

    constexpr CastlingRights& operator&=(CastlingRights b)
    {
        raw &= b.raw;
        return *this;
    }

    [[nodiscard]] constexpr bool operator==(const CastlingRights&) const = default;
};

inline constexpr CastlingRights CastlingRights::NONE {0};
inline constexpr CastlingRights CastlingRights::WHITE_OO {1 << 0};
inline constexpr CastlingRights CastlingRights::WHITE_OOO {1 << 1};
inline constexpr CastlingRights CastlingRights::BLACK_OO {1 << 2};
inline constexpr CastlingRights CastlingRights::BLACK_OOO {1 << 3};
inline constexpr CastlingRights CastlingRights::WHITE {WHITE_OO.raw | WHITE_OOO.raw};
inline constexpr CastlingRights CastlingRights::BLACK {BLACK_OO.raw | BLACK_OOO.raw};
inline constexpr CastlingRights CastlingRights::ALL {WHITE.raw | BLACK.raw};

inline constexpr CastlingRights CastlingRights::operator~(this CastlingRights a)
{
    return CastlingRights(~a.raw & ALL.raw);
}

inline constexpr const std::array<CastlingRights, 16>& CastlingRights::all()
{
    static constexpr std::array<CastlingRights, 16> ALL_RIGHTS = [] {
        std::array<CastlingRights, 16> res {};
        for (u8 i = 0; i < 16; ++i) res[i] = CastlingRights(i);
        return res;
    }();
    return ALL_RIGHTS;
}

template <typename T, typename IndexType, usize N>
struct TypedArray
{
    std::array<T, N> data;

    constexpr void fill(T val) { data.fill(val); }

    [[nodiscard]] constexpr T& operator[](IndexType idx)
    {
        __ASSERT__(idx.raw < N);
        return data[idx.as_index()];
    }

    [[nodiscard]] constexpr const T& operator[](IndexType idx) const
    {
        __ASSERT__(idx.raw < N);
        return data[idx.as_index()];
    }

    [[nodiscard]] constexpr auto begin() { return data.begin(); }
    [[nodiscard]] constexpr auto end() { return data.end(); }
    [[nodiscard]] constexpr auto begin() const { return data.begin(); }
    [[nodiscard]] constexpr auto end() const { return data.end(); }
    [[nodiscard]] constexpr bool operator==(const TypedArray&) const = default;
};

template <typename T>
using SquareArray = TypedArray<T, Square, 64>;
template <typename T>
using PieceTypeArray = TypedArray<T, PieceType, 6>;
template <typename T>
using ColorArray = TypedArray<T, Color, 2>;
template <typename T>
using PieceArray = TypedArray<T, Piece, 12>;
template <typename T>
using CastlingArray = TypedArray<T, CastlingRights, 16>;

constexpr PieceTypeArray<Score> PIECE_VALUES {
    100, // PAWN
    310, // KNIGHT
    320, // BISHOP
    500, // ROOK
    900, // QUEEN
    1000 // KING
};

struct Bitboard
{
    u64 raw;

    constexpr Bitboard() = default;
    explicit constexpr Bitboard(u64 v) : raw(v) {}

    static const Bitboard EMPTY;
    static const Bitboard ALL;

    static const Bitboard FILE_A;
    static const Bitboard FILE_B;
    static const Bitboard FILE_C;
    static const Bitboard FILE_D;
    static const Bitboard FILE_E;
    static const Bitboard FILE_F;
    static const Bitboard FILE_G;
    static const Bitboard FILE_H;

    static const Bitboard RANK_1;
    static const Bitboard RANK_2;
    static const Bitboard RANK_3;
    static const Bitboard RANK_4;
    static const Bitboard RANK_5;
    static const Bitboard RANK_6;
    static const Bitboard RANK_7;
    static const Bitboard RANK_8;

    static const Bitboard WHITE_OO_PATH;
    static const Bitboard WHITE_OOO_PATH;
    static const Bitboard BLACK_OO_PATH;
    static const Bitboard BLACK_OOO_PATH;

    [[nodiscard]] static constexpr Bitboard from_square(Square sq)
    {
        __ASSERT__(sq.raw < 64);
        return Bitboard(1ULL << sq.raw);
    }

    [[nodiscard]] static constexpr Bitboard squares_below(Square sq)
    {
        __ASSERT__(sq.raw < 64);
        return Bitboard(from_square(sq).raw - 1);
    }

    [[nodiscard]] constexpr u32 popcount(this Bitboard self) { return static_cast<u32>(std::popcount(self.raw)); }

    [[nodiscard]] constexpr Square lsb(this Bitboard self)
    {
        __ASSERT__(self.raw != 0);
        return Square(static_cast<u8>(std::countr_zero(self.raw)));
    }

    [[nodiscard]] constexpr Square msb(this Bitboard self)
    {
        __ASSERT__(self.raw != 0);
        return Square(static_cast<u8>(63 ^ std::countl_zero(self.raw)));
    }

    constexpr Square pop_lsb()
    {
        __ASSERT__(raw != 0);
        const Square sq = lsb();
        raw &= raw - 1;
        return sq;
    }

    [[nodiscard]] constexpr Bitboard lsb_bb(this Bitboard self) { return Bitboard(self.raw & (0ULL - self.raw)); }

    [[nodiscard]] constexpr bool more_than_one(this Bitboard self) { return (self.raw & (self.raw - 1)) != 0; }

    [[nodiscard]] constexpr bool exactly_one(this Bitboard self) { return self.raw != 0 && (self.raw & (self.raw - 1)) == 0; }

    [[nodiscard]] constexpr Bitboard flip_vertical(this Bitboard self) { return Bitboard(std::byteswap(self.raw)); }

    [[nodiscard]] constexpr Bitboard flip_horizontal(this Bitboard self)
    {
        constexpr u64 K1 = 0x5555555555555555ULL;
        constexpr u64 K2 = 0x3333333333333333ULL;
        constexpr u64 K4 = 0x0f0f0f0f0f0f0f0fULL;
        u64 b = self.raw;
        b = ((b >> 1) & K1) | ((b & K1) << 1);
        b = ((b >> 2) & K2) | ((b & K2) << 2);
        return Bitboard(((b >> 4) & K4) | ((b & K4) << 4));
    }

    [[nodiscard]] constexpr Bitboard shift(this Bitboard self, Direction d)
    {
        constexpr u64 NOT_A = ~0x0101010101010101ULL;
        constexpr u64 NOT_H = ~(0x0101010101010101ULL << 7);
        const u64 b = self.raw;

        switch (d.raw)
        {
            case 8: return Bitboard(b << 8);
            case -8: return Bitboard(b >> 8);
            case 1: return Bitboard((b & NOT_H) << 1);
            case -1: return Bitboard((b & NOT_A) >> 1);
            case 9: return Bitboard((b & NOT_H) << 9);
            case 7: return Bitboard((b & NOT_A) << 7);
            case -7: return Bitboard((b & NOT_H) >> 7);
            case -9: return Bitboard((b & NOT_A) >> 9);
            default: __ASSERT__(false); return Bitboard(0);
        }
    }

    // Operators with Bitboard
    [[nodiscard]] constexpr Bitboard operator~(this Bitboard self) { return Bitboard(~self.raw); }
    [[nodiscard]] constexpr Bitboard operator|(this Bitboard a, Bitboard b) { return Bitboard(a.raw | b.raw); }
    [[nodiscard]] constexpr Bitboard operator&(this Bitboard a, Bitboard b) { return Bitboard(a.raw & b.raw); }
    [[nodiscard]] constexpr Bitboard operator^(this Bitboard a, Bitboard b) { return Bitboard(a.raw ^ b.raw); }
    constexpr Bitboard& operator|=(Bitboard rhs)
    {
        raw |= rhs.raw;
        return *this;
    }
    constexpr Bitboard& operator&=(Bitboard rhs)
    {
        raw &= rhs.raw;
        return *this;
    }
    constexpr Bitboard& operator^=(Bitboard rhs)
    {
        raw ^= rhs.raw;
        return *this;
    }

    constexpr operator bool(this Bitboard self) { return self.raw != 0; }

    // Operators with Square
    [[nodiscard]] constexpr Bitboard operator<<(this Bitboard self, Square s)
    {
        __ASSERT__(s.raw < 64);
        return Bitboard(self.raw << s.raw);
    }
    [[nodiscard]] constexpr Bitboard operator>>(this Bitboard self, Square s)
    {
        __ASSERT__(s.raw < 64);
        return Bitboard(self.raw >> s.raw);
    }
    [[nodiscard]] constexpr Bitboard operator|(this Bitboard self, Square s)
    {
        __ASSERT__(s.raw < 64);
        return self | from_square(s);
    }
    [[nodiscard]] constexpr Bitboard operator&(this Bitboard self, Square s)
    {
        __ASSERT__(s.raw < 64);
        return self & from_square(s);
    }
    [[nodiscard]] constexpr Bitboard operator^(this Bitboard self, Square s)
    {
        __ASSERT__(s.raw < 64);
        return self ^ from_square(s);
    }
    constexpr Bitboard& operator|=(Square s)
    {
        __ASSERT__(s.raw < 64);
        return *this |= from_square(s);
    }
    constexpr Bitboard& operator&=(Square s)
    {
        __ASSERT__(s.raw < 64);
        return *this &= from_square(s);
    }
    constexpr Bitboard& operator^=(Square s)
    {
        __ASSERT__(s.raw < 64);
        return *this ^= from_square(s);
    }

    [[nodiscard]] constexpr auto operator<=>(const Bitboard&) const = default;

    // Iteration over squares represented by the active bits
    struct Iterator
    {
        using iterator_concept = std::forward_iterator_tag;
        using difference_type = std::ptrdiff_t;
        using value_type = Square;

        u64 mask;

        constexpr bool operator==(const Iterator& other) const = default;
        constexpr Iterator& operator++()
        {
            mask &= mask - 1;
            return *this;
        }
        [[nodiscard]] constexpr Square operator*() const
        {
            __ASSERT__(mask != 0);
            return Square(static_cast<u8>(std::countr_zero(mask)));
        }
    };

    [[nodiscard]] constexpr Iterator begin(this Bitboard self) { return {self.raw}; }
    [[nodiscard]] constexpr Iterator end(this Bitboard) { return {0}; }
};

inline constexpr Bitboard Bitboard::EMPTY {0};
inline constexpr Bitboard Bitboard::ALL {~0ULL};

inline constexpr Bitboard Bitboard::FILE_A {0x0101010101010101ULL};
inline constexpr Bitboard Bitboard::FILE_B {FILE_A.raw << 1};
inline constexpr Bitboard Bitboard::FILE_C {FILE_A.raw << 2};
inline constexpr Bitboard Bitboard::FILE_D {FILE_A.raw << 3};
inline constexpr Bitboard Bitboard::FILE_E {FILE_A.raw << 4};
inline constexpr Bitboard Bitboard::FILE_F {FILE_A.raw << 5};
inline constexpr Bitboard Bitboard::FILE_G {FILE_A.raw << 6};
inline constexpr Bitboard Bitboard::FILE_H {FILE_A.raw << 7};

inline constexpr Bitboard Bitboard::RANK_1 {0x00000000000000FFULL};
inline constexpr Bitboard Bitboard::RANK_2 {RANK_1.raw << 8};
inline constexpr Bitboard Bitboard::RANK_3 {RANK_1.raw << 16};
inline constexpr Bitboard Bitboard::RANK_4 {RANK_1.raw << 24};
inline constexpr Bitboard Bitboard::RANK_5 {RANK_1.raw << 32};
inline constexpr Bitboard Bitboard::RANK_6 {RANK_1.raw << 40};
inline constexpr Bitboard Bitboard::RANK_7 {RANK_1.raw << 48};
inline constexpr Bitboard Bitboard::RANK_8 {RANK_1.raw << 56};

inline constexpr Bitboard Bitboard::WHITE_OO_PATH {Bitboard::from_square(Square::F1).raw | Bitboard::from_square(Square::G1).raw};
inline constexpr Bitboard Bitboard::WHITE_OOO_PATH {
    Bitboard::from_square(Square::B1).raw | Bitboard::from_square(Square::C1).raw | Bitboard::from_square(Square::D1).raw
};
inline constexpr Bitboard Bitboard::BLACK_OO_PATH {Bitboard::from_square(Square::F8).raw | Bitboard::from_square(Square::G8).raw};
inline constexpr Bitboard Bitboard::BLACK_OOO_PATH {
    Bitboard::from_square(Square::B8).raw | Bitboard::from_square(Square::C8).raw | Bitboard::from_square(Square::D8).raw
};

[[nodiscard]] constexpr Bitboard operator^(Square s1, Square s2)
{
    return Bitboard::from_square(s1) ^ Bitboard::from_square(s2);
}

struct Move
{
    u16 data;

    static constexpr u16 QUIET = 0b0000;
    static constexpr u16 DOUBLE_PUSH = 0b0001;
    static constexpr u16 KING_CASTLE = 0b0010;
    static constexpr u16 QUEEN_CASTLE = 0b0011;
    static constexpr u16 CAPTURE = 0b0100;
    static constexpr u16 EN_PASSANT = 0b0101;
    static constexpr u16 PROMO_KNIGHT = 0b1000;
    static constexpr u16 PROMO_BISHOP = 0b1001;
    static constexpr u16 PROMO_ROOK = 0b1010;
    static constexpr u16 PROMO_QUEEN = 0b1011;
    static constexpr u16 PROMO_CAP_KNIGHT = 0b1100;
    static constexpr u16 PROMO_CAP_BISHOP = 0b1101;
    static constexpr u16 PROMO_CAP_ROOK = 0b1110;
    static constexpr u16 PROMO_CAP_QUEEN = 0b1111;

    static const Move NONE;

    constexpr Move() = default;
    explicit constexpr Move(u16 raw) : data(raw) {}

    [[nodiscard]] static constexpr Move make(Square from, Square to, u16 flag)
    {
        return Move(static_cast<u16>(from.raw | (static_cast<u16>(to.raw) << 6) | (flag << 12)));
    }

    [[nodiscard]] constexpr Square from(this Move self) { return Square(static_cast<u8>(self.data & 0x3F)); }
    [[nodiscard]] constexpr Square to(this Move self) { return Square(static_cast<u8>((self.data >> 6) & 0x3F)); }
    [[nodiscard]] constexpr u16 flag(this Move self) { return self.data >> 12; }

    [[nodiscard]] constexpr bool is_capture(this Move self) { return (self.data & (CAPTURE << 12)) != 0; }
    [[nodiscard]] constexpr bool is_promotion(this Move self) { return (self.data & (PROMO_KNIGHT << 12)) != 0; }
    [[nodiscard]] constexpr bool is_underpromotion(this Move self)
    {
        return self.is_promotion() && self.promotion_type() != PieceType::QUEEN;
    }
    [[nodiscard]] constexpr bool is_castle(this Move self) { return self.flag() == KING_CASTLE || self.flag() == QUEEN_CASTLE; }
    [[nodiscard]] constexpr bool is_en_passant(this Move self) { return self.flag() == EN_PASSANT; }
    [[nodiscard]] constexpr bool is_tactical(this Move self) { return self.data >= 0x4000; }

    [[nodiscard]] constexpr PieceType promotion_type(this Move self)
    {
        __ASSERT__((self.data & (PROMO_KNIGHT << 12)) != 0);
        return PieceType(static_cast<u8>(((self.flag() & 0b0011)) + 1));
    }

    [[nodiscard]] constexpr bool is_none(this Move self) { return self.data == 0; }
    [[nodiscard]] constexpr bool is_valid(this Move self) { return self.data != 0; }

    [[nodiscard]] std::string to_uci(this Move self);

    [[nodiscard]] constexpr bool operator==(const Move&) const = default;
};

inline constexpr Move Move::NONE {0};

template <>
struct std::formatter<Move>
{
    constexpr auto parse(std::format_parse_context& ctx) { return ctx.begin(); }

    template <typename FormatContext>
    auto format(Move m, FormatContext& ctx) const
    {
        char buf[5];
        const u8 f = m.from().raw;
        const u8 t = m.to().raw;

        buf[0] = static_cast<char>('a' + (f & 7));
        buf[1] = static_cast<char>('1' + (f >> 3));
        buf[2] = static_cast<char>('a' + (t & 7));
        buf[3] = static_cast<char>('1' + (t >> 3));
        usize len = 4;

        if (m.is_promotion())
        {
            constexpr std::string_view PROMO_CHARS = "nbrq";
            buf[4] = PROMO_CHARS[m.flag() & 0b0011];
            len = 5;
        }

        return std::copy_n(buf, len, ctx.out());
    }
};

inline std::string Move::to_uci(this Move self)
{
    return std::format("{}", self);
}

static_assert(std::is_trivial_v<Color>);
static_assert(std::is_trivial_v<Direction>);
static_assert(std::is_trivial_v<PieceType>);
static_assert(std::is_trivial_v<Piece>);
static_assert(std::is_trivial_v<File>);
static_assert(std::is_trivial_v<Rank>);
static_assert(std::is_trivial_v<Square>);
static_assert(std::is_trivial_v<Bitboard>);
static_assert(std::is_trivial_v<Move>);
static_assert(std::is_trivial_v<CastlingRights>);
static_assert(std::is_trivial_v<SquareArray<i32>>);
static_assert(std::is_trivial_v<PieceTypeArray<i32>>);
static_assert(std::is_trivial_v<ColorArray<i32>>);
static_assert(std::is_trivial_v<PieceArray<i32>>);
static_assert(std::is_trivial_v<CastlingArray<i32>>);

static_assert(sizeof(Color) == 1 && std::is_trivially_copyable_v<Color>);
static_assert(sizeof(Direction) == 1 && std::is_trivially_copyable_v<Direction>);
static_assert(sizeof(PieceType) == 1 && std::is_trivially_copyable_v<PieceType>);
static_assert(sizeof(Piece) == 1 && std::is_trivially_copyable_v<Piece>);
static_assert(sizeof(File) == 1 && std::is_trivially_copyable_v<File>);
static_assert(sizeof(Rank) == 1 && std::is_trivially_copyable_v<Rank>);
static_assert(sizeof(Square) == 1 && std::is_trivially_copyable_v<Square>);
static_assert(sizeof(Bitboard) == 8 && std::is_trivially_copyable_v<Bitboard>);
static_assert(sizeof(Move) == 2 && std::is_trivially_copyable_v<Move>);
static_assert(sizeof(CastlingRights) == 1 && std::is_trivially_copyable_v<CastlingRights>);

static_assert(std::is_nothrow_copy_constructible_v<Color> && std::is_nothrow_move_constructible_v<Color>);
static_assert(std::is_nothrow_copy_constructible_v<Direction> && std::is_nothrow_move_constructible_v<Direction>);
static_assert(std::is_nothrow_copy_constructible_v<PieceType> && std::is_nothrow_move_constructible_v<PieceType>);
static_assert(std::is_nothrow_copy_constructible_v<Piece> && std::is_nothrow_move_constructible_v<Piece>);
static_assert(std::is_nothrow_copy_constructible_v<File> && std::is_nothrow_move_constructible_v<File>);
static_assert(std::is_nothrow_copy_constructible_v<Rank> && std::is_nothrow_move_constructible_v<Rank>);
static_assert(std::is_nothrow_copy_constructible_v<Square> && std::is_nothrow_move_constructible_v<Square>);
static_assert(std::is_nothrow_copy_constructible_v<Bitboard> && std::is_nothrow_move_constructible_v<Bitboard>);
static_assert(std::is_nothrow_copy_constructible_v<Move> && std::is_nothrow_move_constructible_v<Move>);
static_assert(std::is_nothrow_copy_constructible_v<CastlingRights> && std::is_nothrow_move_constructible_v<CastlingRights>);
static_assert(std::is_nothrow_copy_constructible_v<SquareArray<i32>> && std::is_nothrow_move_constructible_v<SquareArray<i32>>);
static_assert(
    std::is_nothrow_copy_constructible_v<PieceTypeArray<i32>> && std::is_nothrow_move_constructible_v<PieceTypeArray<i32>>
);
static_assert(std::is_nothrow_copy_constructible_v<ColorArray<i32>> && std::is_nothrow_move_constructible_v<ColorArray<i32>>);
static_assert(std::is_nothrow_copy_constructible_v<PieceArray<i32>> && std::is_nothrow_move_constructible_v<PieceArray<i32>>);
static_assert(
    std::is_nothrow_copy_constructible_v<CastlingArray<i32>> && std::is_nothrow_move_constructible_v<CastlingArray<i32>>
);
