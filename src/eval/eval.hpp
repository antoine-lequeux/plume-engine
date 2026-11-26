#pragma once

#include "chess/defines.hpp"
#include "chess/masks.hpp"
#include "chess/position.hpp"

// Pack MG and EG into a single i32
[[nodiscard]] constexpr i32 S(i16 mg, i16 eg)
{
    return static_cast<i32>((static_cast<u32>(static_cast<u16>(eg)) << 16) + static_cast<u32>(static_cast<i32>(mg)));
}
[[nodiscard]] constexpr i16 mg_val(i32 s)
{
    return static_cast<i16>(s);
}
[[nodiscard]] constexpr i16 eg_val(i32 s)
{
    return static_cast<i16>(static_cast<u32>(s + 0x8000) >> 16);
}

namespace eval_masks
{

inline constexpr Bitboard LIGHT_SQUARES {0x55AA55AA55AA55AAULL};
inline constexpr Bitboard DARK_SQUARES {0xAA55AA55AA55AA55ULL};
inline constexpr Bitboard LONG_DIAGONALS {0x8142241818244281ULL};
inline constexpr Bitboard CENTER_SQUARES {0x0000001818000000ULL};
inline constexpr Bitboard CENTER_FILES {
    Bitboard::FILE_C.raw | Bitboard::FILE_D.raw | Bitboard::FILE_E.raw | Bitboard::FILE_F.raw
};

[[nodiscard]] constexpr Bitboard fill_north(Bitboard b)
{
    u64 x = b.raw;
    x |= x << 8;
    x |= x << 16;
    x |= x << 32;
    return Bitboard(x);
}

[[nodiscard]] constexpr Bitboard fill_south(Bitboard b)
{
    u64 x = b.raw;
    x |= x >> 8;
    x |= x >> 16;
    x |= x >> 32;
    return Bitboard(x);
}

template <Color C>
[[nodiscard]] constexpr Bitboard fill_forward(Bitboard b)
{
    return C == Color::WHITE ? fill_north(b) : fill_south(b);
}

template <Color C>
[[nodiscard]] constexpr Bitboard fill_backward(Bitboard b)
{
    return C == Color::WHITE ? fill_south(b) : fill_north(b);
}

[[nodiscard]] constexpr Bitboard file_fill(Bitboard b)
{
    return fill_north(b) | fill_south(b);
}

template <Color C>
[[nodiscard]] constexpr Bitboard pawn_attacks_bb(Bitboard pawns)
{
    if constexpr (C == Color::WHITE)
        return pawns.shift(Direction::NW) | pawns.shift(Direction::NE);
    else
        return pawns.shift(Direction::SW) | pawns.shift(Direction::SE);
}

template <Color C>
[[nodiscard]] constexpr Bitboard pawn_double_attacks_bb(Bitboard pawns)
{
    if constexpr (C == Color::WHITE)
        return pawns.shift(Direction::NW) & pawns.shift(Direction::NE);
    else
        return pawns.shift(Direction::SW) & pawns.shift(Direction::SE);
}

inline constexpr std::array<Bitboard, 8> FILE_BB = [] {
    std::array<Bitboard, 8> res {};
    for (u8 f = 0; f < 8; ++f) res[f] = Bitboard(Bitboard::FILE_A.raw << f);
    return res;
}();

inline constexpr std::array<Bitboard, 8> ADJACENT_FILES_BB = [] {
    std::array<Bitboard, 8> res {};
    for (u8 f = 0; f < 8; ++f)
    {
        Bitboard b = Bitboard::EMPTY;
        if (f > 0) b |= FILE_BB[f - 1];
        if (f < 7) b |= FILE_BB[f + 1];
        res[f] = b;
    }
    return res;
}();

inline constexpr ColorArray<SquareArray<Bitboard>> FORWARD_FILE_BB = [] {
    ColorArray<SquareArray<Bitboard>> res {};
    for (Square sq : Square::all())
    {
        res[Color::WHITE][sq] = fill_north(Bitboard::from_square(sq).shift(Direction::N));
        res[Color::BLACK][sq] = fill_south(Bitboard::from_square(sq).shift(Direction::S));
    }
    return res;
}();

inline constexpr ColorArray<SquareArray<Bitboard>> PASSED_PAWN_MASK = [] {
    ColorArray<SquareArray<Bitboard>> res {};
    for (Square sq : Square::all())
    {
        const u8 f = sq.file().raw;
        const u8 r = sq.rank().raw;
        const Bitboard files = FILE_BB[f] | ADJACENT_FILES_BB[f];
        const Bitboard rank_bb = Bitboard(Bitboard::RANK_1.raw << (r * 8));
        res[Color::WHITE][sq] = fill_north(rank_bb.shift(Direction::N)) & files;
        res[Color::BLACK][sq] = fill_south(rank_bb.shift(Direction::S)) & files;
    }
    return res;
}();

inline constexpr ColorArray<SquareArray<Bitboard>> KING_ZONE_MASK = [] {
    ColorArray<SquareArray<Bitboard>> res {};
    for (Color c : Color::all())
    {
        for (Square sq : Square::all())
        {
            const Bitboard ring = attacks::king(sq) | sq;
            res[c][sq] = ring | ring.shift(pawn_push(c));
        }
    }
    return res;
}();

inline constexpr std::array<Bitboard, 8> KING_FLANK_MASK = [] {
    constexpr Bitboard QUEEN_FLANK = Bitboard::FILE_A | Bitboard::FILE_B | Bitboard::FILE_C | Bitboard::FILE_D;
    constexpr Bitboard CENTER_FLANK = Bitboard::FILE_C | Bitboard::FILE_D | Bitboard::FILE_E | Bitboard::FILE_F;
    constexpr Bitboard KING_FLANK = Bitboard::FILE_E | Bitboard::FILE_F | Bitboard::FILE_G | Bitboard::FILE_H;
    return std::array<Bitboard, 8> {QUEEN_FLANK,  QUEEN_FLANK, QUEEN_FLANK, CENTER_FLANK,
                                    CENTER_FLANK, KING_FLANK,  KING_FLANK,  KING_FLANK};
}();

inline constexpr SquareArray<SquareArray<u8>> CHEBYSHEV_DIST = [] {
    SquareArray<SquareArray<u8>> res {};
    for (Square s1 : Square::all())
    {
        for (Square s2 : Square::all())
        {
            const u8 f1 = s1.file().raw, f2 = s2.file().raw;
            const u8 r1 = s1.rank().raw, r2 = s2.rank().raw;
            const u8 df = f1 > f2 ? static_cast<u8>(f1 - f2) : static_cast<u8>(f2 - f1);
            const u8 dr = r1 > r2 ? static_cast<u8>(r1 - r2) : static_cast<u8>(r2 - r1);
            res[s1][s2] = std::max(df, dr);
        }
    }
    return res;
}();

inline constexpr ColorArray<Bitboard> OUTPOST_RANKS {
    Bitboard::RANK_4 | Bitboard::RANK_5 | Bitboard::RANK_6, Bitboard::RANK_5 | Bitboard::RANK_4 | Bitboard::RANK_3
};

inline constexpr ColorArray<Bitboard> SPACE_MASK {
    CENTER_FILES & (Bitboard::RANK_2 | Bitboard::RANK_3 | Bitboard::RANK_4),
    CENTER_FILES & (Bitboard::RANK_7 | Bitboard::RANK_6 | Bitboard::RANK_5)
};

inline constexpr SquareArray<Bitboard> LONG_DIAG_BLOCKERS = [] {
    SquareArray<Bitboard> res {};
    for (Square sq : Square::all())
    {
        if (!(LONG_DIAGONALS & sq)) continue;
        const Bitboard empty_c = attacks::bishop_empty(sq) & CENTER_SQUARES;
        if (!empty_c.more_than_one()) continue;
        const Square c1 = empty_c.lsb();
        const Square c2 = empty_c.msb();
        res[sq] = squares_between(sq, c1) | squares_between(sq, c2);
    }
    return res;
}();

} // namespace eval_masks

struct EvalWeights
{
    // Material and PST
    PieceTypeArray<i32> material {};
    PieceTypeArray<SquareArray<i32>> pst {};
    i32 tempo {};

    // Material imbalances and piece pairs
    i32 bishop_pair {};              // Both light and dark square bishops
    i32 knight_pair {};              // 2+ knights
    i32 rook_pair {};                // 2+ rooks
    i32 opposite_colored_bishops {}; // Opposite-colored bishops pawn-difference scaling
    i32 knight_pawn_adj[9] {};       // Knight adjustment by friendly pawn count (0..8)
    i32 rook_pawn_adj[9] {};         // Rook adjustment by friendly pawn count (0..8)

    // Pawn structure
    i32 isolated_pawn[2][8] {};    // [semi_open][file]
    i32 doubled_pawn[2][8] {};     // [semi_open][file]
    i32 backward_pawn[2][8] {};    // [semi_open][file]
    i32 phalanx_pawn[8] {};        // [relative_rank]
    i32 supported_pawn[2][8] {};   // [also_phalanx][relative_rank]
    i32 blocked_pawn[2] {};        // [rel_rank 4 (5th), rel_rank 5 (6th)]
    i32 candidate_passed[2][8] {}; // [can_advance][relative_rank]
    i32 pawn_island {};            // Penalty per pawn island

    // Passed pawns
    i32 passed_pawn[5][8] {};         // [0=blk_uns, 1=blk_safe, 2=adv_uns, 3=adv_safe, 4=free_path][rel_rank]
    i32 passed_pawn_file[8] {};       // [file] (only for rel_rank < 6)
    i32 passed_connected[3][8] {};    // [0=phalanx_only, 1=supported_only, 2=supported+phalanx][rel_rank]
    i32 passed_our_king_dist[8] {};   // [chebyshev_dist 0..7 to stop_sq]
    i32 passed_their_king_dist[8] {}; // [chebyshev_dist 0..7 to stop_sq]
    i32 passed_rook_behind[2] {};     // [0 = enemy rook behind, 1 = friendly rook behind]

    // Piece mobility
    i32 knight_mobility[9] {};  // 0..8 safe squares
    i32 bishop_mobility[14] {}; // 0..13 safe squares
    i32 rook_mobility[15] {};   // 0..14 safe squares
    i32 queen_mobility[28] {};  // 0..27 safe squares

    // Minor pieces
    i32 knight_outpost[2][2] {};       // [central_file][defended_by_pawn]
    i32 bishop_outpost[2][2] {};       // [central_file][defended_by_pawn]
    i32 reachable_outpost {};          // Knight 1 move from a pawn-defended outpost
    i32 minor_behind_pawn {};          // N or B directly behind a friendly pawn
    i32 bishop_pawns_same_color[9] {}; // Bishop adjustment by number of friendly pawns on same color (0..8)
    i32 bishop_rammed_pawns {};        // Per blocked friendly pawn on bishop's color
    i32 bishop_long_diagonal {};       // Bishop on long diagonal controlling center
    i32 knight_king_protector {};      // Knight within Chebyshev distance 2 of friendly king
    i32 bishop_king_protector {};      // Bishop within Chebyshev distance 2 of friendly king

    // Major pieces
    i32 rook_open_file[8] {};      // No pawns on file [file]
    i32 rook_semi_open_file[8] {}; // No friendly pawns, >=1 enemy pawn on file [file]
    i32 rook_on_seventh {};        // Rook on 7th rank (enemy king on 7/8 or enemy pawns on 7)
    i32 rook_connected {};         // Rook xray-supporting friendly rook/queen
    i32 rook_trapped {};           // Uncastled king trapping rook with low mobility
    i32 rook_on_king_ring {};      // Rook on open/semi-open file aligned with enemy king zone
    i32 queen_weak_slider {};      // Queen exposed to discovered attack/pin by enemy R/B
    i32 queen_infiltration {};     // Queen on enemy 5th rank outside enemy pawn attack spans

    // King safety
    i32 king_shelter[2][8] {};     // [is_king_file][rel_rank of shelter pawn 1..6] (0 = absent baseline)
    i32 king_storm[2][5] {};       // [blocked][rel_rank of storming enemy pawn 1..4]
    i32 king_open_file[8] {};      // King on open file [king_file 0..7] (excluding pawnless flank)
    i32 king_semi_open_file[8] {}; // King on semi-open file [king_file 0..7] (excluding pawnless flank)
    i32 king_pawnless_flank {};    // No pawns on king's flank
    i32 king_zone_attacks[4] {};   // [N, B, R, Q] per square attacked in enemy king zone
    i32 king_attack_count[8] {};   // Non-linear bonus by number of pieces attacking enemy king zone
    i32 king_queenless_attack {};  // Adjustment to king attack when attacker has no queen
    i32 safe_check[4] {};          // [N, B, R(non-contact), Q(non-contact)] safe check against enemy king
    i32 contact_check[2] {};       // [R, Q] safe contact check adjacent to enemy king
    i32 king_zone_weak {};         // Weak squares in enemy king zone
    i32 king_flank_attack[2] {};   // [single_only, double_or_more] squares attacked in enemy king flank

    // Threats and space
    i32 threat_by_pawn[4] {};  // [N, B, R, Q] enemy non-pawn piece attacked by our pawn
    i32 threat_by_minor[5] {}; // [P, N, B, R, Q] enemy piece attacked by our N/B
    i32 threat_by_rook[5] {};  // [P, N, B, R, Q] enemy piece attacked by our R
    i32 threat_by_king {};     // Weak enemy piece attacked by our king
    i32 hanging_piece {};      // Undefended / over-attacked enemy piece
    i32 push_threat {};        // Safe pawn push that attacks an enemy non-pawn piece
    i32 restricted_piece {};   // Enemy piece attacks restricted by our safe attacks
    i32 space {};              // Safe space squares behind our pawn wedge
};

inline constexpr usize NUM_EVAL_PARAMS = sizeof(EvalWeights) / sizeof(i32);
static_assert(sizeof(EvalWeights) % sizeof(i32) == 0);
static_assert(NUM_EVAL_PARAMS <= 1024, "Fits in 10-bit PackedFeature index");

struct alignas(8) EvalTrace
{
    i8 coeffs[NUM_EVAL_PARAMS] {};
};

// Generated by hcetuner
// clang-format off
inline constexpr EvalWeights DEFAULT_WEIGHTS {
    .material = {
        S(  98,  130), S( 442,  476), S( 465,  483), S( 635,  817), S(1417, 1410), S(   0,    0)
    },
    .pst = {
        SquareArray<i32> {
            S(   0,    0), S(   0,    0), S(   0,    0), S(   0,    0), S(   0,    0), S(   0,    0), S(   0,    0), S(   0,    0),
            S(  -5,    1), S(   4,   19), S( -17,   15), S( -12,   14), S(  -7,   20), S(  20,    4), S(  25,    7), S(  -5,  -12),
            S( -17,   -9), S( -12,    7), S( -24,   -6), S( -28,   -1), S( -15,   -7), S(  -7,   -9), S(  -6,   -2), S( -15,  -18),
            S(  -6,   -3), S(   6,    7), S(  -5,  -14), S(  -2,  -16), S(  12,  -21), S(  17,  -19), S(   6,    1), S(  -6,  -11),
            S(  21,   14), S(  24,   18), S(  12,    1), S(  20,   -8), S(  41,  -17), S(  41,   -8), S(  20,   16), S(  25,    3),
            S(  57,   56), S(  51,   62), S(  50,   42), S(  59,   33), S(  89,   18), S(  94,   30), S(  72,   49), S(  55,   47),
            S(  85,   94), S(  67,  104), S(  76,   78), S(  82,   65), S(  70,   64), S(  56,   80), S(  33,   95), S(  54,   83),
            S(   0,    0), S(   0,    0), S(   0,    0), S(   0,    0), S(   0,    0), S(   0,    0), S(   0,    0), S(   0,    0)
        },
        SquareArray<i32> {
            S( -57,  -13), S( -23,  -17), S( -26,   -8), S( -15,   -1), S(  -7,  -10), S( -28,  -11), S( -38,    2), S( -46,    2),
            S( -31,  -14), S( -29,    0), S( -20,  -17), S(  -7,  -14), S(  -4,  -16), S( -17,  -13), S( -18,   -3), S( -26,   -4),
            S( -26,  -19), S(  -9,  -12), S(  -8,   -8), S(   6,    1), S(   8,   -1), S(  -7,  -16), S(   2,  -13), S( -15,   -2),
            S(   6,   10), S(  14,    3), S(  17,    8), S(  14,   17), S(  15,   18), S(  30,    9), S(  25,    9), S(  15,    9),
            S(  30,    7), S(  20,    7), S(  30,   13), S(  44,   17), S(  25,   29), S(  43,   20), S(  29,   22), S(  45,   12),
            S(   5,    2), S(  44,    4), S(  35,   11), S(  44,   15), S(  77,    4), S(  88,    7), S(  49,    7), S(  33,    0),
            S(  11,  -13), S(   4,    0), S(  52,   -9), S(  64,    0), S(  59,    1), S(  61,  -24), S(  11,   -4), S(  45,  -23),
            S(-193,    4), S( -35,    9), S( -30,   13), S(   9,    5), S(  52,    1), S(-113,   30), S( -18,   -5), S(-158,  -34)
        },
        SquareArray<i32> {
            S(   3,  -34), S(  23,  -13), S( -14,   -7), S( -17,   -6), S(  -3,  -10), S( -23,    1), S(   9,  -15), S( -11,  -36),
            S(  17,   -2), S(  -3,  -35), S(  12,   -8), S( -16,    4), S( -12,   -2), S(   5,  -10), S(   3,  -40), S(  19,  -25),
            S(   6,    1), S(  18,    7), S(  -7,  -11), S(   5,   11), S(   1,   17), S( -10,  -22), S(  18,   -7), S(  10,   -9),
            S(   7,   -3), S(   8,   11), S(   7,   20), S(  23,   21), S(  20,   16), S(  12,   13), S(   5,    7), S(  31,  -19),
            S(  -1,    3), S(  22,   12), S(  18,   17), S(  32,   24), S(  31,   26), S(  35,   16), S(  19,   18), S(  -3,    5),
            S(   4,    5), S(  25,   14), S(   0,   -8), S(  29,   14), S(  45,   12), S(  52,   -4), S(  55,   12), S(  32,    7),
            S(  -9,    1), S( -19,  -13), S(  20,    8), S(   2,   14), S(  15,   10), S(   4,   10), S( -44,   -3), S( -19,   -1),
            S( -45,  -12), S( -20,   14), S( -34,   17), S( -34,   18), S( -30,   13), S( -67,   20), S(  15,   -3), S( -67,  -14)
        },
        SquareArray<i32> {
            S( -16,   -1), S( -15,    1), S(  -4,   -3), S(   6,  -15), S(   4,  -18), S( -10,   -4), S( -21,    1), S( -14,  -13),
            S( -24,    3), S( -20,    8), S(   4,   -1), S(  12,  -13), S(   5,  -11), S(  -2,   -8), S( -11,   -7), S( -50,    3),
            S( -20,    8), S(  -6,   11), S(   1,    6), S(  13,   -7), S(  13,   -6), S(   1,    7), S(  20,   -7), S(  -6,  -11),
            S( -12,   15), S(   1,   19), S(  12,   14), S(  20,    1), S(   6,    7), S(  10,   18), S(  28,    5), S(   0,    0),
            S(   9,   21), S(  22,   27), S(  35,   17), S(  42,    6), S(  36,   11), S(  49,   16), S(  50,   13), S(  30,    5),
            S(  20,   25), S(  40,   23), S(  44,   17), S(  66,    2), S(  80,   -6), S(  94,    3), S(  75,    5), S(  46,    9),
            S(  32,    4), S(  25,   13), S(  59,   -1), S(  70,  -12), S(  58,   -7), S(  75,   -8), S(  29,   11), S(  56,   -5),
            S(  54,   23), S(  62,   25), S(  66,   18), S(  73,    8), S(  62,   13), S(  72,   18), S(  72,   19), S(  71,   13)
        },
        SquareArray<i32> {
            S(  14,  -43), S(  -8,  -23), S( -14,  -19), S( -10,  -25), S(  -8,  -28), S( -14,  -49), S(  -3,  -73), S(  13,  -69),
            S(   0,  -21), S(   2,  -18), S(   5,  -25), S(   1,  -18), S(   7,  -33), S(  11,  -55), S(  17,  -90), S(  19,  -66),
            S(   8,  -19), S(  -1,    5), S(  -8,   21), S(  -8,   14), S(  -3,   10), S(   4,   -4), S(  23,  -29), S(  25,  -56),
            S(   8,   -8), S(  -3,   23), S( -10,   39), S( -14,   58), S( -12,   35), S(  -2,   18), S(  19,  -11), S(  14,   -9),
            S(  -4,   -1), S(  -4,   20), S( -14,   47), S( -20,   60), S(  -5,   58), S(  10,   25), S(   9,   27), S(  22,  -13),
            S(   2,    4), S(   3,   30), S(  -4,   50), S(   1,   58), S(  16,   56), S(  54,   29), S(  47,   16), S(  48,    6),
            S( -14,   30), S( -25,   51), S(   2,   48), S(  -9,   62), S( -16,   67), S(  19,   34), S(  24,   46), S(  76,  -10),
            S(  12,   13), S(  40,    3), S(  47,   -1), S(  40,   10), S(  41,   10), S(  79,  -15), S( 119,  -38), S( 106,  -37)
        },
        SquareArray<i32> {
            S(  20,  -64), S(  48,  -40), S(  30,  -16), S( -73,   22), S( -13,  -13), S( -43,    0), S(  19,  -37), S(   4,  -63),
            S(  52,  -50), S(  27,  -11), S( -12,   14), S( -44,   30), S( -49,   25), S( -21,    8), S(  13,  -17), S(  10,  -38),
            S(   9,  -31), S(  23,   -1), S( -11,   26), S( -29,   40), S( -40,   36), S( -28,   19), S( -11,   -2), S( -26,  -25),
            S(   4,  -15), S(  29,   16), S(  -4,   45), S( -39,   64), S( -49,   57), S( -29,   38), S( -16,   15), S( -54,   -8),
            S(   8,    4), S(  23,   42), S( -14,   69), S( -50,   87), S( -64,   85), S( -32,   67), S( -21,   49), S( -35,   10),
            S(  26,   14), S(  37,   61), S( -10,   89), S( -44,  103), S( -41,  101), S( -17,   98), S(   4,   72), S(  -4,   27),
            S(  64,  -23), S(  59,   49), S(  20,   79), S( -22,   88), S( -35,   90), S(  -9,   91), S(   5,   72), S(  -6,    3),
            S(  91, -106), S( 115,    3), S(  71,   38), S(  17,   52), S(  -1,   51), S(  24,   53), S(  36,   31), S(  12,  -68)
        }
    },
    .tempo = S(  26,    9),
    .bishop_pair = S(  35,   86),
    .knight_pair = S(  -5,   -6),
    .rook_pair = S(  -5,  -19),
    .opposite_colored_bishops = S(  -7,  -12),
    .knight_pawn_adj = {
        S( -79,  -40), S(  10,  -27), S(  14,  -22), S(   1,  -13), S(  -4,   -7), S(  -5,    3), S(   0,   18), S(   4,   37), S(   4,   54)
    },
    .rook_pawn_adj = {
        S(  69,  -18), S(  18,    4), S(  13,   -6), S(   5,   -5), S(   0,   -5), S(  -3,    0), S(  -3,   11), S(  -1,   22), S(   6,   20)
    },
    .isolated_pawn = {
        {
            S(  17,   -2), S(  -2,  -17), S(  -5,   -9), S(  -1,  -15), S(  -1,  -16), S(  -6,  -10), S(  -1,  -13), S(  -5,    5)
        },
        {
            S(  12,   -7), S(  -1,  -24), S(  -3,  -23), S(  -4,  -32), S( -12,  -26), S(  -5,  -21), S(   2,  -25), S(   2,  -10)
        }
    },
    .doubled_pawn = {
        {
            S( -74,  -39), S( -17,  -29), S(  -5,  -26), S(  -4,  -23), S( -10,   -9), S(  -8,  -19), S(  -1,  -28), S( -27,  -48)
        },
        {
            S( -59,  -55), S( -48,  -26), S( -27,   -8), S( -37,   11), S( -38,   10), S( -48,   -5), S( -39,  -29), S( -47,  -41)
        }
    },
    .backward_pawn = {
        {
            S(   7,   -9), S(   4,  -13), S(   1,  -11), S(   1,  -12), S(  10,  -17), S(   7,   -8), S(   3,  -12), S(   1,  -10)
        },
        {
            S(   4,  -11), S(  -4,  -14), S(  -4,  -11), S(  -4,  -10), S(  -5,   -8), S( -12,   -6), S(  -8,  -11), S(  -2,    0)
        }
    },
    .phalanx_pawn = {
        S(   0,    0), S(   1,    5), S(  13,    8), S(  13,   11), S(  22,   19), S(  68,   64), S(   0,    0), S(   0,    0)
    },
    .supported_pawn = {
        {
            S(   0,    0), S(   0,    0), S(  20,   16), S(  13,   13), S(  25,   19), S(  44,   51), S(   0,    0), S(   0,    0)
        },
        {
            S(   0,    0), S(   0,    0), S(  26,   20), S(  22,   21), S(  39,   39), S( 117,   82), S(   0,    0), S(   0,    0)
        }
    },
    .blocked_pawn = {
        S(  -9,  -11), S( -15,  -44)
    },
    .candidate_passed = {
        {
            S(   0,    0), S(   6,   -8), S(   5,   -2), S(  -2,   10), S(  -1,   11), S(  -2,   33), S(   0,    0), S(   0,    0)
        },
        {
            S(   0,    0), S(   6,   -6), S(   7,    1), S(   5,   19), S(   3,   47), S(   2,   60), S(   0,    0), S(   0,    0)
        }
    },
    .pawn_island = S( -19,   13),
    .passed_pawn = {
        {
            S(   0,    0), S( -28,   -7), S( -23,    3), S( -13,   19), S(  -2,   38), S(  -2,   59), S(  50,   83), S(   0,    0)
        },
        {
            S(   0,    0), S( -16,  -18), S( -15,   -2), S(  -5,   22), S(   9,   50), S(  20,   68), S(  88,   86), S(   0,    0)
        },
        {
            S(   0,    0), S( -23,   -4), S( -18,    7), S(  -6,   33), S(   9,   54), S(   5,   82), S( 101,  125), S(   0,    0)
        },
        {
            S(   0,    0), S( -18,   -8), S(  -9,    6), S(   4,   41), S(  24,   78), S(  53,  111), S( 216,  209), S(   0,    0)
        },
        {
            S(   0,    0), S( -88,   22), S( -69,   28), S( -53,   69), S(  -7,  105), S(  57,  133), S( 145,  208), S(   0,    0)
        }
    },
    .passed_pawn_file = {
        S(   0,    5), S(  11,    5), S(   5,   -3), S(   5,   -8), S( -12,   -2), S( -14,   -1), S( -11,    7), S(   1,   -5)
    },
    .passed_connected = {
        {
            S(   0,    0), S(  10,  -10), S(   6,   10), S(  16,   18), S(  49,   25), S( 119,   44), S( 168,  182), S(   0,    0)
        },
        {
            S(   0,    0), S(   0,    0), S(  42,    6), S(  30,   14), S(  48,   29), S(  93,   49), S( 199,   55), S(   0,    0)
        },
        {
            S(   0,    0), S(   0,    0), S(  53,   -3), S(  44,   28), S(  81,   49), S( 138,   95), S( 218,  221), S(   0,    0)
        }
    },
    .passed_our_king_dist = {
        S( -44,   56), S(  -2,   46), S(   8,   25), S(  -7,   10), S(  -7,   -8), S(  -2,  -19), S(  13,  -26), S(   7,  -25)
    },
    .passed_their_king_dist = {
        S( -70,  -12), S( -14,  -15), S(  11,  -24), S(   6,   -5), S(   4,   10), S(   3,   20), S( -10,   29), S( -11,   21)
    },
    .passed_rook_behind = {
        S( -16,  -50), S(  16,   25)
    },
    .knight_mobility = {
        S( -62, -138), S( -38,  -61), S( -23,  -28), S( -10,  -15), S(  -2,   -6), S(   3,    7), S(  10,    9), S(  17,    9), S(  22,    4)
    },
    .bishop_mobility = {
        S( -53,  -84), S( -39,  -38), S( -17,  -28), S( -10,  -10), S(  -1,   -3), S(   6,    3), S(  11,    7),
        S(  13,    7), S(  16,    8), S(  19,    6), S(  25,    3), S(  36,   -3), S(  35,    1), S(  52,  -11)
    },
    .rook_mobility = {
        S(-142,  -99), S( -29,  -74), S( -10,  -43), S( -12,  -27), S(  -8,  -20), S(  -8,   -9), S(  -3,   -4), S(   1,    0),
        S(   6,    4), S(  11,    6), S(  14,    9), S(  19,   10), S(  24,   10), S(  25,   13), S(  37,    4)
    },
    .queen_mobility = {
        S(-175, -219), S( -70, -167), S( -28, -132), S( -19,  -83), S( -13,  -69), S( -11,  -42), S(  -8,  -28),
        S(  -6,  -17), S(  -3,  -11), S(  -1,   -2), S(   1,    3), S(   3,    8), S(   4,   11), S(   5,   13),
        S(   4,   14), S(   4,   15), S(   5,   13), S(   7,    9), S(   9,    4), S(  16,   -5), S(  22,  -15),
        S(  37,  -32), S(  44,  -41), S(  62,  -64), S(  66,  -71), S(  66,  -86), S(  42,  -81), S(  28,  -89)
    },
    .knight_outpost = {
        {
            S(  15,  -10), S(  25,    1)
        },
        {
            S(  24,   -9), S(  34,   10)
        }
    },
    .bishop_outpost = {
        {
            S(   5,   -6), S(  24,    6)
        },
        {
            S(  15,   -8), S(  41,    5)
        }
    },
    .reachable_outpost = S(  21,   13),
    .minor_behind_pawn = S(  11,    3),
    .bishop_pawns_same_color = {
        S(   8,    0), S(   9,    0), S(   5,    0), S(   0,    0), S(  -4,    0), S(  -6,   -2), S(  -9,   -4), S( -11,  -11), S( -12,  -24)
    },
    .bishop_rammed_pawns = S(  -1,  -17),
    .bishop_long_diagonal = S(  19,   28),
    .knight_king_protector = S(   7,    8),
    .bishop_king_protector = S(   4,    4),
    .rook_open_file = {
        S(  26,   -3), S(  30,   -4), S(  19,   10), S(  18,   18), S(  23,   15), S(  32,    3), S(  52,   -4), S(  55,   -9)
    },
    .rook_semi_open_file = {
        S(  12,   18), S(  19,    1), S(  11,    4), S(   4,    8), S(   8,    4), S(  15,   -2), S(  25,   -7), S(   7,   12)
    },
    .rook_on_seventh = S( -10,   33),
    .rook_connected = S(  -2,   -3),
    .rook_trapped = S(   0,  -26),
    .rook_on_king_ring = S(  15,  -17),
    .queen_weak_slider = S( -21,    3),
    .queen_infiltration = S(  15,   -1),
    .king_shelter = {
        {
            S(   0,    0), S(  32,   -4), S(  24,    4), S(  11,   10), S(   7,   10), S(   1,   20), S(   3,   28), S(   0,    0)
        },
        {
            S(   0,    0), S(  17,   -8), S(  12,    0), S(  -7,    9), S( -16,    9), S( -39,   26), S( -52,   57), S(   0,    0)
        }
    },
    .king_storm = {
        {
            S(   0,    0), S(  35,   78), S( -29,   69), S( -18,   25), S(  -5,    5)
        },
        {
            S(   0,    0), S(   0,    0), S( -30,  -12), S(  -4,   -6), S(  11,  -11)
        }
    },
    .king_open_file = {
        S(-101,   28), S(-100,   13), S( -66,    0), S( -36,  -18), S( -32,  -11), S( -59,   -1), S( -72,   11), S( -59,   15)
    },
    .king_semi_open_file = {
        S( -45,   45), S( -59,   23), S( -31,   -2), S( -25,  -14), S(  -4,  -18), S( -42,    5), S( -33,   17), S( -35,   31)
    },
    .king_pawnless_flank = S( -26,  -61),
    .king_zone_attacks = {
        S(  11,   -3), S(   6,    0), S(   0,    2), S(   3,    6)
    },
    .king_attack_count = {
        S(   0,    0), S(  -6,   -2), S( -15,   39), S(  -6,   51), S(  30,   34), S(  62,    4), S(  51,   49), S( 100,  100)
    },
    .king_queenless_attack = S( -20,  -29),
    .safe_check = {
        S(  56,    1), S(  18,   18), S(  54,   -1), S(  25,   46)
    },
    .contact_check = {
        S(  71,   14), S(  81,   42)
    },
    .king_zone_weak = S(  14,   -1),
    .king_flank_attack = {
        S(   3,   -3), S(   5,   -2)
    },
    .threat_by_pawn = {
        S(  67,   43), S(  62,   50), S(  69,   25), S(  60,    1)
    },
    .threat_by_minor = {
        S(   6,   18), S(  21,   23), S(  21,   10), S(  68,   10), S(  43,   17)
    },
    .threat_by_rook = {
        S(   6,   21), S(  26,   39), S(  34,   31), S( -14,   17), S(  48,   14)
    },
    .threat_by_king = S(  26,   24),
    .hanging_piece = S(  16,   15),
    .push_threat = S(  14,   12),
    .restricted_piece = S(   4,   -1),
    .space = S(   1,    0)
};
// clang-format on

inline constexpr ColorArray<PieceTypeArray<SquareArray<i32>>> COMBINED_MAT_PST = [] {
    ColorArray<PieceTypeArray<SquareArray<i32>>> res {};
    for (Color c : Color::all())
    {
        const i32 sign = (c == Color::WHITE) ? 1 : -1;
        for (PieceType pt : PieceType::all())
        {
            const i32 mat = DEFAULT_WEIGHTS.material[pt];
            for (Square sq : Square::all())
            {
                const Square rel_sq = sq.relative_to(c);
                res[c][pt][sq] = (mat + DEFAULT_WEIGHTS.pst[pt][rel_sq]) * sign;
            }
        }
    }
    return res;
}();

struct SideEvalInfo
{
    Bitboard pawn_attacks = Bitboard::EMPTY;
    Bitboard pawn_double_attacks = Bitboard::EMPTY;
    Bitboard pawn_front_span = Bitboard::EMPTY;
    Bitboard pawn_rear_span = Bitboard::EMPTY;
    Bitboard pawn_attack_spans = Bitboard::EMPTY;
    Bitboard passed_pawns = Bitboard::EMPTY;
    Bitboard mobility_area = Bitboard::EMPTY;
    Bitboard king_zone = Bitboard::EMPTY;
    Bitboard king_attacks = Bitboard::EMPTY;
    Bitboard knight_attacks = Bitboard::EMPTY;
    Bitboard bishop_attacks = Bitboard::EMPTY;
    Bitboard rook_attacks = Bitboard::EMPTY;
    Bitboard queen_attacks = Bitboard::EMPTY;
    Bitboard all_attacks = Bitboard::EMPTY;
    Bitboard double_attacks = Bitboard::EMPTY;
    Square ksq = Square::NONE;
    i32 king_attackers_count = 0;
};

template <Color Us>
[[gnu::always_inline]] inline void
init_side_eval_info(const Position& pos, Bitboard occ, SideEvalInfo& us, Bitboard our_pawn_attacks, Bitboard their_pawn_attacks)
{
    constexpr Direction Up = pawn_push(Us);
    constexpr Direction Down = -Up;
    constexpr Bitboard LowRanks =
        (Us == Color::WHITE) ? (Bitboard::RANK_2 | Bitboard::RANK_3) : (Bitboard::RANK_7 | Bitboard::RANK_6);

    const Bitboard our_pawns = pos.pieces(Us, PieceType::PAWN);
    const Square ksq = pos.king_square(Us);

    us.ksq = ksq;
    us.pawn_attacks = our_pawn_attacks;
    us.pawn_double_attacks = eval_masks::pawn_double_attacks_bb<Us>(our_pawns);
    us.pawn_front_span = eval_masks::fill_forward<Us>(our_pawns.shift(Up));
    us.pawn_rear_span = eval_masks::fill_backward<Us>(our_pawns.shift(Down));
    us.pawn_attack_spans = eval_masks::fill_forward<Us>(our_pawn_attacks);
    us.king_zone = eval_masks::KING_ZONE_MASK[Us][ksq];
    us.king_attacks = attacks::king(ksq);

    const Bitboard blocked_or_low = our_pawns & (occ.shift(Down) | LowRanks);
    us.mobility_area = ~(Bitboard::from_square(ksq) | blocked_or_low | their_pawn_attacks);

    us.all_attacks = our_pawn_attacks | us.king_attacks;
    us.double_attacks = us.pawn_double_attacks | (our_pawn_attacks & us.king_attacks);
}

template <Color Us, bool Trace>
[[gnu::always_inline]] inline void evaluate_pieces_and_pawns(
    const Position& pos, const EvalWeights& w, EvalTrace* trace, i32& score, Bitboard occ, SideEvalInfo& us,
    const SideEvalInfo& them
)
{
    constexpr Color Them = !Us;
    constexpr Direction Up = pawn_push(Us);
    constexpr Direction Down = -Up;

    auto add = [&](const i32& weight) {
        if constexpr (Us == Color::WHITE)
            score += weight;
        else
            score -= weight;
        if constexpr (Trace)
        {
            const usize idx = static_cast<usize>(&weight - reinterpret_cast<const i32*>(&w));
            trace->coeffs[idx] = static_cast<i8>(trace->coeffs[idx] + (Us == Color::WHITE ? 1 : -1));
        }
    };

    auto add_n = [&](const i32& weight, i32 count) {
        if constexpr (Us == Color::WHITE)
            score += weight * count;
        else
            score -= weight * count;
        if constexpr (Trace)
        {
            const usize idx = static_cast<usize>(&weight - reinterpret_cast<const i32*>(&w));
            trace->coeffs[idx] = static_cast<i8>(trace->coeffs[idx] + (Us == Color::WHITE ? count : -count));
        }
    };

    const Bitboard our_pawns = pos.pieces(Us, PieceType::PAWN);
    const Bitboard their_pawns = pos.pieces(Them, PieceType::PAWN);
    const Bitboard all_pawns = our_pawns | their_pawns;
    const u32 our_pawn_count = our_pawns.popcount();
    __ASSERT__(our_pawn_count <= 8);
    const Square our_ksq = us.ksq;
    const Bitboard enemy_king_zone = them.king_zone;
    const Bitboard mob_area = us.mobility_area;

    const bool fast_pst = !Trace && (&w == &DEFAULT_WEIGHTS);

    // === Pawns ===
    if (!fast_pst)
    {
        if constexpr (!Trace) add_n(w.material[PieceType::PAWN], static_cast<i32>(our_pawns.popcount()));
        for (Square sq : our_pawns) add(w.pst[PieceType::PAWN][sq.relative_to(Us)]);
    }
    else
    {
        for (Square sq : our_pawns) score += COMBINED_MAT_PST[Us][PieceType::PAWN][sq];
    }

    const Bitboard our_pawn_files = eval_masks::file_fill(our_pawns);
    const Bitboard our_adj_files = our_pawn_files.shift(Direction::E) | our_pawn_files.shift(Direction::W);

    // Pawn islands
    const u32 files_mask = static_cast<u32>(our_pawn_files.raw & 0xFFu);
    const i32 islands = std::popcount(files_mask & ~(files_mask << 1));
    if (islands > 1) add_n(w.pawn_island, islands - 1);

    // Doubled pawns
    const Bitboard doubled = our_pawns & us.pawn_front_span;
    for (Square sq : doubled)
    {
        const bool semi_open = !(them.pawn_front_span & sq);
        add(w.doubled_pawn[semi_open][sq.file().raw]);
    }

    // Isolated pawns
    const Bitboard isolated = our_pawns & ~our_adj_files;
    for (Square sq : isolated)
    {
        const bool semi_open = !(them.pawn_front_span & sq);
        add(w.isolated_pawn[semi_open][sq.file().raw]);
    }

    // Backward pawns
    const Bitboard backward = our_pawns & ~isolated & ~us.pawn_attack_spans & (them.pawn_attacks | their_pawns).shift(Down);
    for (Square sq : backward)
    {
        const bool semi_open = !(them.pawn_front_span & sq);
        add(w.backward_pawn[semi_open][sq.file().raw]);
    }

    // Passed and candidate passed pawns (computed before phalanx/supported so non-passed and passed never overlap)
    const Bitboard unopposed = our_pawns & ~us.pawn_rear_span & ~them.pawn_front_span;
    us.passed_pawns = unopposed & ~them.pawn_attack_spans;
    const Bitboard non_passed = our_pawns & ~us.passed_pawns;

    // Phalanx and supported non-passed pawns
    const Bitboard phalanx_mask = our_pawns.shift(Direction::E) | our_pawns.shift(Direction::W);
    const Bitboard np_phalanx = non_passed & phalanx_mask;
    const Bitboard np_supported = non_passed & us.pawn_attacks;
    for (Square sq : np_phalanx & ~np_supported) add(w.phalanx_pawn[sq.rank().relative_to(Us).raw]);
    for (Square sq : np_supported & ~np_phalanx) add(w.supported_pawn[0][sq.rank().relative_to(Us).raw]);
    for (Square sq : np_supported& np_phalanx) add(w.supported_pawn[1][sq.rank().relative_to(Us).raw]);

    // Blocked pawns on 5th and 6th relative ranks
    const Bitboard blocked = our_pawns & their_pawns.shift(Down);
    constexpr Bitboard r5 = (Us == Color::WHITE) ? Bitboard::RANK_5 : Bitboard::RANK_4;
    constexpr Bitboard r6 = (Us == Color::WHITE) ? Bitboard::RANK_6 : Bitboard::RANK_3;
    if (const u32 c5 = (blocked & r5).popcount()) add_n(w.blocked_pawn[0], static_cast<i32>(c5));
    if (const u32 c6 = (blocked & r6).popcount()) add_n(w.blocked_pawn[1], static_cast<i32>(c6));

    const Bitboard pot_candidates = unopposed & them.pawn_attack_spans;
    for (Square sq : pot_candidates)
    {
        const Square stop_sq = sq + Up;
        const Bitboard adj_files = eval_masks::ADJACENT_FILES_BB[sq.file().raw];
        const u32 sentries = (eval_masks::PASSED_PAWN_MASK[Us][stop_sq] & adj_files & their_pawns).popcount();
        const u32 supporters = (eval_masks::PASSED_PAWN_MASK[Them][stop_sq] & adj_files & our_pawns).popcount();
        if (supporters >= sentries)
        {
            const bool can_adv = !(occ & stop_sq) && ((attacks::pawn(stop_sq, Them) & our_pawns).popcount() >=
                                                      (attacks::pawn(stop_sq, Us) & their_pawns).popcount());
            add(w.candidate_passed[can_adv][sq.rank().relative_to(Us).raw]);
        }
    }

    const Bitboard outposts = eval_masks::OUTPOST_RANKS[Us] & ~them.pawn_attack_spans;
    const Bitboard behind_pawn = our_pawns.shift(Down);

    // === Knights ===
    const Bitboard our_knights = pos.pieces(Us, PieceType::KNIGHT);
    const i32 knight_count = static_cast<i32>(our_knights.popcount());
    if (knight_count > 0)
    {
        if constexpr (!Trace)
        {
            if (!fast_pst) add_n(w.material[PieceType::KNIGHT], knight_count);
        }
        if (knight_count > 1) add(w.knight_pair);
        add_n(w.knight_pawn_adj[our_pawn_count], knight_count);

        for (Square sq : our_knights)
        {
            if (!fast_pst)
                add(w.pst[PieceType::KNIGHT][sq.relative_to(Us)]);
            else
                score += COMBINED_MAT_PST[Us][PieceType::KNIGHT][sq];

            const Bitboard att = attacks::knight(sq);
            us.double_attacks |= us.all_attacks & att;
            us.all_attacks |= att;
            us.knight_attacks |= att;

            add(w.knight_mobility[(att & mob_area).popcount()]);

            if (outposts & sq)
            {
                const bool central = eval_masks::CENTER_FILES & sq;
                const bool defended = us.pawn_attacks & sq;
                add(w.knight_outpost[central][defended]);
            }
            else if (att & outposts & us.pawn_attacks & ~pos.pieces(Us))
            {
                add(w.reachable_outpost);
            }

            if (behind_pawn & sq) add(w.minor_behind_pawn);

            if (eval_masks::CHEBYSHEV_DIST[sq][our_ksq] <= 2) add(w.knight_king_protector);

            if (const Bitboard kz = att & enemy_king_zone)
            {
                add_n(w.king_zone_attacks[0], static_cast<i32>(kz.popcount()));
                us.king_attackers_count++;
            }
        }
    }

    // === Bishops ===
    const Bitboard our_bishops = pos.pieces(Us, PieceType::BISHOP);
    const i32 bishop_count = static_cast<i32>(our_bishops.popcount());
    if (bishop_count > 0)
    {
        if constexpr (!Trace)
        {
            if (!fast_pst) add_n(w.material[PieceType::BISHOP], bishop_count);
        }
        if ((our_bishops & eval_masks::LIGHT_SQUARES) && (our_bishops & eval_masks::DARK_SQUARES)) add(w.bishop_pair);

        const Bitboard occ_diag = occ ^ pos.pieces(Us, PieceType::QUEEN);
        for (Square sq : our_bishops)
        {
            if (!fast_pst)
                add(w.pst[PieceType::BISHOP][sq.relative_to(Us)]);
            else
                score += COMBINED_MAT_PST[Us][PieceType::BISHOP][sq];

            const Bitboard att = attacks::bishop(sq, occ_diag);
            us.double_attacks |= us.all_attacks & att;
            us.all_attacks |= att;
            us.bishop_attacks |= att;

            add(w.bishop_mobility[(att & mob_area).popcount()]);

            if (outposts & sq)
            {
                const bool central = eval_masks::CENTER_FILES & sq;
                const bool defended = us.pawn_attacks & sq;
                add(w.bishop_outpost[central][defended]);
            }

            if (behind_pawn & sq) add(w.minor_behind_pawn);

            const Bitboard same_col = (eval_masks::LIGHT_SQUARES & sq) ? eval_masks::LIGHT_SQUARES : eval_masks::DARK_SQUARES;
            const u32 same_col_pawns = (our_pawns & same_col).popcount();
            __ASSERT__(same_col_pawns <= 8);
            add(w.bishop_pawns_same_color[same_col_pawns]);

            if (const u32 rammed = (blocked & same_col).popcount()) add_n(w.bishop_rammed_pawns, static_cast<i32>(rammed));

            if ((eval_masks::LONG_DIAGONALS & sq) && !(eval_masks::LONG_DIAG_BLOCKERS[sq] & all_pawns) &&
                !(eval_masks::CENTER_SQUARES & sq))
            {
                add(w.bishop_long_diagonal);
            }

            if (eval_masks::CHEBYSHEV_DIST[sq][our_ksq] <= 2) add(w.bishop_king_protector);

            if (const Bitboard kz = att & enemy_king_zone)
            {
                add_n(w.king_zone_attacks[1], static_cast<i32>(kz.popcount()));
                us.king_attackers_count++;
            }
        }
    }

    // === Rooks ===
    const Bitboard our_rooks = pos.pieces(Us, PieceType::ROOK);
    const i32 rook_count = static_cast<i32>(our_rooks.popcount());
    if (rook_count > 0)
    {
        if constexpr (!Trace)
        {
            if (!fast_pst) add_n(w.material[PieceType::ROOK], rook_count);
        }
        if (rook_count > 1) add(w.rook_pair);
        add_n(w.rook_pawn_adj[our_pawn_count], rook_count);

        const Bitboard occ_ortho = occ ^ our_rooks ^ pos.pieces(Us, PieceType::QUEEN);
        constexpr Bitboard rank_7 = (Us == Color::WHITE) ? Bitboard::RANK_7 : Bitboard::RANK_2;
        constexpr Bitboard rank_8 = (Us == Color::WHITE) ? Bitboard::RANK_8 : Bitboard::RANK_1;
        const bool seventh_active = (pos.pieces(Them, PieceType::KING) & (rank_7 | rank_8)) || (their_pawns & rank_7);

        for (Square sq : our_rooks)
        {
            if (!fast_pst)
                add(w.pst[PieceType::ROOK][sq.relative_to(Us)]);
            else
                score += COMBINED_MAT_PST[Us][PieceType::ROOK][sq];

            const Bitboard att = attacks::rook(sq, occ_ortho);
            us.double_attacks |= us.all_attacks & att;
            us.all_attacks |= att;
            us.rook_attacks |= att;

            const u32 mob = (att & mob_area).popcount();
            add(w.rook_mobility[mob]);

            const u8 f = sq.file().raw;
            const Bitboard f_bb = eval_masks::FILE_BB[f];
            if (!(f_bb & our_pawns))
            {
                if (!(f_bb & their_pawns))
                    add(w.rook_open_file[f]);
                else
                    add(w.rook_semi_open_file[f]);

                if (f_bb & enemy_king_zone) add(w.rook_on_king_ring);
            }
            else if (mob <= 3)
            {
                const u8 kf = our_ksq.file().raw;
                if ((kf < 4 && f < kf) || (kf >= 4 && f > kf)) add(w.rook_trapped);
            }

            if (seventh_active && (rank_7 & sq)) add(w.rook_on_seventh);

            if (att & (our_rooks | pos.pieces(Us, PieceType::QUEEN))) add(w.rook_connected);

            if (const Bitboard kz = att & enemy_king_zone)
            {
                add_n(w.king_zone_attacks[2], static_cast<i32>(kz.popcount()));
                us.king_attackers_count++;
            }
        }
    }

    // === Queens ===
    const Bitboard our_queens = pos.pieces(Us, PieceType::QUEEN);
    const i32 queen_count = static_cast<i32>(our_queens.popcount());
    if (queen_count > 0)
    {
        if constexpr (!Trace)
        {
            if (!fast_pst) add_n(w.material[PieceType::QUEEN], queen_count);
        }

        const Bitboard enemy_b = pos.pieces(Them, PieceType::BISHOP);
        const Bitboard enemy_r = pos.pieces(Them, PieceType::ROOK);
        constexpr Bitboard infil_ranks = (Us == Color::WHITE) ? Bitboard::RANK_5 : Bitboard::RANK_4;

        for (Square sq : our_queens)
        {
            if (!fast_pst)
                add(w.pst[PieceType::QUEEN][sq.relative_to(Us)]);
            else
                score += COMBINED_MAT_PST[Us][PieceType::QUEEN][sq];

            const Bitboard b_att = attacks::bishop(sq, occ);
            const Bitboard r_att = attacks::rook(sq, occ);
            const Bitboard att = b_att | r_att;

            us.double_attacks |= us.all_attacks & att;
            us.all_attacks |= att;
            us.queen_attacks |= att;

            add(w.queen_mobility[(att & mob_area).popcount()]);

            if (((attacks::bishop_empty(sq) & enemy_b) && (attacks::bishop(sq, occ ^ (b_att & occ)) & enemy_b)) ||
                ((attacks::rook_empty(sq) & enemy_r) && (attacks::rook(sq, occ ^ (r_att & occ)) & enemy_r)))
            {
                add(w.queen_weak_slider);
            }

            if ((infil_ranks & sq) && !(them.pawn_attack_spans & sq)) add(w.queen_infiltration);

            if (const Bitboard kz = att & enemy_king_zone)
            {
                add_n(w.king_zone_attacks[3], static_cast<i32>(kz.popcount()));
                us.king_attackers_count++;
            }
        }
    }

    // === King ===
    if (!fast_pst)
        add(w.pst[PieceType::KING][our_ksq.relative_to(Us)]);
    else
        score += COMBINED_MAT_PST[Us][PieceType::KING][our_ksq];

    const u8 kf = our_ksq.file().raw;
    const Bitboard kf_bb = eval_masks::FILE_BB[kf];
    if (!(eval_masks::KING_FLANK_MASK[kf] & all_pawns))
    {
        add(w.king_pawnless_flank);
    }
    else if (!(kf_bb & our_pawns))
    {
        if (!(kf_bb & their_pawns))
            add(w.king_open_file[kf]);
        else
            add(w.king_semi_open_file[kf]);
    }

    const u8 cf = std::clamp<u8>(kf, 1, 6);
    for (i32 d = -1; d <= 1; ++d)
    {
        const u8 f = static_cast<u8>(static_cast<i32>(cf) + d);
        const Bitboard f_bb = eval_masks::FILE_BB[f];

        const Bitboard our_f_pawns = our_pawns & f_bb;
        u8 our_r = 8;
        if (our_f_pawns)
        {
            our_r = (Us == Color::WHITE) ? our_f_pawns.lsb().rank().raw : static_cast<u8>(7 - our_f_pawns.msb().rank().raw);
            __ASSERT__(our_r >= 1 && our_r <= 6);
            add(w.king_shelter[f == kf][our_r]);
        }

        const Bitboard their_f_pawns = their_pawns & f_bb;
        if (their_f_pawns)
        {
            const u8 their_r =
                (Us == Color::WHITE) ? their_f_pawns.lsb().rank().raw : static_cast<u8>(7 - their_f_pawns.msb().rank().raw);
            if (their_r <= 4)
            {
                const bool storm_blocked = (their_r == static_cast<u8>(our_r + 1));
                add(w.king_storm[storm_blocked][their_r]);
            }
        }
    }
}

template <Color Us, bool Trace>
[[gnu::always_inline]] inline void evaluate_post_attacks(
    const Position& pos, const EvalWeights& w, EvalTrace* trace, i32& score, Bitboard occ, const SideEvalInfo& us,
    const SideEvalInfo& them
)
{
    constexpr Color Them = !Us;
    constexpr Direction Up = pawn_push(Us);

    auto add = [&](const i32& weight) {
        if constexpr (Us == Color::WHITE)
            score += weight;
        else
            score -= weight;
        if constexpr (Trace)
        {
            const usize idx = static_cast<usize>(&weight - reinterpret_cast<const i32*>(&w));
            trace->coeffs[idx] = static_cast<i8>(trace->coeffs[idx] + (Us == Color::WHITE ? 1 : -1));
        }
    };

    auto add_n = [&](const i32& weight, i32 count) {
        if constexpr (Us == Color::WHITE)
            score += weight * count;
        else
            score -= weight * count;
        if constexpr (Trace)
        {
            const usize idx = static_cast<usize>(&weight - reinterpret_cast<const i32*>(&w));
            trace->coeffs[idx] = static_cast<i8>(trace->coeffs[idx] + (Us == Color::WHITE ? count : -count));
        }
    };

    const Bitboard our_pawns = pos.pieces(Us, PieceType::PAWN);
    const Bitboard their_pawns = pos.pieces(Them, PieceType::PAWN);
    const Square our_ksq = us.ksq;
    const Square their_ksq = them.ksq;

    // Passed pawns
    if (us.passed_pawns)
    {
        const Bitboard phalanx_mask = our_pawns.shift(Direction::E) | our_pawns.shift(Direction::W);
        const Bitboard all_rooks = pos.pieces(PieceType::ROOK);

        for (Square sq : us.passed_pawns)
        {
            const u8 rel_r = sq.rank().relative_to(Us).raw;
            const u8 f = sq.file().raw;
            const Square stop_sq = sq + Up;

            // 5 mutually exclusive advance states:
            //   0 = blocked and unsafe
            //   1 = blocked and safe
            //   2 = unblocked and unsafe
            //   3 = unblocked and safe (path not free)
            //   4 = completely free forward path
            const Bitboard forward_path = eval_masks::FORWARD_FILE_BB[Us][sq];
            u8 state;
            if (!(forward_path & (occ | them.all_attacks)))
            {
                state = 4;
            }
            else
            {
                const bool can_advance = !(occ & stop_sq);
                const bool safe_advance = !(them.all_attacks & stop_sq) || us.all_attacks & stop_sq;
                state = static_cast<u8>((can_advance ? 2 : 0) + (safe_advance ? 1 : 0));
            }
            add(w.passed_pawn[state][rel_r]);

            // On the 7th rank, every pawn is passed so pawn PST already encodes the bonus
            if (rel_r < 6) add(w.passed_pawn_file[f]);

            // 3 mutually exclusive connected states for passed pawns
            const bool is_def = us.pawn_attacks & sq;
            const bool is_phx = phalanx_mask & sq;
            if (is_def)
                add(w.passed_connected[is_phx ? 2 : 1][rel_r]);
            else if (is_phx)
                add(w.passed_connected[0][rel_r]);

            add(w.passed_our_king_dist[eval_masks::CHEBYSHEV_DIST[our_ksq][stop_sq]]);
            add(w.passed_their_king_dist[eval_masks::CHEBYSHEV_DIST[their_ksq][stop_sq]]);

            const Bitboard rear_file = eval_masks::FORWARD_FILE_BB[Them][sq];
            if (rear_file & all_rooks)
            {
                const Bitboard behind_hits = attacks::rook(sq, occ) & rear_file;
                if (behind_hits & pos.pieces(Us, PieceType::ROOK))
                    add(w.passed_rook_behind[1]);
                else if (behind_hits & pos.pieces(Them, PieceType::ROOK))
                    add(w.passed_rook_behind[0]);
            }
        }
    }

    // King danger, weak squares, and safe checks
    const Bitboard enemy_non_kq_def = them.pawn_attacks | them.knight_attacks | them.bishop_attacks | them.rook_attacks;
    const Bitboard weak_enemy_sq =
        us.all_attacks & ~enemy_non_kq_def & ~them.double_attacks & (~them.all_attacks | us.double_attacks);

    if (us.king_attackers_count > 0)
    {
        const u32 atk_cnt = std::min(7u, static_cast<u32>(us.king_attackers_count));
        add(w.king_attack_count[atk_cnt]);
        if (us.king_attackers_count >= 2 && !pos.pieces(Us, PieceType::QUEEN)) add(w.king_queenless_attack);
    }

    const Bitboard safe_check_sqs = ~pos.pieces(Us) & (~them.all_attacks | (weak_enemy_sq & us.double_attacks));

    if (attacks::knight(their_ksq) & us.knight_attacks & safe_check_sqs) add(w.safe_check[0]);

    Bitboard queen_checks = Bitboard::EMPTY;
    Bitboard contact_sqs = Bitboard::EMPTY;

    const Bitboard bq_att = us.bishop_attacks | us.queen_attacks;
    if (attacks::bishop_empty(their_ksq) & bq_att)
    {
        const Bitboard diag_checks = attacks::bishop(their_ksq, occ) & safe_check_sqs;
        if (diag_checks & us.bishop_attacks) add(w.safe_check[1]);
        queen_checks |= diag_checks & us.queen_attacks;
    }

    const Bitboard rq_att = us.rook_attacks | us.queen_attacks;
    if (attacks::rook_empty(their_ksq) & rq_att)
    {
        const Bitboard ortho_checks = attacks::rook(their_ksq, occ) & safe_check_sqs;
        if (const Bitboard rook_checks = ortho_checks & us.rook_attacks)
        {
            if (const Bitboard rc = rook_checks & them.king_attacks)
            {
                add(w.contact_check[0]);
                contact_sqs |= rc;
            }
            else
            {
                add(w.safe_check[2]);
            }
        }
        queen_checks |= ortho_checks & us.queen_attacks;
    }

    if (queen_checks)
    {
        if (const Bitboard qc = queen_checks & them.king_attacks)
        {
            add(w.contact_check[1]);
            contact_sqs |= qc;
        }
        else
        {
            add(w.safe_check[3]);
        }
    }

    if (const u32 weak_kz = (them.king_zone & weak_enemy_sq & ~contact_sqs).popcount())
        add_n(w.king_zone_weak, static_cast<i32>(weak_kz));

    constexpr Bitboard enemy_half = (Us == Color::WHITE)
                                        ? (Bitboard::RANK_5 | Bitboard::RANK_6 | Bitboard::RANK_7 | Bitboard::RANK_8)
                                        : (Bitboard::RANK_4 | Bitboard::RANK_3 | Bitboard::RANK_2 | Bitboard::RANK_1);
    const Bitboard enemy_flank = eval_masks::KING_FLANK_MASK[their_ksq.file().raw] & enemy_half;
    if (const u32 fa1 = (enemy_flank & us.all_attacks & ~us.double_attacks).popcount())
        add_n(w.king_flank_attack[0], static_cast<i32>(fa1));
    if (const u32 fa2 = (enemy_flank & us.double_attacks).popcount()) add_n(w.king_flank_attack[1], static_cast<i32>(fa2));

    // Threats, hanging pieces, and space
    const Bitboard enemy_non_king = pos.pieces(Them) ^ pos.pieces(Them, PieceType::KING);
    const Bitboard enemy_minors_majors = enemy_non_king ^ their_pawns;
    const Bitboard poorly_defended = ~them.pawn_attacks & (~them.all_attacks | us.double_attacks);
    const Bitboard weak_enemies = enemy_non_king & poorly_defended;

    constexpr u8 THEM_BASE = (Them == Color::WHITE) ? 0 : 6;
    if (const Bitboard pawn_threats = us.pawn_attacks & enemy_minors_majors)
    {
        for (Square sq : pawn_threats)
        {
            const Piece p = pos.piece_at(sq);
            __ASSERT__(p.raw >= THEM_BASE + 1 && p.raw <= THEM_BASE + 4);
            add(w.threat_by_pawn[p.piece_type().raw - 1]);
        }
    }

    const Bitboard minor_att = us.knight_attacks | us.bishop_attacks;
    if (const Bitboard minor_threats = minor_att & (weak_enemies | pos.ortho_sliders(Them)))
    {
        for (Square sq : minor_threats)
        {
            const Piece p = pos.piece_at(sq);
            __ASSERT__(p.raw >= THEM_BASE && p.raw <= THEM_BASE + 4);
            add(w.threat_by_minor[p.piece_type().raw]);
        }
    }

    if (const Bitboard rook_threats = us.rook_attacks & (weak_enemies | pos.pieces(Them, PieceType::QUEEN)))
    {
        for (Square sq : rook_threats)
        {
            const Piece p = pos.piece_at(sq);
            __ASSERT__(p.raw >= THEM_BASE && p.raw <= THEM_BASE + 4);
            add(w.threat_by_rook[p.piece_type().raw]);
        }
    }

    if (const u32 kt = (us.king_attacks & weak_enemies).popcount()) add_n(w.threat_by_king, static_cast<i32>(kt));

    const Bitboard hanging =
        enemy_non_king & us.all_attacks & (~them.all_attacks | (enemy_minors_majors & us.double_attacks & ~them.double_attacks));
    if (const u32 hc = hanging.popcount()) add_n(w.hanging_piece, static_cast<i32>(hc));

    const Bitboard safe_pushes = our_pawns.shift(Up) & ~occ & (~them.all_attacks | us.all_attacks);
    const Bitboard push_attacks = eval_masks::pawn_attacks_bb<Us>(safe_pushes) & enemy_minors_majors;
    if (const u32 pt_cnt = push_attacks.popcount()) add_n(w.push_threat, static_cast<i32>(pt_cnt));

    const Bitboard restricted = them.all_attacks & us.all_attacks & ~them.pawn_attacks & ~them.double_attacks;
    if (const u32 rc = restricted.popcount()) add_n(w.restricted_piece, static_cast<i32>(rc));

    const Bitboard safe_space =
        eval_masks::SPACE_MASK[Us] & ~our_pawns & ~them.pawn_attacks & (us.pawn_rear_span | (us.all_attacks & ~them.all_attacks));
    if (const u32 sp = safe_space.popcount()) add_n(w.space, static_cast<i32>(sp));
}

inline constexpr std::array<i32, 8> EG_SCALE_LEVELS = {0, 16, 32, 48, 64, 80, 96, 128};

// Endgame scale factor to account for drawish positions
[[nodiscard]] inline u8 compute_eg_scale_idx(const Position& pos, i32 score_sign)
{
    const Color strong = (score_sign >= 0) ? Color::WHITE : Color::BLACK;
    const Color weak = !strong;

    const u32 sp = pos.pieces(strong, PieceType::PAWN).popcount();
    const u32 wp = pos.pieces(weak, PieceType::PAWN).popcount();

    const u32 sn = pos.pieces(strong, PieceType::KNIGHT).popcount();
    const u32 sb = pos.pieces(strong, PieceType::BISHOP).popcount();
    const u32 sr = pos.pieces(strong, PieceType::ROOK).popcount();
    const u32 sq = pos.pieces(strong, PieceType::QUEEN).popcount();

    const u32 wn = pos.pieces(weak, PieceType::KNIGHT).popcount();
    const u32 wb = pos.pieces(weak, PieceType::BISHOP).popcount();
    const u32 wr = pos.pieces(weak, PieceType::ROOK).popcount();
    const u32 wq = pos.pieces(weak, PieceType::QUEEN).popcount();

    const i32 s_npm = static_cast<i32>((sn + sb) * 3 + sr * 5 + sq * 9);
    const i32 w_npm = static_cast<i32>((wn + wb) * 3 + wr * 5 + wq * 9);

    const Bitboard white_b = pos.pieces(Color::WHITE, PieceType::BISHOP);
    const Bitboard black_b = pos.pieces(Color::BLACK, PieceType::BISHOP);
    const bool ocb = white_b.exactly_one() && black_b.exactly_one() &&
                     bool(white_b & eval_masks::LIGHT_SQUARES) != bool(black_b & eval_masks::LIGHT_SQUARES);

    // Opposite colored bishops endgame
    if (ocb && sr == 0 && wr == 0 && sq == 0 && wq == 0 && sn == 0 && wn == 0) return (sp <= wp + 1) ? 3 : 4;

    // Stronger side has no pawns left
    if (sp == 0)
    {
        // Single minor or two knights vs bare king cannot force mate
        if (s_npm <= 3 || (s_npm == 6 && sn == 2 && wp == 0)) return 0;
        // Equal or small non pawn advantage is generally drawish
        if (s_npm - w_npm <= 3) return (s_npm <= w_npm) ? 1 : 2;
    }

    // Opposite colored bishops with other pieces in early endgames
    if (ocb && s_npm <= 10 && w_npm <= 10) return 6;

    // Single pawn against minor/rook with small piece advantage
    if (sp == 1 && w_npm >= 3 && s_npm - w_npm <= 2) return 5;

    return 7;
}

template <bool Trace = false>
[[nodiscard]] i32 evaluate_hce(const Position& pos, const EvalWeights& w = DEFAULT_WEIGHTS, EvalTrace* trace = nullptr)
{
    i32 score = 0; // White perspective

    auto add_global = [&](const i32& weight, i32 count) {
        score += weight * count;
        if constexpr (Trace)
        {
            const usize idx = static_cast<usize>(&weight - reinterpret_cast<const i32*>(&w));
            trace->coeffs[idx] = static_cast<i8>(trace->coeffs[idx] + count);
        }
    };

    const Bitboard occ = pos.occupancy();
    const Bitboard w_pawns = pos.pieces(Color::WHITE, PieceType::PAWN);
    const Bitboard b_pawns = pos.pieces(Color::BLACK, PieceType::PAWN);

    SideEvalInfo w_info;
    SideEvalInfo b_info;

    const Bitboard w_pawn_att = eval_masks::pawn_attacks_bb<Color::WHITE>(w_pawns);
    const Bitboard b_pawn_att = eval_masks::pawn_attacks_bb<Color::BLACK>(b_pawns);

    init_side_eval_info<Color::WHITE>(pos, occ, w_info, w_pawn_att, b_pawn_att);
    init_side_eval_info<Color::BLACK>(pos, occ, b_info, b_pawn_att, w_pawn_att);

    // Tempo
    add_global(w.tempo, pos.side_to_move() == Color::WHITE ? 1 : -1);

    // Opposite-colored bishops imbalance
    const Bitboard wb = pos.pieces(Color::WHITE, PieceType::BISHOP);
    const Bitboard bb = pos.pieces(Color::BLACK, PieceType::BISHOP);
    if (wb.exactly_one() && bb.exactly_one() && bool(wb & eval_masks::LIGHT_SQUARES) != bool(bb & eval_masks::LIGHT_SQUARES))
    {
        const i32 pawn_diff = static_cast<i32>(w_pawns.popcount()) - static_cast<i32>(b_pawns.popcount());
        if (pawn_diff != 0) add_global(w.opposite_colored_bishops, pawn_diff);
    }

    evaluate_pieces_and_pawns<Color::WHITE, Trace>(pos, w, trace, score, occ, w_info, b_info);
    evaluate_pieces_and_pawns<Color::BLACK, Trace>(pos, w, trace, score, occ, b_info, w_info);

    evaluate_post_attacks<Color::WHITE, Trace>(pos, w, trace, score, occ, w_info, b_info);
    evaluate_post_attacks<Color::BLACK, Trace>(pos, w, trace, score, occ, b_info, w_info);

    // Phase score (24 = early game, 0 = endgame)
    i32 phase = static_cast<i32>(
        (pos.pieces(PieceType::KNIGHT) | pos.pieces(PieceType::BISHOP)).popcount() + pos.pieces(PieceType::ROOK).popcount() * 2 +
        pos.pieces(PieceType::QUEEN).popcount() * 4
    );
    phase = std::min(phase, 24);

    const i32 mg = mg_val(score);
    const i32 eg = eg_val(score);
    const i32 eg_scale = (phase <= 12) ? EG_SCALE_LEVELS[compute_eg_scale_idx(pos, eg)] : 128;
    const i32 eg_scaled = (eg * eg_scale) / 128;
    const i32 eval = (mg * phase + eg_scaled * (24 - phase)) / 24;
    return pos.side_to_move() == Color::WHITE ? eval : -eval;
}

namespace hce
{

[[nodiscard]] constexpr Score quiet_score(Color us, PieceType pt, Square from, Square to)
{
    return static_cast<Score>(
        mg_val(DEFAULT_WEIGHTS.pst[pt][to.relative_to(us)]) - mg_val(DEFAULT_WEIGHTS.pst[pt][from.relative_to(us)])
    );
}

[[nodiscard]] inline Score evaluate(const Position& pos)
{
    return static_cast<Score>(evaluate_hce<false>(pos));
}

} // namespace hce
