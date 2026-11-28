#include "movegen.hpp"
#include "masks.hpp"

namespace
{

[[nodiscard]] inline bool is_attacked_by_slider(Square sq, Bitboard occ, Bitboard bq, Bitboard rq)
{
    return ((attacks::bishop_empty(sq) & bq) && (attacks::bishop(sq, occ) & bq)) ||
           ((attacks::rook_empty(sq) & rq) && (attacks::rook(sq, occ) & rq));
}

[[nodiscard]] inline bool is_square_attacked_raw(
    Square sq, Color us, Bitboard their_pawns, Bitboard their_knights, Bitboard their_bq, Bitboard their_rq, Bitboard their_king,
    Bitboard occ
)
{
    if ((attacks::pawn(sq, us) & their_pawns) | (attacks::knight(sq) & their_knights) | (attacks::king(sq) & their_king))
        return true;

    return is_attacked_by_slider(sq, occ, their_bq, their_rq);
}

struct SliderCheckersAndPinned
{
    Bitboard checkers = Bitboard::EMPTY;
    Bitboard pinned = Bitboard::EMPTY;
};

[[nodiscard]] inline SliderCheckersAndPinned
compute_slider_checkers_and_pinned(Square ksq, Bitboard occ, Bitboard us_bb, Bitboard candidate_sliders)
{
    SliderCheckersAndPinned result {};
    for (Square p_sq : candidate_sliders)
    {
        const Bitboard ray_blockers = squares_between(ksq, p_sq) & occ;
        if (!ray_blockers.more_than_one())
        {
            if (!ray_blockers) result.checkers |= p_sq;
            result.pinned |= ray_blockers & us_bb;
        }
    }
    return result;
}

template <Color Us>
[[nodiscard]] constexpr std::pair<Square, Square> castle_walk_squares(u16 flag)
{
    __ASSERT__(flag == Move::KING_CASTLE || flag == Move::QUEEN_CASTLE);
    if (flag == Move::KING_CASTLE) return {Square::F1.relative_to(Us), Square::G1.relative_to(Us)};
    return {Square::D1.relative_to(Us), Square::C1.relative_to(Us)};
}

[[nodiscard]] inline bool
is_ep_legal(Square ksq, Square from, Square to, Color us, Bitboard occ, Bitboard bq, Bitboard rq, Bitboard checkers)
{
    __ASSERT__(ksq.raw < 64);
    __ASSERT__(from.raw < 64);
    __ASSERT__(to.raw < 64);
    const Square cap_sq = to - pawn_push(us);
    __ASSERT__(cap_sq.raw < 64);
    if (checkers && checkers != Bitboard::from_square(cap_sq)) return false;
    const Bitboard occ_after = (occ ^ from ^ cap_sq) | to;
    return !is_attacked_by_slider(ksq, occ_after, bq, rq);
}

[[nodiscard]] constexpr bool is_pinned_move_legal(Square ksq, Square from, Square to, Bitboard pinned)
{
    __ASSERT__(ksq.raw < 64);
    __ASSERT__(from.raw < 64);
    __ASSERT__(to.raw < 64);
    return !(pinned & from) || (line_through(ksq, from) & to);
}

template <Color Us, bool GenCaps, bool GenQuiets>
inline void generate_pawn_moves(const Position& pos, MoveList& list, Bitboard them_bb, Bitboard empty)
{
    constexpr Color Them = !Us;

    constexpr Bitboard pre_promo_rank = (Us == Color::WHITE) ? Bitboard::RANK_7 : Bitboard::RANK_2;
    constexpr Bitboard double_push_mid = (Us == Color::WHITE) ? Bitboard::RANK_3 : Bitboard::RANK_6;
    constexpr Direction up = pawn_push(Us);
    constexpr Direction left = (Us == Color::WHITE) ? Direction::NW : Direction::SW;
    constexpr Direction right = (Us == Color::WHITE) ? Direction::NE : Direction::SE;

    const Bitboard pawns = pos.pieces(Us, PieceType::PAWN);
    const Bitboard promo_pawns = pawns & pre_promo_rank;
    const Bitboard non_promo_pawns = pawns & ~pre_promo_rank;

    if constexpr (GenQuiets)
    {
        // Single pushes
        const Bitboard single_push = non_promo_pawns.shift(up) & empty;
        for (Square to : single_push) list.push_back(Move::make(to - up, to, Move::QUIET));

        // Double pushes
        const Bitboard double_push = (single_push & double_push_mid).shift(up) & empty;
        for (Square to : double_push) list.push_back(Move::make(to - up * 2, to, Move::DOUBLE_PUSH));
    }

    if constexpr (GenCaps)
    {
        // Capture left
        const Bitboard cap_left = non_promo_pawns.shift(left) & them_bb;
        for (Square to : cap_left) list.push_back(Move::make(to - left, to, Move::CAPTURE));

        // Capture right
        const Bitboard cap_right = non_promo_pawns.shift(right) & them_bb;
        for (Square to : cap_right) list.push_back(Move::make(to - right, to, Move::CAPTURE));

        // En passant
        const Square ep = pos.state().ep_square;
        if (ep != Square::NONE)
        {
            const Bitboard ep_attackers = attacks::pawn(ep, Them) & pawns;
            for (Square from : ep_attackers) list.push_back(Move::make(from, ep, Move::EN_PASSANT));
        }
    }

    // Promotions
    if (promo_pawns)
    {
        if constexpr (GenCaps || GenQuiets)
        {
            const Bitboard promo_push = promo_pawns.shift(up) & empty;
            for (Square to : promo_push)
            {
                const Square from = to - up;

                if constexpr (GenCaps) list.push_back(Move::make(from, to, Move::PROMO_QUEEN));

                if constexpr (GenQuiets)
                {
                    list.push_back(Move::make(from, to, Move::PROMO_KNIGHT));
                    list.push_back(Move::make(from, to, Move::PROMO_ROOK));
                    list.push_back(Move::make(from, to, Move::PROMO_BISHOP));
                }
            }
        }

        if constexpr (GenCaps)
        {
            const Bitboard promo_cap_left = promo_pawns.shift(left) & them_bb;
            for (Square to : promo_cap_left)
            {
                const Square from = to - left;
                list.push_back(Move::make(from, to, Move::PROMO_CAP_QUEEN));
                list.push_back(Move::make(from, to, Move::PROMO_CAP_KNIGHT));
                list.push_back(Move::make(from, to, Move::PROMO_CAP_ROOK));
                list.push_back(Move::make(from, to, Move::PROMO_CAP_BISHOP));
            }

            const Bitboard promo_cap_right = promo_pawns.shift(right) & them_bb;
            for (Square to : promo_cap_right)
            {
                const Square from = to - right;
                list.push_back(Move::make(from, to, Move::PROMO_CAP_QUEEN));
                list.push_back(Move::make(from, to, Move::PROMO_CAP_KNIGHT));
                list.push_back(Move::make(from, to, Move::PROMO_CAP_ROOK));
                list.push_back(Move::make(from, to, Move::PROMO_CAP_BISHOP));
            }
        }
    }
}

template <bool GenCaps, bool GenQuiets>
inline void add_piece_moves(MoveList& list, Square from, Bitboard attacks, Bitboard them_bb, Bitboard empty)
{
    if constexpr (GenCaps)
        for (Square to : attacks& them_bb) list.push_back(Move::make(from, to, Move::CAPTURE));
    if constexpr (GenQuiets)
        for (Square to : attacks& empty) list.push_back(Move::make(from, to, Move::QUIET));
}

template <Color Us, bool GenCaps, bool GenQuiets>
inline void generate_moves_for(const Position& pos, MoveList& list)
{
    constexpr Color Them = !Us;

    const Bitboard us_bb = pos.pieces(Us);
    const Bitboard them_bb = pos.pieces(Them);
    const Bitboard occ = us_bb | them_bb;
    const Bitboard empty = ~occ;

    // Pawns
    generate_pawn_moves<Us, GenCaps, GenQuiets>(pos, list, them_bb, empty);

    // Knights
    for (Square from : pos.pieces(Us, PieceType::KNIGHT))
        add_piece_moves<GenCaps, GenQuiets>(list, from, attacks::knight(from), them_bb, empty);

    // Bishops
    for (Square from : pos.pieces(Us, PieceType::BISHOP))
        add_piece_moves<GenCaps, GenQuiets>(list, from, attacks::bishop(from, occ), them_bb, empty);

    // Rooks
    for (Square from : pos.pieces(Us, PieceType::ROOK))
        add_piece_moves<GenCaps, GenQuiets>(list, from, attacks::rook(from, occ), them_bb, empty);

    // Queens
    for (Square from : pos.pieces(Us, PieceType::QUEEN))
        add_piece_moves<GenCaps, GenQuiets>(list, from, attacks::queen(from, occ), them_bb, empty);

    // King
    list.set_king_start();
    const Square ksq = pos.king_square(Us);
    add_piece_moves<GenCaps, GenQuiets>(list, ksq, attacks::king(ksq), them_bb, empty);

    // Castling
    if constexpr (GenQuiets)
    {
        const CastlingRights rights = pos.state().castling_rights;

        if constexpr (Us == Color::WHITE)
        {
            if (rights.has(CastlingRights::WHITE_OO) && !(occ & Bitboard::WHITE_OO_PATH))
                list.push_back(Move::make(Square::E1, Square::G1, Move::KING_CASTLE));
            if (rights.has(CastlingRights::WHITE_OOO) && !(occ & Bitboard::WHITE_OOO_PATH))
                list.push_back(Move::make(Square::E1, Square::C1, Move::QUEEN_CASTLE));
        }
        else
        {
            if (rights.has(CastlingRights::BLACK_OO) && !(occ & Bitboard::BLACK_OO_PATH))
                list.push_back(Move::make(Square::E8, Square::G8, Move::KING_CASTLE));
            if (rights.has(CastlingRights::BLACK_OOO) && !(occ & Bitboard::BLACK_OOO_PATH))
                list.push_back(Move::make(Square::E8, Square::C8, Move::QUEEN_CASTLE));
        }
    }
}

template <Color Us>
inline bool is_legal_helper(const Position& pos, Move m, Bitboard pinned, Bitboard checkers)
{
    __ASSERT__(m.data != 0);
    constexpr Color Them = !Us;
    const Square ksq = pos.king_square(Us);
    const Square from = m.from();
    const Square to = m.to();
    __ASSERT__(ksq.raw < 64);
    __ASSERT__(from.raw < 64);
    __ASSERT__(to.raw < 64);
    const Bitboard occ = pos.occupancy();

    if (from == ksq)
    {
        if (m.is_castle())
        {
            if (checkers) return false;
            const auto [sq1, sq2] = castle_walk_squares<Us>(m.flag());
            return !is_square_attacked<Them>(pos, sq1, occ) && !is_square_attacked<Them>(pos, sq2, occ);
        }

        const Bitboard occ_without_king = occ ^ ksq;
        return !is_square_attacked<Them>(pos, to, occ_without_king);
    }

    if (m.is_en_passant()) return is_ep_legal(ksq, from, to, Us, occ, pos.diag_sliders(Them), pos.ortho_sliders(Them), checkers);

    if (checkers)
    {
        if (checkers.more_than_one()) return false;
        const Square checker_sq = checkers.lsb();
        const Bitboard check_mask = squares_between(ksq, checker_sq) | checker_sq;
        if (!(check_mask & to)) return false;
    }

    return is_pinned_move_legal(ksq, from, to, pinned);
}

} // namespace

template <Color Attacker>
bool is_square_attacked(const Position& pos, Square sq, Bitboard occ)
{
    constexpr Color Opp = !Attacker;
    return is_square_attacked_raw(
        sq, Opp, pos.pieces(Attacker, PieceType::PAWN), pos.pieces(Attacker, PieceType::KNIGHT), pos.diag_sliders(Attacker),
        pos.ortho_sliders(Attacker), pos.pieces(Attacker, PieceType::KING), occ
    );
}

bool is_square_attacked(const Position& pos, Square sq, Color attacker_color, Bitboard occ)
{
    return attacker_color == Color::WHITE ? is_square_attacked<Color::WHITE>(pos, sq, occ)
                                          : is_square_attacked<Color::BLACK>(pos, sq, occ);
}

template <Color Side>
Bitboard all_attacks(const Position& pos)
{
    const Bitboard occ = pos.occupancy();
    const Bitboard pawns = pos.pieces(Side, PieceType::PAWN);

    constexpr Direction left = (Side == Color::WHITE) ? Direction::NW : Direction::SW;
    constexpr Direction right = (Side == Color::WHITE) ? Direction::NE : Direction::SE;

    Bitboard attacks = pawns.shift(left) | pawns.shift(right);

    for (Square sq : pos.pieces(Side, PieceType::KNIGHT)) attacks |= attacks::knight(sq);
    for (Square sq : pos.diag_sliders(Side)) attacks |= attacks::bishop(sq, occ);
    for (Square sq : pos.ortho_sliders(Side)) attacks |= attacks::rook(sq, occ);

    attacks |= attacks::king(pos.king_square(Side));
    return attacks;
}

Bitboard all_attacks(const Position& pos, Color attacker_color)
{
    return attacker_color == Color::WHITE ? all_attacks<Color::WHITE>(pos) : all_attacks<Color::BLACK>(pos);
}

Bitboard diag_slider_attackers_to(const Position& pos, Square sq, Bitboard occ)
{
    const Bitboard bq = pos.diag_sliders();
    const Bitboard cand_bq = attacks::bishop_empty(sq) & bq;
    return cand_bq ? (attacks::bishop(sq, occ) & cand_bq) : Bitboard::EMPTY;
}

Bitboard ortho_slider_attackers_to(const Position& pos, Square sq, Bitboard occ)
{
    const Bitboard rq = pos.ortho_sliders();
    const Bitboard cand_rq = attacks::rook_empty(sq) & rq;
    return cand_rq ? (attacks::rook(sq, occ) & cand_rq) : Bitboard::EMPTY;
}

Bitboard slider_attackers_to(const Position& pos, Square sq, Bitboard occ)
{
    return diag_slider_attackers_to(pos, sq, occ) | ortho_slider_attackers_to(pos, sq, occ);
}

Bitboard attackers_to(const Position& pos, Square sq, Bitboard occ)
{
    return (attacks::pawn(sq, Color::BLACK) & pos.pieces(Color::WHITE, PieceType::PAWN)) |
           (attacks::pawn(sq, Color::WHITE) & pos.pieces(Color::BLACK, PieceType::PAWN)) |
           (attacks::knight(sq) & pos.pieces(PieceType::KNIGHT)) | (attacks::king(sq) & pos.pieces(PieceType::KING)) |
           slider_attackers_to(pos, sq, occ);
}

PieceType least_valuable_attacker(const Position& pos, Bitboard attackers, Bitboard& from_bb)
{
    for (PieceType pt : PieceType::all())
    {
        const Bitboard candidates = attackers & pos.pieces(pt);
        if (candidates)
        {
            from_bb = candidates.lsb_bb();
            return pt;
        }
    }
    from_bb = Bitboard::EMPTY;
    return PieceType::NONE;
}

template <Color Us, GenType GT>
void generate_moves(const Position& pos, MoveList& list)
{
    constexpr bool GenCaps = (GT == GenType::Captures || GT == GenType::All);
    constexpr bool GenQuiets = (GT == GenType::Quiets || GT == GenType::All);
    generate_moves_for<Us, GenCaps, GenQuiets>(pos, list);
}

void generate_moves(const Position& pos, MoveList& list, GenType gt)
{
    if (pos.side_to_move() == Color::WHITE)
    {
        switch (gt)
        {
            case GenType::Captures: generate_moves<Color::WHITE, GenType::Captures>(pos, list); break;
            case GenType::Quiets: generate_moves<Color::WHITE, GenType::Quiets>(pos, list); break;
            case GenType::All: generate_moves<Color::WHITE, GenType::All>(pos, list); break;
        }
    }
    else
    {
        switch (gt)
        {
            case GenType::Captures: generate_moves<Color::BLACK, GenType::Captures>(pos, list); break;
            case GenType::Quiets: generate_moves<Color::BLACK, GenType::Quiets>(pos, list); break;
            case GenType::All: generate_moves<Color::BLACK, GenType::All>(pos, list); break;
        }
    }
}

template <Color Us>
bool is_pseudo_legal(const Position& pos, Move m)
{
    if (!m.is_valid()) return false;

    const Square from = m.from();
    const Square to = m.to();
    __ASSERT__(from.raw < 64);
    __ASSERT__(to.raw < 64);
    if (from == to) return false;

    const Piece p = pos.piece_at(from);
    if (p == Piece::NONE || p.color() != Us) return false;

    const Bitboard occ = pos.occupancy();
    const Bitboard us_bb = pos.pieces(Us);
    if (us_bb & to) return false;

    constexpr Color Them = !Us;
    constexpr Direction up = pawn_push(Us);
    constexpr Rank start_rank = (Us == Color::WHITE) ? Rank::R2 : Rank::R7;
    constexpr Rank promo_rank = (Us == Color::WHITE) ? Rank::R8 : Rank::R1;

    const PieceType pt = p.piece_type();

    if (m.is_castle())
    {
        if (pt != PieceType::KING || from != pos.king_square(Us)) return false;

        const CastlingRights rights = pos.state().castling_rights;
        if constexpr (Us == Color::WHITE)
        {
            if (m.flag() == Move::KING_CASTLE)
                return to == Square::G1 && rights.has(CastlingRights::WHITE_OO) && !(occ & Bitboard::WHITE_OO_PATH);
            if (m.flag() == Move::QUEEN_CASTLE)
                return to == Square::C1 && rights.has(CastlingRights::WHITE_OOO) && !(occ & Bitboard::WHITE_OOO_PATH);
        }
        else
        {
            if (m.flag() == Move::KING_CASTLE)
                return to == Square::G8 && rights.has(CastlingRights::BLACK_OO) && !(occ & Bitboard::BLACK_OO_PATH);
            if (m.flag() == Move::QUEEN_CASTLE)
                return to == Square::C8 && rights.has(CastlingRights::BLACK_OOO) && !(occ & Bitboard::BLACK_OOO_PATH);
        }
        return false;
    }

    if (pt == PieceType::PAWN)
    {
        if (m.is_en_passant()) return to == pos.state().ep_square && (attacks::pawn(from, Us) & to);

        if (m.is_capture())
        {
            if (!(pos.pieces(Them) & to)) return false;
            if (!(attacks::pawn(from, Us) & to)) return false;
            const bool is_promo = (to.rank() == promo_rank);
            return is_promo == m.is_promotion();
        }
        else
        {
            if (pos.is_occupied_at(to)) return false;
            if (to == from + up)
            {
                if (m.flag() == Move::DOUBLE_PUSH) return false;
                const bool is_promo = (to.rank() == promo_rank);
                return is_promo == m.is_promotion();
            }
            if (from.rank() == start_rank && to == from + up * 2)
                return m.flag() == Move::DOUBLE_PUSH && !pos.is_occupied_at(from + up);
            return false;
        }
    }

    // Non-pawns can only make quiet or capture moves (castling was already handled)
    if (m.flag() != Move::QUIET && m.flag() != Move::CAPTURE) return false;

    if (m.is_capture())
    {
        if (!(pos.pieces(Them) & to)) return false;
    }
    else if (pos.is_occupied_at(to))
        return false;

    if (pt == PieceType::KNIGHT) return attacks::knight(from) & to;
    if (pt == PieceType::BISHOP) return attacks::bishop(from, occ) & to;
    if (pt == PieceType::ROOK) return attacks::rook(from, occ) & to;
    if (pt == PieceType::QUEEN) return attacks::queen(from, occ) & to;
    if (pt == PieceType::KING) return attacks::king(from) & to;

    return false;
}

bool is_pseudo_legal(const Position& pos, Move m)
{
    return pos.side_to_move() == Color::WHITE ? is_pseudo_legal<Color::WHITE>(pos, m) : is_pseudo_legal<Color::BLACK>(pos, m);
}

template <Color Us>
bool is_legal(const Position& pos, Move m)
{
    constexpr Color Them = !Us;
    const Square ksq = pos.king_square(Us);
    const Bitboard occ = pos.occupancy();
    const Bitboard us_bb = pos.pieces(Us);

    const Bitboard candidate_sliders =
        (attacks::rook_empty(ksq) & pos.ortho_sliders(Them)) | (attacks::bishop_empty(ksq) & pos.diag_sliders(Them));
    const auto [slider_checkers, pinned] = compute_slider_checkers_and_pinned(ksq, occ, us_bb, candidate_sliders);
    const Bitboard checkers = (attacks::pawn(ksq, Us) & pos.pieces(Them, PieceType::PAWN)) |
                              (attacks::knight(ksq) & pos.pieces(Them, PieceType::KNIGHT)) | slider_checkers;

    return is_legal_helper<Us>(pos, m, pinned, checkers);
}

bool is_legal(const Position& pos, Move m)
{
    return pos.side_to_move() == Color::WHITE ? is_legal<Color::WHITE>(pos, m) : is_legal<Color::BLACK>(pos, m);
}

template <Color Us>
bool is_valid_and_legal(const Position& pos, Move m)
{
    if (!is_pseudo_legal<Us>(pos, m)) return false;

    return is_legal<Us>(pos, m);
}

bool is_valid_and_legal(const Position& pos, Move m)
{
    return pos.side_to_move() == Color::WHITE ? is_valid_and_legal<Color::WHITE>(pos, m)
                                              : is_valid_and_legal<Color::BLACK>(pos, m);
}

template <Color Us>
bool gives_check(const Position& pos, Move m)
{
    __ASSERT__(m.data != 0);
    constexpr Color Them = !Us;
    const Square their_ksq = pos.king_square(Them);
    const Square from = m.from();
    const Square to = m.to();
    __ASSERT__(their_ksq.raw < 64);
    __ASSERT__(from.raw < 64);
    __ASSERT__(to.raw < 64);
    const PieceType placed_pt = m.is_promotion() ? m.promotion_type() : pos.piece_type_at(from);

    Bitboard occ = (pos.occupancy() ^ from) | to;
    const Bitboard to_bb = Bitboard::from_square(to);

    // Direct check
    bool direct = false;
    if (placed_pt == PieceType::PAWN)
        direct = attacks::pawn(to, Us) & their_ksq;
    else if (placed_pt == PieceType::KNIGHT)
        direct = attacks::knight(to) & their_ksq;
    else if (placed_pt == PieceType::BISHOP)
        direct = is_attacked_by_slider(their_ksq, occ, to_bb, Bitboard::EMPTY);
    else if (placed_pt == PieceType::ROOK)
        direct = is_attacked_by_slider(their_ksq, occ, Bitboard::EMPTY, to_bb);
    else if (placed_pt == PieceType::QUEEN)
        direct = is_attacked_by_slider(their_ksq, occ, to_bb, to_bb);

    if (direct) return true;

    // Discovered check
    const Bitboard friendly_bq = pos.diag_sliders(Us);
    const Bitboard friendly_rq = pos.ortho_sliders(Us);

    if ((attacks::bishop_empty(their_ksq) & from) && (attacks::bishop(their_ksq, occ) & friendly_bq)) return true;

    if ((attacks::rook_empty(their_ksq) & from) && (attacks::rook(their_ksq, occ) & friendly_rq)) return true;

    // Castling check
    if (m.is_castle())
    {
        const auto [rfrom, rto] = (m.flag() == Move::KING_CASTLE)
                                      ? std::pair {Square::H1.relative_to(Us), Square::F1.relative_to(Us)}
                                      : std::pair {Square::A1.relative_to(Us), Square::D1.relative_to(Us)};
        occ ^= Bitboard::from_square(rfrom) | Bitboard::from_square(rto);
        if (is_attacked_by_slider(their_ksq, occ, Bitboard::EMPTY, Bitboard::from_square(rto))) return true;
    }

    // En passant discovered check
    if (m.is_en_passant())
    {
        const Square cap_sq = to - pawn_push(Us);
        occ ^= Bitboard::from_square(cap_sq);
        if ((attacks::rook_empty(their_ksq) & cap_sq) && (attacks::rook(their_ksq, occ) & friendly_rq)) return true;
        if ((attacks::bishop_empty(their_ksq) & cap_sq) && (attacks::bishop(their_ksq, occ) & friendly_bq)) return true;
    }

    return false;
}

bool gives_check(const Position& pos, Move m)
{
    return pos.side_to_move() == Color::WHITE ? gives_check<Color::WHITE>(pos, m) : gives_check<Color::BLACK>(pos, m);
}

template <Color Us>
void filter_legal_moves(const Position& pos, MoveList& list)
{
    constexpr Color Them = !Us;
    const Square ksq = pos.king_square(Us);
    __ASSERT__(ksq.raw < 64);
    const Bitboard occ = pos.occupancy();
    const Bitboard us_bb = pos.pieces(Us);

    const Bitboard their_pawns = pos.pieces(Them, PieceType::PAWN);
    const Bitboard their_knights = pos.pieces(Them, PieceType::KNIGHT);
    const Bitboard their_bq = pos.diag_sliders(Them);
    const Bitboard their_rq = pos.ortho_sliders(Them);
    const Bitboard their_king = pos.pieces(Them, PieceType::KING);

    const Bitboard candidate_bq = attacks::bishop_empty(ksq) & their_bq;
    const Bitboard candidate_rq = attacks::rook_empty(ksq) & their_rq;

    const auto [slider_checkers, pinned] = compute_slider_checkers_and_pinned(ksq, occ, us_bb, candidate_rq | candidate_bq);
    const Bitboard checkers = (attacks::pawn(ksq, Us) & their_pawns) | (attacks::knight(ksq) & their_knights) | slider_checkers;

    auto is_attacked = [&](Square sq, Bitboard o) -> bool {
        return is_square_attacked_raw(sq, Us, their_pawns, their_knights, their_bq, their_rq, their_king, o);
    };

    const usize king_start = list.get_king_start();
    const usize len = list.size();
    __ASSERT__(king_start <= len);
    __ASSERT__(len <= MAX_MOVES);
    const Bitboard occ_without_king = occ ^ ksq;

    // Double check (only non-castling king moves can be legal)
    if (checkers.more_than_one())
    {
        usize write = 0;
        for (usize read = king_start; read < len; ++read)
        {
            const Move m = list[read];
            if (!m.is_castle() && !is_attacked(m.to(), occ_without_king)) list[write++] = m;
        }
        list.set_size(write);
        return;
    }

    // Single check
    if (checkers)
    {
        const Square checker_sq = checkers.lsb();
        const Bitboard check_mask = squares_between(ksq, checker_sq) | checker_sq;

        usize write = 0;
        // Non-king moves
        for (usize read = 0; read < king_start; ++read)
        {
            const Move m = list[read];
            const Square from = m.from();
            const Square to = m.to();

            const bool legal = m.is_en_passant() ? is_ep_legal(ksq, from, to, Us, occ, candidate_bq, candidate_rq, checkers)
                                                 : ((check_mask & to) && is_pinned_move_legal(ksq, from, to, pinned));

            if (legal) list[write++] = m;
        }

        // King moves
        for (usize read = king_start; read < len; ++read)
        {
            const Move m = list[read];
            if (!m.is_castle() && !is_attacked(m.to(), occ_without_king)) list[write++] = m;
        }

        list.set_size(write);
        return;
    }

    // Not in check
    const Square ep = pos.state().ep_square;
    const bool has_ep = (ep != Square::NONE) && (attacks::pawn(ep, Them) & pos.pieces(Us, PieceType::PAWN));
    usize write = 0;

    if (!pinned && !has_ep)
    {
        // All non-king moves are legal
        write = king_start;
    }
    else if (!has_ep)
    {
        // Filter only pinned piece moves
        for (usize read = 0; read < king_start; ++read)
        {
            const Move m = list[read];
            if (is_pinned_move_legal(ksq, m.from(), m.to(), pinned)) list[write++] = m;
        }
    }
    else
    {
        // Filter pinned pieces and en passant moves
        for (usize read = 0; read < king_start; ++read)
        {
            const Move m = list[read];
            const Square from = m.from();
            const Square to = m.to();

            const bool legal = m.is_en_passant()
                                   ? is_ep_legal(ksq, from, to, Us, occ, candidate_bq, candidate_rq, Bitboard::EMPTY)
                                   : is_pinned_move_legal(ksq, from, to, pinned);

            if (legal) list[write++] = m;
        }
    }

    // King moves
    for (usize read = king_start; read < len; ++read)
    {
        const Move m = list[read];
        const Square to = m.to();

        if (m.is_castle())
        {
            const auto [sq1, sq2] = castle_walk_squares<Us>(m.flag());
            if (!is_attacked(sq1, occ) && !is_attacked(sq2, occ)) list[write++] = m;
        }
        else if (!is_attacked(to, occ_without_king))
        {
            list[write++] = m;
        }
    }
    list.set_size(write);
}

void filter_legal_moves(const Position& pos, MoveList& list)
{
    if (pos.side_to_move() == Color::WHITE)
        filter_legal_moves<Color::WHITE>(pos, list);
    else
        filter_legal_moves<Color::BLACK>(pos, list);
}

template <Color Us, GenType GT>
void generate_legal_moves(const Position& pos, MoveList& list)
{
    generate_moves<Us, GT>(pos, list);
    filter_legal_moves<Us>(pos, list);
}

void generate_legal_moves(const Position& pos, MoveList& list, GenType gt)
{
    generate_moves(pos, list, gt);
    filter_legal_moves(pos, list);
}

template bool is_square_attacked<Color::WHITE>(const Position&, Square, Bitboard);
template bool is_square_attacked<Color::BLACK>(const Position&, Square, Bitboard);

template Bitboard all_attacks<Color::WHITE>(const Position&);
template Bitboard all_attacks<Color::BLACK>(const Position&);

template void generate_moves<Color::WHITE, GenType::Captures>(const Position&, MoveList&);
template void generate_moves<Color::WHITE, GenType::Quiets>(const Position&, MoveList&);
template void generate_moves<Color::WHITE, GenType::All>(const Position&, MoveList&);
template void generate_moves<Color::BLACK, GenType::Captures>(const Position&, MoveList&);
template void generate_moves<Color::BLACK, GenType::Quiets>(const Position&, MoveList&);
template void generate_moves<Color::BLACK, GenType::All>(const Position&, MoveList&);

template void filter_legal_moves<Color::WHITE>(const Position&, MoveList&);
template void filter_legal_moves<Color::BLACK>(const Position&, MoveList&);

template void generate_legal_moves<Color::WHITE, GenType::Captures>(const Position&, MoveList&);
template void generate_legal_moves<Color::WHITE, GenType::Quiets>(const Position&, MoveList&);
template void generate_legal_moves<Color::WHITE, GenType::All>(const Position&, MoveList&);
template void generate_legal_moves<Color::BLACK, GenType::Captures>(const Position&, MoveList&);
template void generate_legal_moves<Color::BLACK, GenType::Quiets>(const Position&, MoveList&);
template void generate_legal_moves<Color::BLACK, GenType::All>(const Position&, MoveList&);

template bool is_pseudo_legal<Color::WHITE>(const Position&, Move);
template bool is_pseudo_legal<Color::BLACK>(const Position&, Move);

template bool is_legal<Color::WHITE>(const Position&, Move);
template bool is_legal<Color::BLACK>(const Position&, Move);

template bool is_valid_and_legal<Color::WHITE>(const Position&, Move);
template bool is_valid_and_legal<Color::BLACK>(const Position&, Move);

template bool gives_check<Color::WHITE>(const Position&, Move);
template bool gives_check<Color::BLACK>(const Position&, Move);
