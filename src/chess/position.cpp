#include "position.hpp"
#include "defines.hpp"
#include "masks.hpp"
#include "movegen.hpp"
#include "zobrist.hpp"

#include <print>
#include <utility>

namespace
{

[[nodiscard]] constexpr std::string_view next_token(std::string_view& sv)
{
    const auto start = sv.find_first_not_of(" \t\r\n");
    if (start == std::string_view::npos)
    {
        sv = {};
        return {};
    }
    sv.remove_prefix(start);
    const auto end = sv.find_first_of(" \t\r\n");
    const auto token = sv.substr(0, end);
    sv.remove_prefix(end == std::string_view::npos ? sv.size() : end);
    return token;
}

[[nodiscard]] constexpr std::optional<Piece> piece_from_char(char ch)
{
    switch (ch)
    {
        case 'P': return Piece::WHITE_PAWN;
        case 'N': return Piece::WHITE_KNIGHT;
        case 'B': return Piece::WHITE_BISHOP;
        case 'R': return Piece::WHITE_ROOK;
        case 'Q': return Piece::WHITE_QUEEN;
        case 'K': return Piece::WHITE_KING;
        case 'p': return Piece::BLACK_PAWN;
        case 'n': return Piece::BLACK_KNIGHT;
        case 'b': return Piece::BLACK_BISHOP;
        case 'r': return Piece::BLACK_ROOK;
        case 'q': return Piece::BLACK_QUEEN;
        case 'k': return Piece::BLACK_KING;
        default: return std::nullopt;
    }
}

} // namespace

Position::Position()
{
    m_board.fill(Piece::NONE);
}

Position::Position(const Position& other) noexcept
    : m_board(other.m_board), m_type_bb(other.m_type_bb), m_color_bb(other.m_color_bb), m_side_to_move(other.m_side_to_move),
      m_game_ply(other.m_game_ply), m_root_fullmove(other.m_root_fullmove), m_root_side(other.m_root_side)
{
    const usize count = std::min<usize>(other.m_game_ply + 1, other.m_state_history.size());
    std::copy_n(other.m_state_history.begin(), count, m_state_history.begin());
    std::copy_n(other.m_hash_history.begin(), count, m_hash_history.begin());
}

Position& Position::operator=(const Position& other) noexcept
{
    if (this != &other)
    {
        m_board = other.m_board;
        m_type_bb = other.m_type_bb;
        m_color_bb = other.m_color_bb;
        m_side_to_move = other.m_side_to_move;
        m_game_ply = other.m_game_ply;
        m_root_fullmove = other.m_root_fullmove;
        m_root_side = other.m_root_side;

        const usize count = std::min<usize>(other.m_game_ply + 1, other.m_state_history.size());
        std::copy_n(other.m_state_history.begin(), count, m_state_history.begin());
        std::copy_n(other.m_hash_history.begin(), count, m_hash_history.begin());
    }
    return *this;
}

constexpr PieceTypeArray<Score> SEE_VALUES {
    100,  // PAWN
    375,  // KNIGHT
    400,  // BISHOP
    650,  // ROOK
    1220, // QUEEN
    0     // KING
};

bool Position::see_ge(Move mv, i32 threshold) const
{
    if (mv.is_castle()) return threshold <= 0;

    const Square from = mv.from();
    const Square to = mv.to();
    const Color side = m_side_to_move;

    PieceType attacker_type = piece_type_at(from);
    i32 captured_value =
        mv.is_en_passant() ? SEE_VALUES[PieceType::PAWN] : (is_occupied_at(to) ? SEE_VALUES[piece_type_at(to)] : 0);

    if (mv.is_promotion())
    {
        const PieceType promo_type = mv.promotion_type();
        captured_value += SEE_VALUES[promo_type] - SEE_VALUES[PieceType::PAWN];
        attacker_type = promo_type;
    }

    i32 balance = captured_value - threshold;
    if (balance < 0) return false;

    balance -= SEE_VALUES[attacker_type];
    if (balance >= 0) return true;

    Bitboard occ = occupancy() ^ from;
    if (mv.is_en_passant()) occ ^= to - pawn_push(side);

    if (!is_square_attacked(*this, to, !side, occ)) return true;

    Bitboard attackers = attackers_to(*this, to, occ);
    Color next_stm = !side;

    while (true)
    {
        attackers &= occ;
        const Bitboard stm_attackers = attackers & pieces(next_stm);
        if (!stm_attackers) break;

        Bitboard from_bb = Bitboard::EMPTY;
        const PieceType pt = least_valuable_attacker(*this, stm_attackers, from_bb);

        if (pt == PieceType::KING)
        {
            if (!(attackers & pieces(!next_stm))) next_stm = !next_stm;
            break;
        }

        occ ^= from_bb;

        if (pt == PieceType::PAWN || pt == PieceType::BISHOP || pt == PieceType::QUEEN)
            attackers |= diag_slider_attackers_to(*this, to, occ);
        if (pt == PieceType::ROOK || pt == PieceType::QUEEN) attackers |= ortho_slider_attackers_to(*this, to, occ);

        next_stm = !next_stm;
        balance = -balance - 1 - SEE_VALUES[pt];

        if (balance >= 0) break;
    }

    return next_stm != side;
}

bool Position::is_in_check() const
{
    const Square ksq = king_square(m_side_to_move);
    return is_square_attacked(*this, ksq, !m_side_to_move, occupancy());
}

bool Position::has_legal_move() const
{
    MoveList list;
    generate_legal_moves(*this, list, GenType::All);
    return !list.empty();
}

void Position::put_piece(Piece p, Square sq)
{
    __ASSERT__(p.raw < 12);
    __ASSERT__(sq.raw < 64);
    m_board[sq] = p;
    m_type_bb[p.piece_type()] |= sq;
    m_color_bb[p.color()] |= sq;
}

void Position::remove_piece(Piece p, Square sq)
{
    __ASSERT__(p.raw < 12);
    __ASSERT__(sq.raw < 64);
    m_board[sq] = Piece::NONE;
    m_type_bb[p.piece_type()] ^= sq;
    m_color_bb[p.color()] ^= sq;
}

void Position::move_piece(Piece p, Square from, Square to)
{
    __ASSERT__(p.raw < 12);
    __ASSERT__(from.raw < 64);
    __ASSERT__(to.raw < 64);
    m_board[from] = Piece::NONE;
    m_board[to] = p;
    const Bitboard bb = from ^ to;
    m_type_bb[p.piece_type()] ^= bb;
    m_color_bb[p.color()] ^= bb;
}

void Position::make_move(Move m)
{
    __ASSERT__(m_game_ply < 511);
    __ASSERT__(m.data != 0);

    const StateInfo& prev = m_state_history[m_game_ply];
    m_game_ply += 1;
    StateInfo& next = m_state_history[m_game_ply];

    const Square from = m.from();
    const Square to = m.to();
    __ASSERT__(from.raw < 64);
    __ASSERT__(to.raw < 64);

    const Piece moved = m_board[from];
    __ASSERT__(moved.raw < 12);
    const PieceType pt = moved.piece_type();
    const Color us = m_side_to_move;
    const Color them = !us;

    next.ep_square = Square::NONE;
    next.captured_piece = Piece::NONE;
    next.last_move = m;
    next.moved_piece = moved;
    const CastlingRights new_cr = prev.castling_rights & castling_mask(from) & castling_mask(to);
    next.castling_rights = new_cr;
    next.halfmove_clock = (pt == PieceType::PAWN || m.is_capture()) ? 0 : static_cast<u8>(prev.halfmove_clock + 1);

    u64 k = m_hash_history[m_game_ply - 1] ^ zobrist::side_key();
    k ^= zobrist::piece_key(moved, from);

    if (prev.ep_square != Square::NONE) k ^= zobrist::ep_key(prev.ep_square);

    if (prev.castling_rights != new_cr) k ^= zobrist::castling_key(prev.castling_rights) ^ zobrist::castling_key(new_cr);

    const u16 flag = m.flag();

    if (flag == Move::QUIET)
    {
        move_piece(moved, from, to);
        k ^= zobrist::piece_key(moved, to);
    }
    else if (flag == Move::CAPTURE)
    {
        const Piece captured = m_board[to];
        __ASSERT__(captured.raw < 12);
        next.captured_piece = captured;

        m_board[from] = Piece::NONE;
        m_board[to] = moved;

        const Bitboard from_to = from ^ to;
        m_type_bb[pt] ^= from_to;
        m_color_bb[us] ^= from_to;

        m_type_bb[captured.piece_type()] ^= to;
        m_color_bb[them] ^= to;

        k ^= zobrist::piece_key(captured, to) ^ zobrist::piece_key(moved, to);
    }
    else if (m.is_promotion())
    {
        if (m.is_capture())
        {
            const Piece captured = m_board[to];
            __ASSERT__(captured.raw < 12);
            next.captured_piece = captured;
            remove_piece(captured, to);
            k ^= zobrist::piece_key(captured, to);
        }
        remove_piece(moved, from);
        const Piece promo = Piece::make(us, m.promotion_type());
        put_piece(promo, to);
        k ^= zobrist::piece_key(promo, to);
    }
    else if (flag == Move::DOUBLE_PUSH)
    {
        move_piece(moved, from, to);
        const Square ep_sq = Square::midpoint(from, to);
        next.ep_square = ep_sq;
        k ^= zobrist::piece_key(moved, to) ^ zobrist::ep_key(ep_sq);
    }
    else if (flag == Move::EN_PASSANT)
    {
        const Square cap_sq = to - pawn_push(us);
        __ASSERT__(cap_sq.raw < 64);
        const Piece captured = m_board[cap_sq];
        __ASSERT__(captured.raw < 12);
        next.captured_piece = captured;
        remove_piece(captured, cap_sq);
        move_piece(moved, from, to);
        k ^= zobrist::piece_key(captured, cap_sq) ^ zobrist::piece_key(moved, to);
    }
    else if (flag == Move::KING_CASTLE)
    {
        move_piece(moved, from, to);
        k ^= zobrist::piece_key(moved, to);
        const Piece rook = Piece::make(us, PieceType::ROOK);
        const Square r_from = Square::H1.relative_to(us);
        const Square r_to = Square::F1.relative_to(us);
        move_piece(rook, r_from, r_to);
        k ^= zobrist::piece_key(rook, r_from) ^ zobrist::piece_key(rook, r_to);
    }
    else if (flag == Move::QUEEN_CASTLE)
    {
        move_piece(moved, from, to);
        k ^= zobrist::piece_key(moved, to);
        const Piece rook = Piece::make(us, PieceType::ROOK);
        const Square r_from = Square::A1.relative_to(us);
        const Square r_to = Square::D1.relative_to(us);
        move_piece(rook, r_from, r_to);
        k ^= zobrist::piece_key(rook, r_from) ^ zobrist::piece_key(rook, r_to);
    }
    else
    {
        __ASSERT__(false);
        std::unreachable();
    }

    m_side_to_move = them;
    m_hash_history[m_game_ply] = k;
}

void Position::unmake_move(Move m)
{
    __ASSERT__(m_game_ply > 0);
    __ASSERT__(m.data != 0);

    const Square from = m.from();
    const Square to = m.to();
    __ASSERT__(from.raw < 64);
    __ASSERT__(to.raw < 64);

    const Piece moved = m_board[to];
    __ASSERT__(moved.raw < 12);
    const Piece captured = m_state_history[m_game_ply].captured_piece;

    m_side_to_move = !m_side_to_move;
    m_game_ply -= 1;
    const Color us = m_side_to_move;
    const Color them = !us;

    const u16 flag = m.flag();

    if (flag == Move::QUIET || flag == Move::DOUBLE_PUSH)
    {
        move_piece(moved, to, from);
    }
    else if (flag == Move::CAPTURE)
    {
        __ASSERT__(captured.raw < 12);
        m_board[to] = captured;
        m_board[from] = moved;

        const Bitboard from_to = from ^ to;
        m_type_bb[moved.piece_type()] ^= from_to;
        m_color_bb[us] ^= from_to;

        m_type_bb[captured.piece_type()] ^= to;
        m_color_bb[them] ^= to;
    }
    else if (m.is_promotion())
    {
        remove_piece(moved, to);
        put_piece(Piece::make(us, PieceType::PAWN), from);
        if (m.is_capture())
        {
            __ASSERT__(captured.raw < 12);
            put_piece(captured, to);
        }
    }
    else if (flag == Move::EN_PASSANT)
    {
        __ASSERT__(captured.raw < 12);
        move_piece(moved, to, from);
        const Square cap_sq = to - pawn_push(us);
        __ASSERT__(cap_sq.raw < 64);
        put_piece(captured, cap_sq);
    }
    else if (flag == Move::KING_CASTLE)
    {
        move_piece(moved, to, from);
        const Piece rook = Piece::make(us, PieceType::ROOK);
        move_piece(rook, Square::F1.relative_to(us), Square::H1.relative_to(us));
    }
    else if (flag == Move::QUEEN_CASTLE)
    {
        move_piece(moved, to, from);
        const Piece rook = Piece::make(us, PieceType::ROOK);
        move_piece(rook, Square::D1.relative_to(us), Square::A1.relative_to(us));
    }
    else
    {
        __ASSERT__(false);
        std::unreachable();
    }
}

void Position::make_null_move()
{
    __ASSERT__(m_game_ply < 511);

    const StateInfo& prev = m_state_history[m_game_ply];
    m_game_ply += 1;
    StateInfo& next = m_state_history[m_game_ply];

    next.castling_rights = prev.castling_rights;
    next.ep_square = Square::NONE;
    next.captured_piece = Piece::NONE;
    next.halfmove_clock = 0;
    next.last_move = Move::NONE;
    next.moved_piece = Piece::NONE;

    u64 k = m_hash_history[m_game_ply - 1] ^ zobrist::side_key();
    if (prev.ep_square != Square::NONE) k ^= zobrist::ep_key(prev.ep_square);

    m_side_to_move = !m_side_to_move;
    m_hash_history[m_game_ply] = k;
}

void Position::unmake_null_move()
{
    __ASSERT__(m_game_ply > 0);

    m_side_to_move = !m_side_to_move;
    m_game_ply -= 1;
}

Position Position::startpos()
{
    return from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").value();
}

std::expected<Position, std::string> Position::from_fen(std::string_view fen)
{
    Position pos;

    std::string_view remaining = fen;
    const std::string_view layout = next_token(remaining);
    const std::string_view active = next_token(remaining);
    const std::string_view castling = next_token(remaining);
    const std::string_view ep = next_token(remaining);
    const std::string_view halfmove = next_token(remaining);
    const std::string_view fullmove = next_token(remaining);

    if (layout.empty() || active.empty() || castling.empty() || ep.empty())
        return std::unexpected("FEN string is incomplete: expected at least 4 fields.");

    // Rank 8 down to Rank 1, File A up to File H
    Rank rank = Rank::R8;
    u8 file_idx = 0;

    for (char ch : layout)
    {
        if (ch == '/')
        {
            if (file_idx != 8)
                return std::unexpected(std::format("Rank {} has {} squares instead of 8.", rank.raw + 1, file_idx));
            if (rank == Rank::R1) return std::unexpected("Too many ranks provided in FEN layout.");
            rank = Rank(rank.raw - 1);
            file_idx = 0;
        }
        else if (ch >= '1' && ch <= '8')
        {
            file_idx += static_cast<u8>(ch - '0');
            if (file_idx > 8) return std::unexpected(std::format("Too many squares on rank {}.", rank.raw + 1));
        }
        else
        {
            if (file_idx >= 8) return std::unexpected(std::format("Too many squares on rank {}.", rank.raw + 1));

            const auto piece = piece_from_char(ch);
            if (!piece) return std::unexpected(std::format("Invalid piece character '{}' in FEN layout.", ch));

            pos.put_piece(*piece, Square::make(File(file_idx), rank));
            file_idx++;
        }
    }

    if (rank != Rank::R1 || file_idx != 8) return std::unexpected("Incomplete FEN board layout: expected 8 ranks of 8 squares.");

    // Active side
    if (active == "w")
        pos.m_side_to_move = Color::WHITE;
    else if (active == "b")
        pos.m_side_to_move = Color::BLACK;
    else
        return std::unexpected(std::format("Active color must be 'w' or 'b', got '{}'.", active));

    // Castling rights
    CastlingRights rights = CastlingRights::NONE;
    if (castling != "-")
    {
        for (char c : castling)
        {
            switch (c)
            {
                case 'K': rights |= CastlingRights::WHITE_OO; break;
                case 'Q': rights |= CastlingRights::WHITE_OOO; break;
                case 'k': rights |= CastlingRights::BLACK_OO; break;
                case 'q': rights |= CastlingRights::BLACK_OOO; break;
                default: return std::unexpected(std::format("Invalid castling character '{}'.", c));
            }
        }
    }
    pos.m_state_history[0].castling_rights = rights;

    // En passant square
    if (ep == "-")
    {
        pos.m_state_history[0].ep_square = Square::NONE;
    }
    else
    {
        if (ep.size() != 2) return std::unexpected(std::format("Invalid en passant square '{}': expected 2 characters.", ep));

        const char f = ep[0];
        const char r = ep[1];
        if (f < 'a' || f > 'h' || r < '1' || r > '8')
            return std::unexpected(std::format("Invalid en passant coordinates '{}'.", ep));

        const File ep_file {static_cast<u8>(f - 'a')};
        const Rank ep_rank {static_cast<u8>(r - '1')};
        pos.m_state_history[0].ep_square = Square::make(ep_file, ep_rank);
    }

    // Halfmove clock
    if (!halfmove.empty())
    {
        u8 clock_val = 0;
        auto [ptr, ec] = std::from_chars(halfmove.data(), halfmove.data() + halfmove.size(), clock_val);
        if (ec != std::errc {} || ptr != halfmove.data() + halfmove.size())
            return std::unexpected(std::format("Invalid halfmove clock '{}'.", halfmove));

        pos.m_state_history[0].halfmove_clock = clock_val;
    }

    // Fullmove counter
    u32 move_num = 1;
    if (!fullmove.empty())
    {
        auto [ptr, ec] = std::from_chars(fullmove.data(), fullmove.data() + fullmove.size(), move_num);
        if (ec != std::errc {} || ptr != fullmove.data() + fullmove.size() || move_num == 0)
            return std::unexpected(std::format("Invalid fullmove number '{}'.", fullmove));
    }

    pos.m_root_fullmove = move_num;
    pos.m_root_side = pos.m_side_to_move;
    pos.m_game_ply = 0;

    pos.m_hash_history[0] = zobrist::compute_hash(pos);

    return pos;
}

Position Position::from_raw_bin(const RawBinEntry& raw)
{
    Position pos;
    Bitboard occ(raw.occ);
    usize idx = 0;

    while (occ)
    {
        const Square sq = occ.pop_lsb();
        const u8 byte = raw.pieces[idx >> 1];
        const u8 code = (idx & 1) ? (byte >> 4) : (byte & 0x0F);
        pos.put_piece(Piece(code), sq);
        ++idx;
    }

    pos.m_side_to_move = Color(raw.stm);
    return pos;
}

void Position::display(bool white_perspective) const
{
    std::string out;
    out.reserve(512);

    out.append("  +-----------------+\n");

    static constexpr std::array<Rank, 8> RANKS_WHITE = {Rank::R8, Rank::R7, Rank::R6, Rank::R5,
                                                        Rank::R4, Rank::R3, Rank::R2, Rank::R1};
    static constexpr std::array<Rank, 8> RANKS_BLACK = {Rank::R1, Rank::R2, Rank::R3, Rank::R4,
                                                        Rank::R5, Rank::R6, Rank::R7, Rank::R8};

    static constexpr std::array<File, 8> FILES_WHITE = {File::A, File::B, File::C, File::D, File::E, File::F, File::G, File::H};
    static constexpr std::array<File, 8> FILES_BLACK = {File::H, File::G, File::F, File::E, File::D, File::C, File::B, File::A};

    const auto& ranks = white_perspective ? RANKS_WHITE : RANKS_BLACK;
    const auto& files = white_perspective ? FILES_WHITE : FILES_BLACK;

    for (Rank rank : ranks)
    {
        std::format_to(std::back_inserter(out), "{} | ", rank.raw + 1);

        for (File file : files)
        {
            const Square sq = Square::make(file, rank);
            out.push_back(piece_at(sq).as_char());
            out.push_back(' ');
        }

        out.append("|\n");
    }

    out.append("  +-----------------+\n");
    out.append(white_perspective ? "    a b c d e f g h\n" : "    h g f e d c b a\n");

    std::print("{}", out);
}
