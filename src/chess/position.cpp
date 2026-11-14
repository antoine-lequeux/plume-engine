#include "position.hpp"
#include "defines.hpp"

#include <print>

namespace
{

[[nodiscard]] constexpr std::string_view next_token(std::string_view& sv) noexcept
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

[[nodiscard]] constexpr std::optional<Piece> piece_from_char(char ch) noexcept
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

void Position::put_piece(Piece p, Square sq)
{
    m_board[sq] = p;
    m_type_bb[p.piece_type()] |= sq;
    m_color_bb[p.color()] |= sq;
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
                return std::unexpected(std::format("Rank {} has {} squares instead of 8.", rank.as_u8() + 1, file_idx));
            if (rank == Rank::R1) return std::unexpected("Too many ranks provided in FEN layout.");
            rank = Rank(static_cast<u8>(rank.as_u8() - 1));
            file_idx = 0;
        }
        else if (ch >= '1' && ch <= '8')
        {
            file_idx += static_cast<u8>(ch - '0');
            if (file_idx > 8) return std::unexpected(std::format("Too many squares on rank {}.", rank.as_u8() + 1));
        }
        else
        {
            if (file_idx >= 8) return std::unexpected(std::format("Too many squares on rank {}.", rank.as_u8() + 1));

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
        std::format_to(std::back_inserter(out), "{} | ", rank.as_u8() + 1);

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
