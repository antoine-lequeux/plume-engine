#pragma once

#include "defines.hpp"

#include <expected>

struct [[gnu::packed]] RawBinEntry // Packed to 28 bytes
{
    u64 occ;
    u8 pieces[16];
    i16 score; // Centipawn score from white's pov
    u8 wdl;    // 0 = black win, 1 = draw, 2 = white win
    u8 stm;    // 0 = white, 1 = black
};
static_assert(sizeof(RawBinEntry) == 28);

struct StateInfo
{
    CastlingRights castling_rights = CastlingRights::NONE;
    Square ep_square = Square::NONE;
    Piece captured_piece = Piece::NONE;
    u8 halfmove_clock = 0;
    Move last_move = Move::NONE;
    Piece moved_piece = Piece::NONE;
};

class Position
{
public:

    [[nodiscard]] static std::expected<Position, std::string> from_fen(std::string_view fen);
    [[nodiscard]] static Position startpos();
    [[nodiscard]] static Position from_raw_bin(const RawBinEntry& raw);

    [[nodiscard]] Bitboard pieces(PieceType pt) const { return m_type_bb[pt]; }
    [[nodiscard]] Bitboard pieces(Color c) const { return m_color_bb[c]; }
    [[nodiscard]] Bitboard pieces(Color c, PieceType pt) const { return m_type_bb[pt] & m_color_bb[c]; }
    [[nodiscard]] Bitboard occupancy() const { return m_color_bb[Color::WHITE] | m_color_bb[Color::BLACK]; }

    [[nodiscard]] Bitboard diag_sliders(Color c) const { return pieces(c, PieceType::BISHOP) | pieces(c, PieceType::QUEEN); }
    [[nodiscard]] Bitboard ortho_sliders(Color c) const { return pieces(c, PieceType::ROOK) | pieces(c, PieceType::QUEEN); }
    [[nodiscard]] Bitboard diag_sliders() const { return pieces(PieceType::BISHOP) | pieces(PieceType::QUEEN); }
    [[nodiscard]] Bitboard ortho_sliders() const { return pieces(PieceType::ROOK) | pieces(PieceType::QUEEN); }

    [[nodiscard]] Piece piece_at(Square sq) const { return m_board[sq]; }
    [[nodiscard]] PieceType piece_type_at(Square sq) const { return m_board[sq].piece_type(); }
    [[nodiscard]] Color color_at(Square sq) const { return m_board[sq].color(); }

    [[nodiscard]] bool is_empty_at(Square sq) const { return m_board[sq] == Piece::NONE; }
    [[nodiscard]] bool is_occupied_at(Square sq) const { return m_board[sq] != Piece::NONE; }

    [[nodiscard]] Color side_to_move() const { return m_side_to_move; }
    [[nodiscard]] Square king_square(Color c) const { return pieces(c, PieceType::KING).lsb(); }

    [[nodiscard]] u16 game_ply() const { return m_game_ply; }
    [[nodiscard]] u32 fullmove_number() const
    {
        const u32 offset = m_root_side == Color::BLACK ? 1 : 0;
        return m_root_fullmove + (m_game_ply + offset) / 2;
    }

    [[nodiscard]] bool see_ge(Move mv, i32 threshold) const;

    [[nodiscard]] const StateInfo& state() const
    {
        __ASSERT__(m_game_ply < 512);
        return m_state_history[m_game_ply];
    }
    [[nodiscard]] const StateInfo& state_at(usize ply) const
    {
        __ASSERT__(ply < 512);
        return m_state_history[ply];
    }
    [[nodiscard]] u64 hash() const
    {
        __ASSERT__(m_game_ply < 512);
        return m_hash_history[m_game_ply];
    }
    [[nodiscard]] u64 hash_at(usize ply) const
    {
        __ASSERT__(ply < 512);
        return m_hash_history[ply];
    }

    [[nodiscard]] bool is_in_check() const;
    [[nodiscard]] bool has_non_pawn_material(Color c) const
    {
        return static_cast<bool>(pieces(c) & ~(pieces(PieceType::PAWN) | pieces(PieceType::KING)));
    }

    [[nodiscard]] bool is_insufficient_material() const
    {
        if (pieces(PieceType::PAWN) | pieces(PieceType::ROOK) | pieces(PieceType::QUEEN)) return false;

        const Bitboard knights = pieces(PieceType::KNIGHT);
        const Bitboard bishops = pieces(PieceType::BISHOP);
        if (!(knights | bishops).more_than_one()) return true;

        constexpr Bitboard DARK_SQUARES {0xAA55AA55AA55AA55ULL};
        if (!knights) return !(bishops & DARK_SQUARES) || !(bishops & ~DARK_SQUARES);

        return false;
    }

    [[nodiscard]] bool has_legal_move() const;

    [[nodiscard]] bool is_draw() const
    {
        const u16 hmc = state().halfmove_clock;
        // Checkmate on the 100th quiet halfmove is still a valid checkmate
        if (hmc >= 100) return !is_in_check() || has_legal_move();
        if (is_insufficient_material()) return true;
        if (hmc < 4) return false;

        const u64 curr_hash = hash();
        const u16 limit = std::min(hmc, m_game_ply);

        u16 step = 4;
        while (step <= limit)
        {
            const u16 idx = m_game_ply - step;
            if (hash_at(idx) == curr_hash) return true;
            step += 2;
        }
        return false;
    }

    void make_move(Move m);
    void unmake_move(Move m);
    void make_null_move();
    void unmake_null_move();

    void display(bool white_perspective = true) const;

    Position(const Position& other) noexcept;
    Position& operator=(const Position& other) noexcept;
    Position(Position&&) noexcept = default;
    Position& operator=(Position&&) noexcept = default;

private:

    Position();

    void put_piece(Piece p, Square sq);
    void remove_piece(Piece p, Square sq);
    void move_piece(Piece p, Square from, Square to);

    // Exact piece on every square
    alignas(64) SquareArray<Piece> m_board {};

    // Bitboards
    alignas(64) PieceTypeArray<Bitboard> m_type_bb {};
    ColorArray<Bitboard> m_color_bb {};

    // Context
    Color m_side_to_move = Color::WHITE;
    u16 m_game_ply = 0;

    // Root context
    u32 m_root_fullmove = 1;
    Color m_root_side = Color::WHITE;

    // History
    std::array<StateInfo, 512> m_state_history {};
    std::array<u64, 512> m_hash_history {};
};