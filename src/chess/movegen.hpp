#pragma once

#include "defines.hpp"
#include "movelist.hpp"
#include "position.hpp"

enum class GenType : u8
{
    Captures = 0,
    Quiets = 1,
    All = 2,
};

// - Attack queries -

template <Color Attacker>
[[nodiscard]] bool is_square_attacked(const Position& pos, Square sq, Bitboard occ);
[[nodiscard]] bool is_square_attacked(const Position& pos, Square sq, Color attacker_color, Bitboard occ);

template <Color Side>
[[nodiscard]] Bitboard all_attacks(const Position& pos);
[[nodiscard]] Bitboard all_attacks(const Position& pos, Color attacker_color);

[[nodiscard]] Bitboard attackers_to(const Position& pos, Square sq, Bitboard occ);
[[nodiscard]] Bitboard slider_attackers_to(const Position& pos, Square sq, Bitboard occ);
[[nodiscard]] Bitboard diag_slider_attackers_to(const Position& pos, Square sq, Bitboard occ);
[[nodiscard]] Bitboard ortho_slider_attackers_to(const Position& pos, Square sq, Bitboard occ);

[[nodiscard]] PieceType least_valuable_attacker(const Position& pos, Bitboard attackers, Bitboard& from_bb);

// - Move generation and filtering -

template <Color Us, GenType GT = GenType::All>
void generate_moves(const Position& pos, MoveList& list);
void generate_moves(const Position& pos, MoveList& list, GenType gt = GenType::All);

template <Color Us>
void filter_legal_moves(const Position& pos, MoveList& list);
void filter_legal_moves(const Position& pos, MoveList& list);

template <Color Us, GenType GT = GenType::All>
void generate_legal_moves(const Position& pos, MoveList& list);
void generate_legal_moves(const Position& pos, MoveList& list, GenType gt = GenType::All);

// - Move legality and properties -

template <Color Us>
[[nodiscard]] bool is_pseudo_legal(const Position& pos, Move m);
[[nodiscard]] bool is_pseudo_legal(const Position& pos, Move m);

template <Color Us>
[[nodiscard]] bool is_legal(const Position& pos, Move m);
[[nodiscard]] bool is_legal(const Position& pos, Move m);

template <Color Us>
[[nodiscard]] bool is_valid_and_legal(const Position& pos, Move m);
[[nodiscard]] bool is_valid_and_legal(const Position& pos, Move m);

template <Color Us>
[[nodiscard]] bool gives_check(const Position& pos, Move m);
[[nodiscard]] bool gives_check(const Position& pos, Move m);