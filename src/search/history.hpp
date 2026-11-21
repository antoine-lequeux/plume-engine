#pragma once

#include "chess/defines.hpp"
#include "chess/position.hpp"

namespace search
{

constexpr Score HISTORY_MAX = 16384;
constexpr Score HISTORY_MAX_BONUS = 1200;
constexpr Score HISTORY_BONUS_MULT = 16;

[[nodiscard]] constexpr Score history_bonus(Ply depth)
{
    const Ply d = std::clamp<Ply>(depth, 0, 16);
    const i32 bonus = d * d * HISTORY_BONUS_MULT;
    return static_cast<Score>(std::min<i32>(bonus, HISTORY_MAX_BONUS));
}

constexpr void update_history_entry(Score& entry, Score bonus)
{
    const i32 clamped = std::clamp<i32>(bonus, -HISTORY_MAX, HISTORY_MAX);
    const i32 current = entry;
    const i32 updated = current + clamped - (current * std::abs(clamped)) / HISTORY_MAX;
    entry = static_cast<Score>(updated);
}

struct KillerTable
{
    std::array<std::array<Move, 2>, MAX_PLY> table {};

    void update(Ply ply, Move m)
    {
        __ASSERT__(ply >= 0 && ply < MAX_PLY);
        const usize u_ply = static_cast<usize>(ply);
        if (table[u_ply][0] != m)
        {
            table[u_ply][1] = table[u_ply][0];
            table[u_ply][0] = m;
        }
    }

    void clear()
    {
        for (auto& row : table) row.fill(Move::NONE);
    }

    void clear_ply(Ply ply)
    {
        __ASSERT__(ply >= 0 && ply < MAX_PLY);
        table[static_cast<usize>(ply)].fill(Move::NONE);
    }

    [[nodiscard]] Move primary(Ply ply) const
    {
        __ASSERT__(ply >= 0 && ply < MAX_PLY);
        return table[static_cast<usize>(ply)][0];
    }

    [[nodiscard]] Move secondary(Ply ply) const
    {
        __ASSERT__(ply >= 0 && ply < MAX_PLY);
        return table[static_cast<usize>(ply)][1];
    }
};

struct QuietHistory
{
    std::array<std::array<std::array<Score, 64>, 64>, 2> table {};

    [[nodiscard]] Score get(Color us, Square from, Square to) const
    {
        __ASSERT__(us.raw < 2);
        __ASSERT__(from.raw < 64);
        __ASSERT__(to.raw < 64);
        return table[us.as_index()][from.as_index()][to.as_index()];
    }

    void update(Color us, Square from, Square to, Score bonus)
    {
        __ASSERT__(us.raw < 2);
        __ASSERT__(from.raw < 64);
        __ASSERT__(to.raw < 64);
        update_history_entry(table[us.as_index()][from.as_index()][to.as_index()], bonus);
    }

    void clear()
    {
        for (auto& c : table)
            for (auto& f : c) f.fill(0);
    }
};

struct PieceToHistory
{
    std::array<std::array<Score, 64>, 12> table {};

    [[nodiscard]] Score get(Piece moved, Square to) const
    {
        __ASSERT__(moved.raw < 12);
        __ASSERT__(to.raw < 64);
        return table[moved.as_index()][to.as_index()];
    }

    void update(Piece moved, Square to, Score bonus)
    {
        __ASSERT__(moved.raw < 12);
        __ASSERT__(to.raw < 64);
        update_history_entry(table[moved.as_index()][to.as_index()], bonus);
    }

    void clear()
    {
        for (auto& row : table) row.fill(0);
    }
};

using ContinuationHistory = std::array<std::array<PieceToHistory, 64>, 12>;

struct CaptureHistory
{
    std::array<std::array<std::array<Score, 6>, 64>, 12> table {};

    [[nodiscard]] Score get(Piece moved, Square to, PieceType victim) const
    {
        __ASSERT__(moved.raw < 12);
        __ASSERT__(to.raw < 64);
        __ASSERT__(victim.raw < 6);
        return table[moved.as_index()][to.as_index()][victim.as_index()];
    }

    void update(Piece moved, Square to, PieceType victim, Score bonus)
    {
        __ASSERT__(moved.raw < 12);
        __ASSERT__(to.raw < 64);
        __ASSERT__(victim.raw < 6);
        update_history_entry(table[moved.as_index()][to.as_index()][victim.as_index()], bonus);
    }

    void clear()
    {
        for (auto& p : table)
            for (auto& s : p) s.fill(0);
    }
};

struct History
{
    KillerTable killers {};
    QuietHistory quiet {};
    ContinuationHistory cont_1 {};
    ContinuationHistory cont_2 {};
    CaptureHistory capture {};

    void clear()
    {
        killers.clear();
        quiet.clear();
        for (auto& p : cont_1)
            for (auto& s : p) s.clear();
        for (auto& p : cont_2)
            for (auto& s : p) s.clear();
        capture.clear();
    }

    void clear_killers() { killers.clear(); }

    [[nodiscard]] const PieceToHistory* get_cont_1(Move prev_move, Piece prev_piece) const
    {
        if (prev_move.is_valid() && prev_piece.raw < 12 && prev_move.to().raw < 64)
            return &cont_1[prev_piece.as_index()][prev_move.to().as_index()];
        return nullptr;
    }

    [[nodiscard]] PieceToHistory* get_cont_1(Move prev_move, Piece prev_piece)
    {
        if (prev_move.is_valid() && prev_piece.raw < 12 && prev_move.to().raw < 64)
            return &cont_1[prev_piece.as_index()][prev_move.to().as_index()];
        return nullptr;
    }

    [[nodiscard]] const PieceToHistory* get_cont_2(Move prev_move, Piece prev_piece) const
    {
        if (prev_move.is_valid() && prev_piece.raw < 12 && prev_move.to().raw < 64)
            return &cont_2[prev_piece.as_index()][prev_move.to().as_index()];
        return nullptr;
    }

    [[nodiscard]] PieceToHistory* get_cont_2(Move prev_move, Piece prev_piece)
    {
        if (prev_move.is_valid() && prev_piece.raw < 12 && prev_move.to().raw < 64)
            return &cont_2[prev_piece.as_index()][prev_move.to().as_index()];
        return nullptr;
    }

    [[nodiscard]] Score get_quiet_score(const Position& pos, Move m) const
    {
        const Color us = pos.side_to_move();
        const Square from = m.from();
        const Square to = m.to();
        const Piece moved = pos.piece_at(from);

        Score sum = quiet.get(us, from, to);

        if (pos.game_ply() >= 1)
        {
            if (const PieceToHistory* c1 = get_cont_1(pos.state().last_move, pos.state().moved_piece)) sum += c1->get(moved, to);
        }

        if (pos.game_ply() >= 2)
        {
            const StateInfo& prev2 = pos.state_at(pos.game_ply() - 1);
            if (const PieceToHistory* c2 = get_cont_2(prev2.last_move, prev2.moved_piece)) sum += c2->get(moved, to);
        }

        return sum;
    }

    void
    update_quiet_cutoff(const Position& pos, Ply ply, Move cutoff_move, const Move* quiets_tried, usize quiets_count, Score bonus)
    {
        killers.update(ply, cutoff_move);

        const Color us = pos.side_to_move();
        const Piece moved = pos.piece_at(cutoff_move.from());

        const Move prev1_move = (pos.game_ply() >= 1) ? pos.state().last_move : Move::NONE;
        const Piece prev1_piece = (pos.game_ply() >= 1) ? pos.state().moved_piece : Piece::NONE;
        PieceToHistory* c1 = get_cont_1(prev1_move, prev1_piece);

        const Move prev2_move = (pos.game_ply() >= 2) ? pos.state_at(pos.game_ply() - 1).last_move : Move::NONE;
        const Piece prev2_piece = (pos.game_ply() >= 2) ? pos.state_at(pos.game_ply() - 1).moved_piece : Piece::NONE;
        PieceToHistory* c2 = get_cont_2(prev2_move, prev2_piece);

        // Reward cutoff move
        quiet.update(us, cutoff_move.from(), cutoff_move.to(), bonus);
        if (c1) c1->update(moved, cutoff_move.to(), bonus);
        if (c2) c2->update(moved, cutoff_move.to(), bonus);

        // Penalize quiet moves that were tried and failed to cutoff
        const Score malus = static_cast<Score>(-bonus);
        for (usize i = 0; i < quiets_count; ++i)
        {
            const Move qm = quiets_tried[i];
            const Piece q_moved = pos.piece_at(qm.from());
            quiet.update(us, qm.from(), qm.to(), malus);
            if (c1) c1->update(q_moved, qm.to(), malus);
            if (c2) c2->update(q_moved, qm.to(), malus);
        }
    }

    void
    update_capture_cutoff(const Position& pos, Move cutoff_move, const Move* captures_tried, usize captures_count, Score bonus)
    {
        const Piece moved = pos.piece_at(cutoff_move.from());
        const PieceType victim = cutoff_move.is_en_passant() ? PieceType::PAWN : pos.piece_type_at(cutoff_move.to());

        // Reward cutoff capture
        capture.update(moved, cutoff_move.to(), victim, bonus);

        // Penalize captures that were tried and failed to cutoff
        const Score malus = static_cast<Score>(-bonus);
        for (usize i = 0; i < captures_count; ++i)
        {
            const Move cm = captures_tried[i];
            const Piece c_moved = pos.piece_at(cm.from());
            const PieceType c_victim = cm.is_en_passant() ? PieceType::PAWN : pos.piece_type_at(cm.to());
            capture.update(c_moved, cm.to(), c_victim, malus);
        }
    }
};

} // namespace search
