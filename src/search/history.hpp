#pragma once

#include "chess/defines.hpp"
#include "chess/position.hpp"
#include "tune.hpp"

namespace search
{

constexpr Score HISTORY_MAX = 16384;

[[nodiscard]] constexpr Score history_bonus(Ply depth)
{
    const i32 bonus = std::clamp<i32>(tune::HIST_BONUS_MUL * depth - tune::HIST_BONUS_OFF, 0, tune::HIST_BONUS_MAX);
    return static_cast<Score>(bonus);
}

[[nodiscard]] constexpr Score history_malus(Ply depth)
{
    const i32 malus = std::clamp<i32>(tune::HIST_MALUS_MUL * depth - tune::HIST_MALUS_OFF, 0, tune::HIST_MALUS_MAX);
    return static_cast<Score>(-malus);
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
    ColorArray<SquareArray<SquareArray<Score>>> table {};

    [[nodiscard]] Score get(Color us, Square from, Square to) const
    {
        __ASSERT__(us.raw < 2);
        __ASSERT__(from.raw < 64);
        __ASSERT__(to.raw < 64);
        return table[us][from][to];
    }

    void update(Color us, Square from, Square to, Score bonus)
    {
        __ASSERT__(us.raw < 2);
        __ASSERT__(from.raw < 64);
        __ASSERT__(to.raw < 64);
        update_history_entry(table[us][from][to], bonus);
    }

    void clear()
    {
        for (auto& c : table)
            for (auto& f : c) f.fill(0);
    }

    void age()
    {
        for (auto& c : table)
            for (auto& f : c)
                for (Score& s : f) s = static_cast<Score>(s / 2);
    }
};

struct PieceToHistory
{
    PieceArray<SquareArray<Score>> table {};

    [[nodiscard]] Score get(Piece moved, Square to) const
    {
        __ASSERT__(moved.raw < 12);
        __ASSERT__(to.raw < 64);
        return table[moved][to];
    }

    void update(Piece moved, Square to, Score bonus)
    {
        __ASSERT__(moved.raw < 12);
        __ASSERT__(to.raw < 64);
        update_history_entry(table[moved][to], bonus);
    }

    void clear()
    {
        for (auto& row : table) row.fill(0);
    }

    void age()
    {
        for (auto& row : table)
            for (Score& s : row) s = static_cast<Score>(s / 2);
    }

    [[nodiscard]] constexpr bool operator==(const PieceToHistory&) const = default;
};

using ContinuationHistory = PieceArray<SquareArray<PieceToHistory>>;

struct ContHistView
{
    PieceToHistory* c1 = nullptr;
    PieceToHistory* c2 = nullptr;
    PieceToHistory* c4 = nullptr;
};

struct CaptureHistory
{
    PieceArray<SquareArray<PieceTypeArray<Score>>> table {};

    [[nodiscard]] Score get(Piece moved, Square to, PieceType victim) const
    {
        __ASSERT__(moved.raw < 12);
        __ASSERT__(to.raw < 64);
        __ASSERT__(victim.raw < 6);
        return table[moved][to][victim];
    }

    void update(Piece moved, Square to, PieceType victim, Score bonus)
    {
        __ASSERT__(moved.raw < 12);
        __ASSERT__(to.raw < 64);
        __ASSERT__(victim.raw < 6);
        update_history_entry(table[moved][to][victim], bonus);
    }

    void clear()
    {
        for (auto& p : table)
            for (auto& s : p) s.fill(0);
    }

    void age()
    {
        for (auto& p : table)
            for (auto& s : p)
                for (Score& v : s) v = static_cast<Score>(v / 2);
    }
};

struct History
{
    KillerTable killers {};
    QuietHistory quiet {};
    ContinuationHistory cont {};
    CaptureHistory capture {};

    void clear()
    {
        killers.clear();
        quiet.clear();
        for (auto& p : cont)
            for (auto& s : p) s.clear();
        capture.clear();
    }

    void clear_killers() { killers.clear(); }

    void age()
    {
        quiet.age();
        for (auto& p : cont)
            for (auto& s : p) s.age();
        capture.age();
    }

    [[nodiscard]] PieceToHistory* get_cont_entry(Piece moved, Square to)
    {
        __ASSERT__(moved.raw < 12);
        __ASSERT__(to.raw < 64);
        return &cont[moved][to];
    }

    [[nodiscard]] PieceToHistory* get_cont_entry(Move prev_move, Piece prev_piece)
    {
        if (prev_move.is_valid() && prev_piece.raw < 12 && prev_move.to().raw < 64) return &cont[prev_piece][prev_move.to()];
        return nullptr;
    }

    [[nodiscard]] i32 get_quiet_score(const Position& pos, Move m, const ContHistView& ch) const
    {
        const Color us = pos.side_to_move();
        const Square from = m.from();
        const Square to = m.to();
        const Piece moved = pos.piece_at(from);

        i32 sum = quiet.get(us, from, to);
        if (ch.c1) sum += ch.c1->get(moved, to);
        if (ch.c2) sum += ch.c2->get(moved, to);
        if (ch.c4) sum += ch.c4->get(moved, to);

        return sum;
    }

    void update_quiet_cutoff(
        const Position& pos, Ply ply, const ContHistView& ch, Move cutoff_move, const Move* quiets_tried, usize quiets_count,
        Score bonus, Score malus
    )
    {
        __ASSERT__(bonus >= 0 && malus <= 0);
        killers.update(ply, cutoff_move);

        const Color us = pos.side_to_move();
        const Piece moved = pos.piece_at(cutoff_move.from());
        const Square to = cutoff_move.to();

        // Reward cutoff move
        quiet.update(us, cutoff_move.from(), to, bonus);
        if (ch.c1) ch.c1->update(moved, to, bonus);
        if (ch.c2) ch.c2->update(moved, to, bonus);
        if (ch.c4) ch.c4->update(moved, to, bonus);

        // Penalize quiet moves that were tried and failed to cutoff
        for (usize i = 0; i < quiets_count; ++i)
        {
            const Move qm = quiets_tried[i];
            const Piece q_moved = pos.piece_at(qm.from());
            const Square q_to = qm.to();
            quiet.update(us, qm.from(), q_to, malus);
            if (ch.c1) ch.c1->update(q_moved, q_to, malus);
            if (ch.c2) ch.c2->update(q_moved, q_to, malus);
            if (ch.c4) ch.c4->update(q_moved, q_to, malus);
        }
    }

    void reward_capture(const Position& pos, Move cutoff_move, Score bonus)
    {
        __ASSERT__(bonus >= 0);
        const Piece moved = pos.piece_at(cutoff_move.from());
        const PieceType victim = cutoff_move.is_en_passant() ? PieceType::PAWN : pos.piece_type_at(cutoff_move.to());
        capture.update(moved, cutoff_move.to(), victim, bonus);
    }

    // Penalize captures that were tried and failed to cutoff
    void penalize_captures(const Position& pos, const Move* captures_tried, usize captures_count, Score malus)
    {
        __ASSERT__(malus <= 0);
        for (usize i = 0; i < captures_count; ++i)
        {
            const Move cm = captures_tried[i];
            const Piece c_moved = pos.piece_at(cm.from());
            const PieceType c_victim = cm.is_en_passant() ? PieceType::PAWN : pos.piece_type_at(cm.to());
            capture.update(c_moved, cm.to(), c_victim, malus);
        }
    }

    // Full history update on a beta cutoff (the cutoff move must not be in the tried lists)
    void update_cutoff(
        const Position& pos, Ply ply, const ContHistView& ch, Move cutoff_move, const Move* quiets_tried, usize quiets_count,
        const Move* captures_tried, usize captures_count, Score bonus, Score malus
    )
    {
        if (!cutoff_move.is_tactical())
            update_quiet_cutoff(pos, ply, ch, cutoff_move, quiets_tried, quiets_count, bonus, malus);
        else if (cutoff_move.is_capture())
            reward_capture(pos, cutoff_move, bonus);

        // Captures that failed to cut are penalized whatever kind of move produced the cutoff
        penalize_captures(pos, captures_tried, captures_count, malus);
    }
};

} // namespace search
