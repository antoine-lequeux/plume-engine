#pragma once

#include "chess/movelist.hpp"
#include "chess/position.hpp"
#include "eval/eval.hpp"
#include "history.hpp"

enum class PickerMode : u8
{
    Normal,
    Quiescence,
};

[[nodiscard]] constexpr i32 make_key(Move m, Score score)
{
    return static_cast<i32>((static_cast<u32>(static_cast<u16>(score)) << 16) | m.data);
}

[[nodiscard]] constexpr Move key_move(i32 key)
{
    return Move(static_cast<u16>(key & 0xFFFF));
}

class MovePicker
{
public:

    MovePicker(
        const Position& pos, const MoveList& list, PickerMode mode, Move priority_move = Move::NONE,
        const search::History* history = nullptr, Ply ply = 0
    )
    {
        const u32 count = static_cast<u32>(list.size());

        if (mode == PickerMode::Quiescence)
        {
            u32 n = 0;
            for (u32 i = 0; i < count; ++i)
            {
                const Move m = list[i];
                if (!pos.see_ge(m, 0)) continue;
                const Score s = (m == priority_move) ? BEST_MOVE_SCORE : score_quiescence(pos, m, history);
                m_keys[n++] = make_key(m, s);
            }
            m_size = n;
        }
        else
        {
            const search::PieceToHistory* cont1 = nullptr;
            const search::PieceToHistory* cont2 = nullptr;

            if (history)
            {
                const Move prev1_move = (pos.game_ply() >= 1) ? pos.state().last_move : Move::NONE;
                const Piece prev1_piece = (pos.game_ply() >= 1) ? pos.state().moved_piece : Piece::NONE;
                cont1 = history->get_cont_1(prev1_move, prev1_piece);

                const Move prev2_move = (pos.game_ply() >= 2) ? pos.state_at(pos.game_ply() - 1).last_move : Move::NONE;
                const Piece prev2_piece = (pos.game_ply() >= 2) ? pos.state_at(pos.game_ply() - 1).moved_piece : Piece::NONE;
                cont2 = history->get_cont_2(prev2_move, prev2_piece);
            }

            const Move killer1 = history ? history->killers.primary(ply) : Move::NONE;
            const Move killer2 = history ? history->killers.secondary(ply) : Move::NONE;

            for (u32 i = 0; i < count; ++i)
            {
                const Move m = list[i];
                m_keys[i] = make_key(m, score_normal(pos, m, priority_move, history, killer1, killer2, cont1, cont2));
            }
            m_size = count;
        }
    }

    // Best remaining move
    [[nodiscard]] Move next()
    {
        if (m_idx == m_size) return Move::NONE;

        u32 best = m_idx;
        i32 best_key = m_keys[m_idx];
        for (u32 i = m_idx + 1; i < m_size; ++i)
        {
            if (m_keys[i] > best_key)
            {
                best_key = m_keys[i];
                best = i;
            }
        }

        m_keys[best] = m_keys[m_idx];
        ++m_idx;
        return key_move(best_key);
    }

private:

    static constexpr Score BEST_MOVE_SCORE = 30000;
    static constexpr Score GOOD_TACTICAL_BASE = 15000;
    static constexpr Score KILLER_1_SCORE = 9000;
    static constexpr Score KILLER_2_SCORE = 8500;
    static constexpr Score BAD_TACTICAL_BASE = -24000;
    static constexpr Score UNDERPROMO_KNIGHT_BASE = -28000;
    static constexpr Score UNDERPROMO_OTHER_BASE = -29500;
    static constexpr i16 CAPTURE_HISTORY_DIVISOR = 16;
    static constexpr i16 QUIET_HISTORY_DIVISOR = 8;

    [[nodiscard]] static Score mvv_lva(const Position& pos, Move mv)
    {
        if (mv.is_en_passant()) return 905;

        const PieceType victim = pos.piece_type_at(mv.to());
        const PieceType attacker = pos.piece_type_at(mv.from());
        return static_cast<Score>(PIECE_VALUES[victim] * 10 - PIECE_VALUES[attacker]);
    }

    [[nodiscard]] static Score tactical_score(const Position& pos, Move mv)
    {
        i32 score = mv.is_capture() ? mvv_lva(pos, mv) : 0;
        if (mv.is_promotion())
        {
            const PieceType promo = mv.promotion_type();
            if (promo == PieceType::QUEEN)
                score += 4000;
            else if (promo == PieceType::KNIGHT)
                score += 1500;
            else
                score -= 2000;
        }
        return static_cast<Score>(score);
    }

    [[nodiscard]] static Score score_quiescence(const Position& pos, Move mv, const search::History* history)
    {
        i32 score = tactical_score(pos, mv);
        if (mv.is_capture() && history)
        {
            const Piece moved = pos.piece_at(mv.from());
            const PieceType victim = mv.is_en_passant() ? PieceType::PAWN : pos.piece_type_at(mv.to());
            score += history->capture.get(moved, mv.to(), victim) / CAPTURE_HISTORY_DIVISOR;
        }
        return static_cast<Score>(std::clamp<i32>(score, -29000, 29000));
    }

    [[nodiscard]] static Score score_normal(
        const Position& pos, Move mv, Move priority_move, const search::History* history, Move killer1, Move killer2,
        const search::PieceToHistory* cont1, const search::PieceToHistory* cont2
    )
    {
        if (mv == priority_move) return BEST_MOVE_SCORE;

        if (mv.is_tactical())
        {
            if (mv.is_promotion() && mv.promotion_type() != PieceType::QUEEN)
            {
                const i32 base = (mv.promotion_type() == PieceType::KNIGHT) ? UNDERPROMO_KNIGHT_BASE : UNDERPROMO_OTHER_BASE;
                const i32 cap_bonus = mv.is_capture() ? (mvv_lva(pos, mv) / 10) : 0;
                return static_cast<Score>(base + cap_bonus);
            }

            i32 tac = tactical_score(pos, mv);
            if (mv.is_capture() && history)
            {
                const Piece moved = pos.piece_at(mv.from());
                const PieceType victim = mv.is_en_passant() ? PieceType::PAWN : pos.piece_type_at(mv.to());
                tac += history->capture.get(moved, mv.to(), victim) / CAPTURE_HISTORY_DIVISOR;
            }

            if (pos.see_ge(mv, 0)) return static_cast<Score>(std::min<i32>(GOOD_TACTICAL_BASE + tac, BEST_MOVE_SCORE - 1));
            return static_cast<Score>(std::clamp<i32>(BAD_TACTICAL_BASE + tac / 2, -27500, -15000));
        }

        if (mv == killer1) return KILLER_1_SCORE;
        if (mv == killer2) return KILLER_2_SCORE;

        const Square from = mv.from();
        const Square to = mv.to();
        const Color us = pos.side_to_move();
        const Piece moved = pos.piece_at(from);

        Score history_score = 0;
        if (history)
        {
            i32 sum = history->quiet.get(us, from, to);
            if (cont1) sum += cont1->get(moved, to);
            if (cont2) sum += cont2->get(moved, to);
            history_score = static_cast<Score>(sum / QUIET_HISTORY_DIVISOR);
        }

        const Score pst = hce::quiet_score(us, moved.piece_type(), from, to);
        return static_cast<Score>(history_score + pst);
    }

    std::array<i32, MAX_MOVES> m_keys;
    u32 m_size;
    u32 m_idx = 0;
};