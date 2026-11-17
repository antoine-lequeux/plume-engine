#pragma once

#include "chess/movelist.hpp"
#include "chess/position.hpp"
#include "eval/hce.hpp"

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

    MovePicker(const Position& pos, const MoveList& list, PickerMode mode, Move priority_move = Move::NONE)
    {
        const u32 count = static_cast<u32>(list.size());

        if (mode == PickerMode::Quiescence)
        {
            u32 n = 0;
            for (u32 i = 0; i < count; ++i)
            {
                const Move m = list[i];
                if (!pos.see_ge(m, 0)) continue;
                m_keys[n++] = make_key(m, score_quiescence(pos, m));
            }
            m_size = n;
        }
        else
        {
            for (u32 i = 0; i < count; ++i)
            {
                const Move m = list[i];
                m_keys[i] = make_key(m, score_normal(pos, m, priority_move));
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
    static constexpr Score GOOD_TACTICAL_BASE = 10000;
    static constexpr Score BAD_TACTICAL_BASE = -25000;

    [[nodiscard]] static Score mvv_lva(const Position& pos, Move mv)
    {
        constexpr PieceTypeArray<Score> ATTACKER_VALUES {100, 310, 320, 500, 900, 1000};
        if (mv.is_en_passant()) return 905;

        const PieceType victim = pos.piece_type_at(mv.to());
        const PieceType attacker = pos.piece_type_at(mv.from());
        return static_cast<Score>(PIECE_VALUES[victim] * 10 - ATTACKER_VALUES[attacker]);
    }

    [[nodiscard]] static Score tactical_score(const Position& pos, Move mv)
    {
        Score score = mv.is_capture() ? mvv_lva(pos, mv) : 0;
        if (mv.is_promotion())
        {
            const PieceType promo = mv.promotion_type();
            if (promo == PieceType::QUEEN)
                score += 9000;
            else if (promo == PieceType::KNIGHT)
                score += 3100;
            else
                score -= 5000;
        }
        return score;
    }

    [[nodiscard]] static Score score_quiescence(const Position& pos, Move mv) { return tactical_score(pos, mv); }

    [[nodiscard]] static Score score_normal(const Position& pos, Move mv, Move priority_move)
    {
        if (mv == priority_move) return BEST_MOVE_SCORE;

        if (mv.is_tactical())
        {
            const Score tac = tactical_score(pos, mv);
            if (mv.is_promotion()) return tac;
            return pos.see_ge(mv, 0) ? static_cast<Score>(GOOD_TACTICAL_BASE + tac) : static_cast<Score>(BAD_TACTICAL_BASE + tac);
        }

        const Square from = mv.from();
        return hce::quiet_score(pos.side_to_move(), pos.piece_type_at(from), from, mv.to());
    }

    std::array<i32, MAX_MOVES> m_keys;
    u32 m_size;
    u32 m_idx = 0;
};