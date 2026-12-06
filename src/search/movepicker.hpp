#pragma once

#include "chess/movegen.hpp"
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
    return static_cast<i32>((static_cast<u32>(score) << 16) | m.data);
}

[[nodiscard]] constexpr Move key_move(i32 key)
{
    return Move(static_cast<u16>(key & 0xFFFF));
}

class MovePicker
{
public:

    MovePicker(
        const Position& pos, PickerMode mode, Move tt_move, const search::History& history, Ply ply,
        const search::ContHistView& cont_hist = {}, Score see_threshold = 0
    )
        : m_pos(pos), m_history(history), m_cont(cont_hist), m_see_threshold(see_threshold)
    {
        if (mode == PickerMode::Quiescence)
        {
            const bool valid_qs_tt = tt_move.is_valid() && tt_move.is_tactical() && !tt_move.is_underpromotion() &&
                                     is_valid_and_legal(pos, tt_move) && pos.see_ge(tt_move, m_see_threshold);
            m_tt_move = valid_qs_tt ? tt_move : Move::NONE;
            m_stage = valid_qs_tt ? Stage::QS_TT_MOVE : Stage::QS_GEN_CAPTURES;
        }
        else
        {
            const bool valid_tt = tt_move.is_valid() && is_valid_and_legal(pos, tt_move);
            m_tt_move = valid_tt ? tt_move : Move::NONE;
            m_killer1 = history.killers.primary(ply);
            m_killer2 = history.killers.secondary(ply);
            m_stage = valid_tt ? Stage::TT_MOVE : Stage::GEN_CAPTURES;
        }
    }

    // True when the last returned move came from GOOD_CAPTURES
    [[nodiscard]] bool in_good_captures() const { return m_stage == Stage::GOOD_CAPTURES; }

    // Legal TT move validated during construction, or Move::NONE if absent or illegal
    [[nodiscard]] Move tt_move() const { return m_tt_move; }

    // Returns the next highest-priority legal move, or Move::NONE when exhausted
    [[nodiscard]] Move next(bool skip_quiets = false)
    {
        while (true)
        {
            switch (m_stage)
            {
                // Normal search stages (and qsearch evasions when in check)
                case Stage::TT_MOVE:
                    m_stage = Stage::GEN_CAPTURES;
                    __ASSERT__(m_tt_move.data != 0);
                    return m_tt_move;

                case Stage::GEN_CAPTURES:
                    generate_and_score_captures<false>();
                    m_stage = Stage::GOOD_CAPTURES;
                    [[fallthrough]];

                case Stage::GOOD_CAPTURES:
                    while (m_cur < m_end)
                    {
                        const i32 key = pick_best();
                        const Move m = key_move(key);

                        if (!m.is_underpromotion() && m_pos.see_ge(m, 0)) return m;

                        // Stash losing captures and underpromo captures at the tail in descending order
                        __ASSERT__(m_bad_end > m_end);
                        m_keys[--m_bad_end] = key;
                    }
                    m_stage = skip_quiets ? Stage::BAD_CAPTURES : Stage::KILLER_1;
                    continue;

                case Stage::KILLER_1:
                    if (skip_quiets)
                    {
                        m_stage = Stage::BAD_CAPTURES;
                        continue;
                    }
                    m_stage = Stage::KILLER_2;
                    if (m_killer1.is_valid() && m_killer1 != m_tt_move && !m_killer1.is_tactical() &&
                        is_valid_and_legal(m_pos, m_killer1))
                        return m_killer1;
                    [[fallthrough]];

                case Stage::KILLER_2:
                    if (skip_quiets)
                    {
                        m_stage = Stage::BAD_CAPTURES;
                        continue;
                    }
                    m_stage = Stage::GEN_QUIETS;
                    if (m_killer2.is_valid() && m_killer2 != m_tt_move && m_killer2 != m_killer1 && !m_killer2.is_tactical() &&
                        is_valid_and_legal(m_pos, m_killer2))
                        return m_killer2;
                    [[fallthrough]];

                case Stage::GEN_QUIETS:
                    if (skip_quiets)
                    {
                        m_stage = Stage::BAD_CAPTURES;
                        continue;
                    }
                    generate_and_score_quiets();
                    m_stage = Stage::QUIETS;
                    [[fallthrough]];

                case Stage::QUIETS:
                    if (!skip_quiets && m_cur < m_end) return key_move(pick_best());
                    m_stage = Stage::BAD_CAPTURES;
                    [[fallthrough]];

                case Stage::BAD_CAPTURES:
                    __ASSERT__(m_bad_end <= m_bad_idx && m_bad_idx <= MAX_MOVES);
                    if (m_bad_idx > m_bad_end) return key_move(m_keys[--m_bad_idx]);
                    m_stage = Stage::DONE;
                    return Move::NONE;

                // Quiescence search stages (not in check)
                case Stage::QS_TT_MOVE:
                    m_stage = Stage::QS_GEN_CAPTURES;
                    __ASSERT__(m_tt_move.data != 0);
                    return m_tt_move;

                case Stage::QS_GEN_CAPTURES:
                    generate_and_score_captures<true>();
                    m_stage = Stage::QS_CAPTURES;
                    [[fallthrough]];

                case Stage::QS_CAPTURES:
                    while (m_cur < m_end)
                    {
                        const Move m = key_move(pick_best());
                        if (m_pos.see_ge(m, m_see_threshold)) return m;
                    }
                    m_stage = Stage::DONE;
                    [[fallthrough]];

                case Stage::DONE: return Move::NONE;
            }
        }
    }

private:

    enum class Stage : u8
    {
        TT_MOVE,
        GEN_CAPTURES,
        GOOD_CAPTURES,
        KILLER_1,
        KILLER_2,
        GEN_QUIETS,
        QUIETS,
        BAD_CAPTURES,

        QS_TT_MOVE,
        QS_GEN_CAPTURES,
        QS_CAPTURES,

        DONE,
    };

    static constexpr Score UNDERPROMO_KNIGHT_BASE = -28000;
    static constexpr Score UNDERPROMO_OTHER_BASE = -29500;
    static constexpr i32 CAPTURE_HISTORY_DIVISOR = 16;
    static constexpr i32 QUIET_HISTORY_DIVISOR = 8;

    [[nodiscard]] static Score mvv_lva(const Position& pos, Move mv)
    {
        if (mv.is_en_passant()) return 905;

        const PieceType victim = pos.piece_type_at(mv.to());
        const PieceType attacker = pos.piece_type_at(mv.from());
        return static_cast<Score>(PIECE_VALUES[victim] * 10 - PIECE_VALUES[attacker]);
    }

    [[nodiscard]] Score score_capture(Move mv) const
    {
        if (mv.is_underpromotion())
        {
            const i32 base = (mv.promotion_type() == PieceType::KNIGHT) ? UNDERPROMO_KNIGHT_BASE : UNDERPROMO_OTHER_BASE;
            const i32 cap_bonus = mv.is_capture() ? (mvv_lva(m_pos, mv) / 10) : 0;
            return static_cast<Score>(base + cap_bonus);
        }

        i32 score = 0;
        if (mv.is_capture())
        {
            score = mvv_lva(m_pos, mv);
            const Piece moved = m_pos.piece_at(mv.from());
            const PieceType victim = mv.is_en_passant() ? PieceType::PAWN : m_pos.piece_type_at(mv.to());
            score += m_history.capture.get(moved, mv.to(), victim) / CAPTURE_HISTORY_DIVISOR;
        }
        if (mv.is_promotion()) score += 4000;

        return static_cast<Score>(std::clamp<i32>(score, -27500, 29000));
    }

    template <bool QSearch>
    void generate_and_score_captures()
    {
        MoveList list;
        generate_legal_moves(m_pos, list, GenType::Captures);

        u32 n = 0;
        const u32 count = static_cast<u32>(list.size());
        __ASSERT__(count <= MAX_MOVES);

        for (u32 i = 0; i < count; ++i)
        {
            const Move m = list[i];
            if (m == m_tt_move) continue;
            if constexpr (QSearch)
            {
                if (m.is_underpromotion()) continue;
            }
            m_keys[n++] = make_key(m, score_capture(m));
        }

        m_cur = 0;
        m_end = n;
    }

    void generate_and_score_quiets()
    {
        MoveList list;
        generate_legal_moves(m_pos, list, GenType::Quiets);

        const u32 count = static_cast<u32>(list.size());
        __ASSERT__(count <= MAX_MOVES);

        const search::PieceToHistory* const cont1 = m_cont.c1;
        const search::PieceToHistory* const cont2 = m_cont.c2;
        const search::PieceToHistory* const cont4 = m_cont.c4;

        const Color us = m_pos.side_to_move();
        u32 n = 0;

        for (u32 i = 0; i < count; ++i)
        {
            const Move m = list[i];
            if (m == m_tt_move || m == m_killer1 || m == m_killer2) continue;

            if (m.is_promotion())
            {
                const Score s = (m.promotion_type() == PieceType::KNIGHT) ? UNDERPROMO_KNIGHT_BASE : UNDERPROMO_OTHER_BASE;
                m_keys[n++] = make_key(m, s);
                continue;
            }

            const Square from = m.from();
            const Square to = m.to();
            const Piece moved = m_pos.piece_at(from);

            i32 sum = m_history.quiet.get(us, from, to);
            if (cont1) sum += cont1->get(moved, to);
            if (cont2) sum += cont2->get(moved, to);
            if (cont4) sum += cont4->get(moved, to);

            const i32 score = (sum / QUIET_HISTORY_DIVISOR) + hce::quiet_score(us, moved.piece_type(), from, to);
            m_keys[n++] = make_key(m, static_cast<Score>(std::clamp<i32>(score, -27500, 29000)));
        }

        __ASSERT__(n <= m_bad_end);
        m_cur = 0;
        m_end = n;
    }

    // Partial selection sort for the highest-keyed remaining move
    [[nodiscard]] i32 pick_best()
    {
        __ASSERT__(m_cur < m_end);
        __ASSERT__(m_end <= m_bad_end);

        u32 best = m_cur;
        i32 best_key = m_keys[m_cur];
        for (u32 i = m_cur + 1; i < m_end; ++i)
        {
            const i32 k = m_keys[i];
            if (k > best_key)
            {
                best_key = k;
                best = i;
            }
        }

        m_keys[best] = m_keys[m_cur++];
        return best_key;
    }

    const Position& m_pos;
    const search::History& m_history;
    search::ContHistView m_cont {};
    Score m_see_threshold = 0;

    Move m_tt_move = Move::NONE;
    Move m_killer1 = Move::NONE;
    Move m_killer2 = Move::NONE;

    u32 m_cur = 0;
    u32 m_end = 0;
    u32 m_bad_idx = static_cast<u32>(MAX_MOVES);
    u32 m_bad_end = static_cast<u32>(MAX_MOVES);
    Stage m_stage = Stage::DONE;

    // Uninitialized (only written up to m_end and down to m_bad_end)
    alignas(16) std::array<i32, MAX_MOVES> m_keys;
};
