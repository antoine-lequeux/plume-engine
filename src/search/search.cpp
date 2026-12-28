#include "search.hpp"

#include "chess/defines.hpp"
#include "chess/movegen.hpp"
#include "chess/position.hpp"
#include "eval/nnue.hpp"
#include "movepicker.hpp"
#include "tt.hpp"
#include "tune.hpp"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <string>

namespace
{

using namespace tune;

struct RootResult
{
    Score score = -INF;
    Move best_move = Move::NONE;
    bool completed = false;
};

[[nodiscard]] constexpr Score neg(i32 s)
{
    return static_cast<Score>(-s);
}

void print_search_info(Position& pos, Ply depth, Score score, SearchState& state)
{
    const u64 now = now_ms();
    const u64 elapsed = now - state.start_time;
    const u64 nps = elapsed > 0 ? (state.nodes * 1000) / elapsed : 0;

    std::string line;
    line.reserve(512);
    auto out = std::back_inserter(line);

    if (score > MATE_THRESHOLD)
    {
        const Ply plies = std::max(1, MATE_VALUE - score);
        std::format_to(
            out, "info depth {} score mate {} nodes {} nps {} time {} hashfull {} pv", depth, (plies + 1) / 2, state.nodes, nps,
            elapsed, state.tt->get_hashfull()
        );
    }
    else if (score < -MATE_THRESHOLD)
    {
        const Ply plies = std::max(1, score + MATE_VALUE);
        std::format_to(
            out, "info depth {} score mate -{} nodes {} nps {} time {} hashfull {} pv", depth, (plies + 1) / 2, state.nodes, nps,
            elapsed, state.tt->get_hashfull()
        );
    }
    else
    {
        std::format_to(
            out, "info depth {} score cp {} nodes {} nps {} time {} hashfull {} pv", depth, score, state.nodes, nps, elapsed,
            state.tt->get_hashfull()
        );
    }

    std::array<Move, MAX_PLY> played {};
    Ply pv_applied = 0;
    bool reached_draw = false;
    const Ply pv_len = std::clamp<Ply>(state.pv_length[0], 0, MAX_PLY);

    for (Ply i = 0; i < pv_len; ++i)
    {
        const Move m = state.pv_table[0][static_cast<usize>(i)];
        if (pos.game_ply() >= 511 || !m.is_valid() || !is_valid_and_legal(pos, m)) break;

        std::format_to(out, " {}", m);
        pos.make_move(m);
        played[static_cast<usize>(pv_applied++)] = m;
        if (pos.is_draw())
        {
            reached_draw = true;
            break;
        }
    }

    // Extend PV through the TT if an exact TT cutoff shortened pv_table[0]
    const Ply max_pv_len = std::clamp<Ply>(depth, 1, MAX_PLY);
    while (!reached_draw && pv_applied < max_pv_len && pos.game_ply() < 511)
    {
        TTEntry tt_entry;
        if (!state.tt->probe(pos.hash(), pv_applied, tt_entry)) break;

        const Move m = tt_entry.move;
        if (!m.is_valid() || !is_valid_and_legal(pos, m)) break;

        std::format_to(out, " {}", m);
        pos.make_move(m);
        played[static_cast<usize>(pv_applied++)] = m;
        if (pos.is_draw()) break;
    }

    while (pv_applied > 0) pos.unmake_move(played[static_cast<usize>(--pv_applied)]);

    line.push_back('\n');
    state.output.push(std::move(line));
}

template <bool PvNode>
Score quiescence(Position& pos, Ply ply, Score alpha, Score beta, SearchState& state)
{
    if (state.should_stop()) return 0;
    if (pos.is_draw()) return 0;
    if (ply >= MAX_PLY) return nnue::evaluate(pos);

    const u64 key = pos.hash();

    TTEntry entry;
    const bool tt_hit = state.tt->probe(key, ply, entry);
    Move tt_move = Move::NONE;
    Score static_eval = NO_EVAL;

    if (tt_hit)
    {
        tt_move = entry.move;
        static_eval = entry.static_eval;

        if constexpr (!PvNode)
        {
            const Bound b = entry.bound();
            if (b == Bound::EXACT) return entry.score;
            if (b == Bound::LOWER && entry.score >= beta) return entry.score;
            if (b == Bound::UPPER && entry.score <= alpha) return entry.score;
        }
    }

    const bool in_check = pos.is_in_check();
    Score best_score = -INF;

    if (!in_check)
    {
        if (static_eval == NO_EVAL) static_eval = nnue::evaluate(pos);

        if (static_eval >= beta)
        {
            if (!tt_hit) state.tt->store(key, 0, ply, static_eval, Bound::LOWER, Move::NONE, static_eval);
            return static_eval;
        }

        // Big delta pruning (skip capture generation if even winning a queen cannot raise alpha)
        if constexpr (!PvNode)
        {
            const Bitboard promo_rank = (pos.side_to_move() == Color::WHITE) ? Bitboard::RANK_7 : Bitboard::RANK_2;
            if (alpha < MATE_THRESHOLD && !(pos.pieces(pos.side_to_move(), PieceType::PAWN) & promo_rank) &&
                static_eval + QS_BIG_DELTA <= alpha)
                return static_eval;
        }

        best_score = static_eval;
        if (static_eval > alpha) alpha = static_eval;
    }

    MovePicker picker(pos, in_check ? PickerMode::Normal : PickerMode::Quiescence, tt_move, state.history, ply);
    Move best_move = Move::NONE;
    usize moves_played = 0;

    for (Move m = picker.next(); m.is_valid(); m = picker.next())
    {
        // Delta pruning
        if (!in_check && !m.is_promotion() && alpha < MATE_THRESHOLD)
        {
            __ASSERT__((m.data & (Move::CAPTURE << 12)) != 0);
            const PieceType victim = m.is_en_passant() ? PieceType::PAWN : pos.piece_type_at(m.to());
            const i32 futile_score = static_eval + DELTA_PIECE_VALUES[victim] + QS_DELTA_MARGIN;
            if (futile_score <= alpha)
            {
                best_score = std::max(best_score, static_cast<Score>(futile_score));
                continue;
            }
        }
        pos.make_move(m);
        state.tt->prefetch(pos.hash());
        state.nodes++;
        moves_played++;

        const Score score = neg(quiescence<PvNode>(pos, ply + 1, neg(beta), neg(alpha), state));

        pos.unmake_move(m);

        if (state.should_stop()) return 0;

        if (score > best_score)
        {
            best_score = score;
            if (score > alpha)
            {
                best_move = m;
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }

    if (in_check && moves_played == 0) best_score = static_cast<Score>(ply - MATE_VALUE);

    const Bound bound = (best_score >= beta) ? Bound::LOWER : Bound::UPPER;
    const Move store_move = (bound == Bound::UPPER) ? Move::NONE : best_move;
    state.tt->store(key, 0, ply, best_score, bound, store_move, static_eval);

    return best_score;
}

template <bool PvNode, bool SkipRFP = false>
Score negamax(
    Position& pos, Ply depth, Ply ply, Score alpha, Score beta, bool allow_null, bool cut_node, SearchState& state,
    SearchStack* ss
)
{
    if constexpr (PvNode)
        __ASSERT__(!cut_node);
    else
        __ASSERT__(beta == alpha + 1);

    if (state.should_stop()) return 0;

    if constexpr (PvNode) state.clear_pv(ply);

    if (pos.is_draw()) return 0;
    if (ply >= MAX_PLY) return nnue::evaluate(pos);
    if (depth <= 0) return quiescence<PvNode>(pos, ply, alpha, beta, state);

    const Score orig_alpha = alpha;
    const u64 key = pos.hash();
    const Move excluded = ss->excluded_move;
    const bool in_singular = excluded.is_valid();

    if (!in_singular) ss->double_extensions = (ss - 1)->double_extensions;

    TTEntry entry;
    const bool tt_hit = !in_singular && state.tt->probe(key, ply, entry);
    Move tt_move = Move::NONE;
    Score static_eval = NO_EVAL;

    if (tt_hit)
    {
        tt_move = entry.move;
        static_eval = entry.static_eval;

        if constexpr (!PvNode)
        {
            if (entry.depth >= depth)
            {
                const Bound b = entry.bound();
                if (b == Bound::EXACT) return entry.score;
                if (b == Bound::LOWER && entry.score >= beta) return entry.score;
                if (b == Bound::UPPER && entry.score <= alpha) return entry.score;
            }
        }
    }

    const bool in_check = pos.is_in_check();
    Score eval = NO_EVAL;
    bool improving = false;

    if (!in_check)
    {
        if (in_singular)
            static_eval = ss->static_eval;
        else if (static_eval == NO_EVAL)
            static_eval = nnue::evaluate(pos);
        ss->static_eval = static_eval;

        if ((ss - 2)->static_eval != NO_EVAL)
            improving = static_eval > (ss - 2)->static_eval;
        else if ((ss - 4)->static_eval != NO_EVAL)
            improving = static_eval > (ss - 4)->static_eval;

        eval = static_eval;
        if (tt_hit)
        {
            const Bound b = entry.bound();
            if (b == Bound::EXACT || (b == Bound::LOWER && entry.score > eval) || (b == Bound::UPPER && entry.score < eval))
                eval = entry.score;
        }
    }
    else
    {
        ss->static_eval = NO_EVAL;
    }

    if constexpr (!PvNode)
    {
        if (!in_check && !in_singular)
        {
            // Reverse futility pruning (RFP)
            if constexpr (!SkipRFP)
            {
                if (depth <= RFP_MAX_DEPTH && std::abs(beta) < MATE_THRESHOLD && eval < MATE_THRESHOLD)
                {
                    const Score margin =
                        static_cast<Score>(RFP_MARGIN_PER_DEPTH * depth - (improving ? RFP_IMPROVING_MARGIN : 0));
                    if (eval - margin >= beta) return static_cast<Score>(eval - margin);
                }
            }

            // Razoring
            if (depth <= RAZOR_MAX_DEPTH && std::abs(alpha) < MATE_THRESHOLD &&
                eval + RAZOR_BASE_MARGIN + RAZOR_MARGIN_QUAD * depth * depth <= alpha)
            {
                const Score razor_score = quiescence<false>(pos, ply, alpha, beta, state);
                if (state.should_stop()) return 0;
                if (razor_score <= alpha) return razor_score;
            }

            // Null move pruning (NMP)
            if (allow_null && depth >= NMP_MIN_DEPTH && eval >= beta && std::abs(beta) < MATE_THRESHOLD &&
                pos.has_non_pawn_material(pos.side_to_move()))
            {
                const Ply eval_reduction = std::min<Ply>((eval - beta) / NMP_EVAL_DIVISOR, NMP_MAX_EVAL_REDUCTION);
                const Ply r = NMP_BASE_REDUCTION + depth / NMP_DEPTH_DIVISOR + eval_reduction;
                const Ply null_depth = std::max<Ply>(0, depth - r);

                ss->current_move = Move::NONE;
                ss->moved_piece = Piece::NONE;
                ss->cont_hist = nullptr;

                pos.make_null_move();
                state.tt->prefetch(pos.hash());
                state.nodes++;

                const Score null_score =
                    neg(negamax<false>(pos, null_depth, ply + 1, neg(beta), neg(beta - 1), false, !cut_node, state, ss + 1));

                pos.unmake_null_move();

                if (state.should_stop()) return 0;

                if (null_score >= beta)
                {
                    const Score clamped_score = (null_score >= MATE_THRESHOLD) ? beta : null_score;

                    if (depth < NMP_VERIFICATION_MIN_DEPTH) return clamped_score;

                    const Score verify_score =
                        negamax<false, true>(pos, null_depth, ply, static_cast<Score>(beta - 1), beta, false, false, state, ss);
                    if (state.should_stop()) return 0;
                    if (verify_score >= beta) return clamped_score;
                }
            }

            // ProbCut
            if constexpr (!SkipRFP)
            {
                const Ply probcut_depth = depth - PROBCUT_REDUCTION;
                const Score probcut_beta = static_cast<Score>(
                    std::min<i32>(beta + PROBCUT_MARGIN - (improving ? PROBCUT_IMPROVING_MARGIN : 0), MATE_THRESHOLD - 1)
                );

                if (depth >= PROBCUT_MIN_DEPTH && probcut_depth >= 2 && std::abs(beta) < MATE_THRESHOLD &&
                    (!tt_hit || entry.depth < probcut_depth || entry.score >= probcut_beta))
                {
                    const Score see_threshold = static_cast<Score>(std::max<i32>(0, probcut_beta - static_eval));
                    MovePicker pc_picker(pos, PickerMode::Quiescence, tt_move, state.history, ply, {}, see_threshold);

                    for (Move m = pc_picker.next(); m.is_valid(); m = pc_picker.next())
                    {
                        const Piece moved = pos.piece_at(m.from());
                        __ASSERT__((ss + 1)->excluded_move.data == 0);

                        ss->current_move = m;
                        ss->moved_piece = moved;
                        ss->cont_hist = state.history.get_cont_entry(moved, m.to());

                        pos.make_move(m);
                        state.tt->prefetch(pos.hash());
                        state.nodes++;

                        Score pc_score = neg(quiescence<false>(pos, ply + 1, neg(probcut_beta), neg(probcut_beta - 1), state));

                        if (pc_score >= probcut_beta && !state.should_stop())
                            pc_score =
                                neg(negamax<false>(
                                    pos, probcut_depth - 1, ply + 1, neg(probcut_beta), neg(probcut_beta - 1), true, !cut_node,
                                    state, ss + 1
                                ));

                        pos.unmake_move(m);

                        if (state.should_stop()) return 0;

                        if (pc_score >= probcut_beta)
                        {
                            state.tt->store(key, probcut_depth, ply, pc_score, Bound::LOWER, m, static_eval);
                            return pc_score;
                        }
                    }
                }
            }
        }
    }

    // Internal iterative reduction (IIR)
    if constexpr (!SkipRFP)
    {
        if (!in_check && !in_singular && (PvNode || cut_node) && depth >= IIR_MIN_DEPTH && tt_move.is_none()) depth -= 1;
    }

    if (ply + 1 < MAX_PLY) state.history.killers.clear_ply(ply + 1);

    const search::ContHistView cont_hist {
        (ss - 1)->cont_hist,
        (ss - 2)->cont_hist,
        (ss - 4)->cont_hist,
    };

    MovePicker picker(pos, PickerMode::Normal, tt_move, state.history, ply, cont_hist);

    Score best_score = -INF;
    Move best_move = Move::NONE;
    usize moves_played = 0;

    std::array<Move, MAX_MOVES> quiets_tried {};
    usize quiets_count = 0;

    std::array<Move, MAX_MOVES> captures_tried {};
    usize captures_count = 0;

    const Move killer1 = state.history.killers.primary(ply);
    const Move killer2 = state.history.killers.secondary(ply);
    const bool tt_capture = picker.tt_move().is_capture();
    const usize lmr_full_moves = static_cast<usize>(PvNode ? LMR_PV_FULL_MOVES : LMR_NON_PV_FULL_MOVES);
    bool skip_quiets = false;

    for (Move m = picker.next(skip_quiets); m.is_valid(); m = picker.next(skip_quiets))
    {
        if (m == excluded) continue;

        const bool is_quiet = !m.is_tactical();
        // Only safe pushes get the 7th rank extension and pruning/reduction exemption
        const bool push_7th = is_quiet && pos.piece_type_at(m.from()) == PieceType::PAWN &&
                              m.to().rank().relative_to(pos.side_to_move()) == Rank::R7 && pos.see_ge(m, 0);

        i32 hist_score = 0;
        bool hist_computed = false;

        if constexpr (!PvNode)
        {
            if (is_quiet && !push_7th && skip_quiets) continue;

            if (!in_check && best_score > -MATE_THRESHOLD)
            {
                if (is_quiet && !push_7th)
                {
                    // Late move pruning (LMP)
                    if (depth <= LMP_MAX_DEPTH)
                    {
                        const usize lmp_threshold = static_cast<usize>((LMP_BASE_MOVES + depth * depth) / (improving ? 1 : 2));
                        if (quiets_count >= lmp_threshold)
                        {
                            skip_quiets = true;
                            continue;
                        }
                    }

                    // Futility pruning (FP)
                    const Ply lmr_depth = std::max<Ply>(0, depth - lmr_quiet_reduction(depth, moves_played + 1));
                    if (lmr_depth <= FP_MAX_DEPTH)
                    {
                        const Score fp_margin = static_cast<Score>(
                            FP_BASE_MARGIN + FP_MARGIN_PER_DEPTH * lmr_depth + (improving ? FP_IMPROVING_MARGIN : 0)
                        );
                        if (eval + fp_margin <= alpha)
                        {
                            skip_quiets = true;
                            continue;
                        }
                    }

                    // Quiet history pruning
                    if (depth <= HIST_PRUNE_MAX_DEPTH && m != killer1 && m != killer2)
                    {
                        hist_score = state.history.get_quiet_score(pos, m, cont_hist);
                        hist_computed = true;
                        if (hist_score < -HIST_PRUNE_MARGIN * depth) continue;
                    }

                    // Quiet SEE pruning
                    if (depth <= SEE_QUIET_MAX_DEPTH && !pos.see_ge(m, -SEE_QUIET_MARGIN * depth * depth)) continue;
                }
                else if (!is_quiet && !picker.in_good_captures() && depth <= SEE_CAPTURE_MAX_DEPTH)
                {
                    // Tactical SEE pruning (bad captures and losing promotions)
                    if (!pos.see_ge(m, -SEE_CAPTURE_MARGIN * depth)) continue;
                }
            }
        }

        // Singular/double/negative extensions and multi-cut
        Ply extension = 0;
        const bool can_extend = ply < state.root_depth * 2 && ply < MAX_PLY - 2;
        if (!in_singular && depth >= SE_MIN_DEPTH && m == picker.tt_move() && tt_hit && can_extend && entry.depth >= depth - 3 &&
            entry.bound() != Bound::UPPER && std::abs(entry.score) < MATE_THRESHOLD)
        {
            const Score singular_beta = static_cast<Score>(std::max<i32>(entry.score - SE_MARGIN_MULT * depth, -MATE_THRESHOLD));
            const Ply singular_depth = (depth - 1) / 2;

            ss->excluded_move = m;
            const Score singular_score = negamax<false>(
                pos, singular_depth, ply, static_cast<Score>(singular_beta - 1), singular_beta, false, cut_node, state, ss
            );
            ss->excluded_move = Move::NONE;

            if (state.should_stop()) return 0;

            if (singular_score < singular_beta)
            {
                extension = 1;

                // Double extension on strongly singular quiet non-PV moves
                if (!PvNode && !tt_capture && singular_score < singular_beta - SE_DOUBLE_MARGIN &&
                    ss->double_extensions <= SE_MAX_DOUBLE_EXT)
                {
                    extension = 2;
                }
            }
            else if (singular_beta >= beta)
            {
                // Multi-cut (an alternative move also beats beta)
                return singular_beta;
            }
            else if (!PvNode && entry.score >= beta)
            {
                // Negative extension (TT move is not singular and position likely fails high)
                extension = -2;
            }
            else if (cut_node)
            {
                // Negative extension on expected cut-node when TT move is not singular
                extension = -1;
            }
        }

        moves_played++;

        const bool is_capture = m.is_capture();
        const bool can_lmr = depth >= LMR_MIN_DEPTH && moves_played > lmr_full_moves && !in_check && !push_7th &&
                             (is_quiet || (!PvNode && is_capture && !m.is_promotion()));

        const Piece moved = pos.piece_at(m.from());
        i32 cap_hist = 0;
        if (can_lmr)
        {
            if (is_quiet)
            {
                if (!hist_computed) hist_score = state.history.get_quiet_score(pos, m, cont_hist);
            }
            else
            {
                const PieceType victim = m.is_en_passant() ? PieceType::PAWN : pos.piece_type_at(m.to());
                cap_hist = state.history.capture.get(moved, m.to(), victim);
            }
        }
        const bool is_good_capture = is_capture && picker.in_good_captures();

        __ASSERT__((ss + 1)->excluded_move.data == 0);

        if (!in_singular) ss->double_extensions = (ss - 1)->double_extensions + (extension == 2 ? 1 : 0);
        ss->current_move = m;
        ss->moved_piece = moved;
        ss->cont_hist = state.history.get_cont_entry(moved, m.to());

        pos.make_move(m);
        state.tt->prefetch(pos.hash());
        state.nodes++;

        const bool gives_check = pos.is_in_check();
        if (extension == 0 && can_extend && (push_7th || (depth < SE_MIN_DEPTH && gives_check && (PvNode || moves_played == 1))))
            extension = 1;
        const Ply new_depth = depth - 1 + extension;
        Score score;

        if (moves_played == 1)
        {
            score = neg(
                negamax<PvNode>(pos, new_depth, ply + 1, neg(beta), neg(alpha), true, PvNode ? false : !cut_node, state, ss + 1)
            );
        }
        else
        {
            Ply r = 0;
            if (can_lmr && extension == 0)
            {
                if (is_quiet)
                {
                    r = lmr_quiet_reduction(depth, moves_played);

                    if constexpr (PvNode) r -= 1;
                    if (!improving) r += 1;
                    if (cut_node) r += 1;
                    if (tt_capture) r += 1;
                    if (m == killer1 || m == killer2) r -= 1;
                    if (gives_check) r -= 1;

                    r -= hist_score / LMR_QUIET_HIST_DIVISOR;
                }
                else if constexpr (!PvNode)
                {
                    if (!gives_check)
                    {
                        r = lmr_capture_reduction(depth, moves_played);

                        if (!is_good_capture)
                        {
                            r += 1;
                            if (cut_node) r += 1;
                        }
                        if (!improving) r += 1;

                        r -= cap_hist / LMR_CAPTURE_HIST_DIVISOR;
                    }
                }
            }

            const Ply reduced_depth = (r > 0) ? std::max<Ply>(1, new_depth - r) : new_depth;

            score = neg(negamax<false>(pos, reduced_depth, ply + 1, neg(alpha + 1), neg(alpha), true, true, state, ss + 1));

            if (score > alpha && reduced_depth < new_depth)
                score = neg(negamax<false>(pos, new_depth, ply + 1, neg(alpha + 1), neg(alpha), true, !cut_node, state, ss + 1));

            if constexpr (PvNode)
            {
                if (score > alpha && score < beta)
                    score = neg(negamax<true>(pos, new_depth, ply + 1, neg(beta), neg(alpha), true, false, state, ss + 1));
            }
        }

        pos.unmake_move(m);

        if (state.should_stop()) return 0;

        if (score > best_score)
        {
            best_score = score;
            if (score > alpha)
            {
                best_move = m;
                alpha = score;
                if constexpr (PvNode) state.update_pv(ply, m);
                if (alpha >= beta)
                {
                    state.history.update_cutoff(
                        pos, ply, cont_hist, m, quiets_tried.data(), quiets_count, captures_tried.data(), captures_count,
                        search::history_bonus(depth), search::history_malus(depth)
                    );
                    break;
                }
            }
        }

        if (!m.is_tactical())
        {
            if (quiets_count < MAX_MOVES) quiets_tried[quiets_count++] = m;
        }
        else if (m.is_capture())
        {
            if (captures_count < MAX_MOVES) captures_tried[captures_count++] = m;
        }
    }

    if (moves_played == 0)
    {
        if (in_singular) return alpha;
        return in_check ? static_cast<Score>(ply - MATE_VALUE) : 0;
    }

    if (!in_singular)
    {
        const Bound bound = (best_score >= beta)                  ? Bound::LOWER
                            : (PvNode && best_score > orig_alpha) ? Bound::EXACT
                                                                  : Bound::UPPER;
        const Move store_move = (bound == Bound::UPPER) ? Move::NONE : best_move;
        state.tt->store(key, depth, ply, best_score, bound, store_move, static_eval);
    }

    return best_score;
}

RootResult search_root(Position& pos, Ply depth, Score alpha, Score beta, Move prev_best, SearchState& state)
{
    __ASSERT__(alpha < beta);
    state.clear_pv(0);

    const Score orig_alpha = alpha;
    const u64 key = pos.hash();
    Move tt_move = prev_best;
    Score root_static_eval = NO_EVAL;

    const bool in_check = pos.is_in_check();

    TTEntry entry;
    if (state.tt->probe(key, 0, entry))
    {
        root_static_eval = entry.static_eval;
        if (tt_move.is_none()) tt_move = entry.move;
    }
    if (!in_check && root_static_eval == NO_EVAL) root_static_eval = nnue::evaluate(pos);

    SearchStack* ss = state.root_stack();
    ss->static_eval = in_check ? NO_EVAL : root_static_eval;
    ss->excluded_move = Move::NONE;
    ss->double_extensions = 0;

    state.history.killers.clear_ply(1);

    const search::ContHistView cont_hist {
        (ss - 1)->cont_hist,
        (ss - 2)->cont_hist,
        (ss - 4)->cont_hist,
    };

    MovePicker picker(pos, PickerMode::Normal, tt_move, state.history, 0, cont_hist);

    Score best_score = -INF;
    Move best_move = Move::NONE;
    usize moves_played = 0;

    std::array<Move, MAX_MOVES> quiets_tried {};
    usize quiets_count = 0;

    std::array<Move, MAX_MOVES> captures_tried {};
    usize captures_count = 0;

    for (Move m = picker.next(); m.is_valid(); m = picker.next())
    {
        const Piece moved = pos.piece_at(m.from());
        __ASSERT__((ss + 1)->excluded_move.data == 0);

        ss->current_move = m;
        ss->moved_piece = moved;
        ss->cont_hist = state.history.get_cont_entry(moved, m.to());

        const u64 nodes_before = state.nodes;

        pos.make_move(m);
        state.tt->prefetch(pos.hash());
        state.nodes++;
        moves_played++;

        Score score;
        if (moves_played == 1)
        {
            score = neg(negamax<true>(pos, depth - 1, 1, neg(beta), neg(alpha), true, false, state, ss + 1));
        }
        else
        {
            score = neg(negamax<false>(pos, depth - 1, 1, neg(alpha + 1), neg(alpha), true, true, state, ss + 1));
            if (score > alpha && score < beta)
                score = neg(negamax<true>(pos, depth - 1, 1, neg(beta), neg(alpha), true, false, state, ss + 1));
        }

        pos.unmake_move(m);

        state.root_nodes[m.from().as_index()][m.to().as_index()] += state.nodes - nodes_before;

        if (state.should_stop()) return RootResult {best_score, best_move, false};

        if (score > best_score)
        {
            best_score = score;

            if (score > alpha)
            {
                best_move = m;
                alpha = score;
                state.update_pv(0, m);
                if (alpha >= beta)
                {
                    state.history.update_cutoff(
                        pos, 0, cont_hist, m, quiets_tried.data(), quiets_count, captures_tried.data(), captures_count,
                        search::history_bonus(depth), search::history_malus(depth)
                    );
                    break;
                }
            }
        }

        if (!m.is_tactical())
        {
            if (quiets_count < MAX_MOVES) quiets_tried[quiets_count++] = m;
        }
        else if (m.is_capture())
        {
            if (captures_count < MAX_MOVES) captures_tried[captures_count++] = m;
        }
    }

    if (moves_played > 0)
    {
        const Bound bound = (best_score >= beta) ? Bound::LOWER : (best_score > orig_alpha) ? Bound::EXACT : Bound::UPPER;
        const Move store_move = (bound == Bound::UPPER) ? Move::NONE : best_move;
        state.tt->store(key, depth, 0, best_score, bound, store_move, root_static_eval);
    }

    return RootResult {best_score, best_move, moves_played > 0};
}

} // namespace

Ply launch_search(
    Position pos, Ply max_depth, u64 hard_limit_ms, u64 soft_limit_ms, u64 max_nodes, SearchState* state, bool silent,
    bool use_time_mgmt
)
{
    if (!silent) state->output.start();

    state->nodes = 0;
    state->start_time = now_ms();
    state->hard_time_limit_ms = hard_limit_ms;
    state->soft_time_limit_ms = soft_limit_ms;
    state->max_nodes = max_nodes;
    state->check_mask = (hard_limit_ms < 500) ? 511 : 1023;
    state->prepare_search();
    state->tt->new_search();

    // Seed pre-root stack entries from recent game history for continuation history
    SearchStack* root_ss = state->root_stack();
    for (usize k = 1; k <= SearchState::STACK_PAD; ++k)
    {
        if (pos.game_ply() >= k)
        {
            const StateInfo& st = pos.state_at(static_cast<usize>(pos.game_ply()) - (k - 1));
            (root_ss - k)->current_move = st.last_move;
            (root_ss - k)->moved_piece = st.moved_piece;
            (root_ss - k)->cont_hist = state->history.get_cont_entry(st.last_move, st.moved_piece);
        }
    }

    MoveList root_moves;
    generate_legal_moves(pos, root_moves, GenType::All);

    if (root_moves.empty())
    {
        if (!silent)
        {
            state->output.push("bestmove (none)\n");
            state->output.flush();
        }
        return 0;
    }

    constexpr std::array<f64, 11> STABILITY_SCALE {1.35, 1.20, 1.08, 1.00, 0.94, 0.89, 0.85, 0.82, 0.79, 0.77, 0.75};

    Move best_move = root_moves[0];
    state->best_move = best_move;
    Score prev_score = 0;
    i32 best_move_stability = 0;
    Ply highest_depth = 0;

    for (Ply depth = 1; depth <= max_depth; ++depth)
    {
        state->root_depth = depth;
        Score alpha = -INF;
        Score beta = INF;
        i32 delta = ASP_INIT_DELTA;

        if (depth >= ASP_MIN_DEPTH && std::abs(prev_score) < MATE_THRESHOLD - 100)
        {
            alpha = static_cast<Score>(std::max(prev_score - delta, -INF));
            beta = static_cast<Score>(std::min<i32>(prev_score + delta, INF));
        }

        Move iter_best = (depth > 1) ? best_move : Move::NONE;
        Move partial_best = Move::NONE;
        Score partial_score = -INF;
        RootResult res {};
        while (true)
        {
            res = search_root(pos, depth, alpha, beta, iter_best, *state);

            if (!res.completed)
            {
                if (res.best_move.is_valid())
                {
                    partial_best = res.best_move;
                    partial_score = res.score;
                }
                break;
            }

            if (res.score <= alpha && alpha > -INF)
            {
                partial_best = Move::NONE;
                beta = static_cast<Score>((static_cast<i32>(alpha) + static_cast<i32>(beta)) / 2);
                alpha =
                    (delta >= ASP_MAX_DELTA) ? static_cast<Score>(-INF) : static_cast<Score>(std::max<i32>(alpha - delta, -INF));
                delta += delta / 2;
            }
            else if (res.score >= beta && beta < INF)
            {
                if (res.best_move.is_valid())
                {
                    iter_best = res.best_move;
                    partial_best = res.best_move;
                    partial_score = res.score;
                }
                beta = (delta >= ASP_MAX_DELTA) ? static_cast<Score>(INF) : static_cast<Score>(std::min<i32>(beta + delta, INF));
                delta += delta / 2;
            }
            else
            {
                break;
            }
        }

        if (res.completed || (depth == 1 && partial_best.is_valid()))
        {
            const Move prev_iter_best = best_move;
            const Score prev_iter_score = prev_score;

            if (res.best_move.is_valid()) best_move = res.best_move;
            const Score score = res.score;
            prev_score = score;

            if (depth > 1)
            {
                if (best_move == prev_iter_best)
                    best_move_stability = std::min(best_move_stability + 1, 10);
                else
                    best_move_stability = 0;
            }

            if (state->pv_table[0][0] != best_move)
            {
                state->pv_table[0][0] = best_move;
                state->pv_length[0] = 1;
            }
            state->best_move = best_move;

            if (!silent) print_search_info(pos, depth, score, *state);
            highest_depth = depth;

            if (std::abs(score) >= MATE_THRESHOLD)
            {
                const Ply mate_plies = MATE_VALUE - std::abs(score);
                if (depth >= mate_plies) break;
            }

            if (!res.completed) break;

            // Only in real games
            if (use_time_mgmt)
            {
                // When there's one legal move, we let the engine create a real PV before stopping
                if (root_moves.size() == 1 && depth >= 4) break;

                u64 effective_soft_limit = soft_limit_ms;
                if (depth >= 7)
                {
                    const u64 best_nodes = state->root_nodes[best_move.from().as_index()][best_move.to().as_index()];
                    const f64 node_frac = static_cast<f64>(best_nodes) / static_cast<f64>(std::max<u64>(1, state->nodes));
                    const f64 node_scale = (1.50 - node_frac) * 1.35;

                    const f64 stability_scale = STABILITY_SCALE[static_cast<usize>(best_move_stability)];

                    f64 score_scale = 1.0;
                    if (std::abs(score) < MATE_THRESHOLD && std::abs(prev_iter_score) < MATE_THRESHOLD)
                    {
                        const i32 score_drop = static_cast<i32>(prev_iter_score) - static_cast<i32>(score);
                        if (score_drop > 0) score_scale = std::clamp(1.0 + static_cast<f64>(score_drop) / 150.0, 1.0, 1.60);
                    }

                    const f64 total_scale = std::clamp(node_scale * stability_scale * score_scale, 0.45, 2.50);
                    effective_soft_limit = static_cast<u64>(static_cast<f64>(soft_limit_ms) * total_scale);
                    effective_soft_limit = std::min(effective_soft_limit, hard_limit_ms);
                }

                const u64 elapsed = now_ms() - state->start_time;
                if (state->should_stop() || elapsed >= effective_soft_limit) break;
            }
            else
            {
                const u64 elapsed = now_ms() - state->start_time;
                if (state->should_stop() || elapsed >= soft_limit_ms) break;
            }
        }
        else
        {
            if (partial_best.is_valid() && partial_best != best_move)
            {
                best_move = partial_best;
                state->best_move = best_move;
                if (state->pv_table[0][0] != best_move)
                {
                    state->pv_table[0][0] = best_move;
                    state->pv_length[0] = 1;
                }
                if (!silent) print_search_info(pos, depth, partial_score, *state);
            }
            break;
        }
    }

    if (!silent)
    {
        std::string footer = std::format("bestmove {}\n", best_move);

#ifdef NNUE_PROFILE
        auto out = std::back_inserter(footer);
        std::format_to(
            out, "evals: {}, refreshes: {}, steps: {}, rows: {}\n", g_stats.evals, g_stats.refreshes, g_stats.steps, g_stats.rows
        );

        const f64 total = static_cast<f64>(g_t.acc + g_t.l1 + g_t.pair + g_t.tail);
        std::format_to(
            out, "acc: {:.2f}%, l1: {:.2f}%, pair: {:.2f}%, tail: {:.2f}%\n", 100.0 * static_cast<f64>(g_t.acc) / total,
            100.0 * static_cast<f64>(g_t.l1) / total, 100.0 * static_cast<f64>(g_t.pair) / total,
            100.0 * static_cast<f64>(g_t.tail) / total
        );
#endif

        state->output.push(std::move(footer));
        state->output.flush();
    }

    return highest_depth;
}