#include "search.hpp"

#include "chess/defines.hpp"
#include "chess/movegen.hpp"
#include "chess/position.hpp"
#include "eval/hce.hpp"
#include "movepicker.hpp"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <print>
#include <string>

namespace
{

struct RootResult
{
    Score score = -INF;
    Move best_move = Move::NONE;
    bool completed = false;
};

void print_search_info(Position& pos, i32 depth, Score score, const SearchState& state)
{
    const u64 now = now_ms();
    const u64 elapsed = now - state.start_time;
    const u64 nps = elapsed > 0 ? (state.nodes * 1000) / elapsed : 0;

    std::string score_str;
    if (score > MATE_THRESHOLD)
    {
        const i32 plies = std::max(1, MATE_VALUE - score);
        score_str = std::format("mate {}", (plies + 1) / 2);
    }
    else if (score < -MATE_THRESHOLD)
    {
        const i32 plies = std::max(1, score + MATE_VALUE);
        score_str = std::format("mate -{}", (plies + 1) / 2);
    }
    else
    {
        score_str = std::format("cp {}", score);
    }

    std::print("info depth {} score {} nodes {} nps {} time {} pv", depth, score_str, state.nodes, nps, elapsed);

    usize pv_applied = 0;
    const usize pv_len = static_cast<usize>(std::clamp(state.pv_length[0], 0, MAX_PLY));
    for (usize i = 0; i < pv_len; ++i)
    {
        const Move m = state.pv_table[0][i];
        if (pos.game_ply() >= 511 || !m.is_valid() || !is_valid_and_legal(pos, m)) break;

        std::print(" {}", m);
        pos.make_move(m);
        pv_applied += 1;
        if (pos.is_draw()) break;
    }

    while (pv_applied > 0)
    {
        pv_applied -= 1;
        pos.unmake_move(state.pv_table[0][pv_applied]);
    }

    std::println("");
}

Score quiescence(Position& pos, Ply ply, Score alpha, Score beta, SearchState& state)
{
    if (state.should_stop()) return 0;
    if (pos.is_draw()) return 0;
    if (ply >= MAX_PLY) return hce::evaluate(pos);

    const bool in_check = pos.is_in_check();

    Score best_score = -INF;

    if (!in_check)
    {
        const Score stand_pat = hce::evaluate(pos);
        if (stand_pat >= beta) return stand_pat;

        best_score = stand_pat;
        if (stand_pat > alpha) alpha = stand_pat;
    }

    MoveList list;
    generate_legal_moves(pos, list, in_check ? GenType::All : GenType::Captures);

    if (list.empty())
    {
        if (in_check) return static_cast<Score>(-MATE_VALUE + ply);
        return best_score;
    }

    MovePicker picker(pos, list, in_check ? PickerMode::Normal : PickerMode::Quiescence);

    for (Move m = picker.next(); m.is_valid(); m = picker.next())
    {
        pos.make_move(m);
        state.nodes++;

        const Score score =
            static_cast<Score>(-quiescence(pos, ply + 1, static_cast<Score>(-beta), static_cast<Score>(-alpha), state));

        pos.unmake_move(m);

        if (state.should_stop()) return 0;

        if (score > best_score)
        {
            best_score = score;
            if (score > alpha)
            {
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }

    return best_score;
}

Score negamax(Position& pos, i32 depth, Ply ply, Score alpha, Score beta, SearchState& state)
{
    if (state.should_stop() || state.nodes >= state.max_nodes) return 0;

    state.clear_pv(ply);

    if (pos.is_draw()) return 0;
    if (ply >= MAX_PLY) return hce::evaluate(pos);
    if (depth <= 0) return quiescence(pos, ply, alpha, beta, state);

    MoveList list;
    generate_legal_moves(pos, list, GenType::All);

    if (list.empty())
    {
        if (pos.is_in_check()) return static_cast<Score>(-MATE_VALUE + ply);
        return 0;
    }

    MovePicker picker(pos, list, PickerMode::Normal);

    Score best_score = -INF;

    for (Move m = picker.next(); m.is_valid(); m = picker.next())
    {
        pos.make_move(m);
        state.nodes++;

        const Score score =
            static_cast<Score>(-negamax(pos, depth - 1, ply + 1, static_cast<Score>(-beta), static_cast<Score>(-alpha), state));

        pos.unmake_move(m);

        if (state.should_stop()) return 0;

        if (score > best_score)
        {
            best_score = score;
            if (score > alpha)
            {
                alpha = score;
                state.update_pv(ply, m);
                if (alpha >= beta) break;
            }
        }
    }

    return best_score;
}

RootResult search_root(Position& pos, i32 depth, Score alpha, Score beta, Move prev_best, SearchState& state)
{
    state.clear_pv(0);

    MoveList list;
    generate_legal_moves(pos, list, GenType::All);
    if (list.empty()) return RootResult {-INF, Move::NONE, false};

    MovePicker picker(pos, list, PickerMode::Normal, prev_best);

    Score best_score = -INF;
    Move best_move = Move::NONE;
    usize moves_played = 0;

    for (Move m = picker.next(); m.is_valid(); m = picker.next())
    {
        pos.make_move(m);
        state.nodes++;
        moves_played++;

        const Score score =
            static_cast<Score>(-negamax(pos, depth - 1, 1, static_cast<Score>(-beta), static_cast<Score>(-alpha), state));

        pos.unmake_move(m);

        if (state.should_stop() || state.nodes >= state.max_nodes) return RootResult {best_score, best_move, false};

        if (score > best_score)
        {
            best_score = score;

            if (score > alpha)
            {
                best_move = m;
                alpha = score;
                state.update_pv(0, m);
                if (alpha >= beta) break;
            }
        }
    }

    return RootResult {best_score, best_move, moves_played > 0};
}

} // namespace

void launch_search(
    Position pos, i32 max_depth, u64 hard_limit_ms, u64 soft_limit_ms, u64 max_nodes, SearchState* state, bool silent
)
{
    state->nodes = 0;
    state->start_time = now_ms();
    state->hard_time_limit_ms = hard_limit_ms;
    state->soft_time_limit_ms = soft_limit_ms;
    state->max_nodes = max_nodes;
    state->check_mask = (hard_limit_ms < 500) ? 511 : 1023;
    state->reset();

    MoveList root_moves;
    generate_legal_moves(pos, root_moves, GenType::All);

    if (root_moves.empty())
    {
        if (!silent) std::println("bestmove (none)");
        return;
    }

    Move best_move = root_moves[0];

    for (i32 depth = 1; depth <= max_depth; ++depth)
    {
        const Move prev_best = (depth > 1) ? best_move : Move::NONE;
        const RootResult res = search_root(pos, depth, -INF, INF, prev_best, *state);

        if (res.completed || (depth == 1 && res.best_move.is_valid()))
        {
            best_move = res.best_move;
            const Score score = res.score;

            if (state->pv_table[0][0] != best_move)
            {
                state->pv_table[0][0] = best_move;
                state->pv_length[0] = 1;
            }

            if (!silent) print_search_info(pos, depth, score, *state);

            if (std::abs(score) >= MATE_THRESHOLD)
            {
                const i32 mate_plies = MATE_VALUE - std::abs(score);
                if (depth >= mate_plies) break;
            }

            if (!res.completed) break;

            const u64 elapsed = now_ms() - state->start_time;
            if (state->should_stop() || elapsed >= soft_limit_ms) break;
        }
        else
        {
            break;
        }
    }

    if (!silent) std::println("bestmove {}", best_move);
}