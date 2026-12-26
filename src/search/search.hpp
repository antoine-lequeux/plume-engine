#pragma once

#include "chess/position.hpp"
#include "history.hpp"
#include "tt.hpp"
#include "utils/output.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>

inline u64 now_ms()
{
    const auto now = std::chrono::steady_clock::now();
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count());
}

struct SearchStack
{
    Score static_eval = NO_EVAL;
    Move current_move = Move::NONE;
    Move excluded_move = Move::NONE;
    Piece moved_piece = Piece::NONE;
    search::PieceToHistory* cont_hist = nullptr;
    i32 double_extensions = 0;
};

struct SearchState
{
    static constexpr usize STACK_PAD = 4;

    u64 nodes = 0;
    u64 start_time = 0;
    u64 hard_time_limit_ms = 1e12;
    u64 soft_time_limit_ms = 1e12;
    u64 max_nodes = 1e12;
    u32 check_mask = 1023;
    std::atomic_bool* stop = nullptr;

    TranspositionTable* tt = nullptr;
    search::History history {};
    std::array<SearchStack, MAX_PLY + STACK_PAD + 2> stack {};

    std::array<std::array<Move, MAX_PLY>, MAX_PLY> pv_table {};
    std::array<i32, MAX_PLY> pv_length {};
    std::array<std::array<u64, 64>, 64> root_nodes {};

    Move best_move = Move::NONE;
    Ply root_depth = 0;

    AsyncOutput output {};

    [[nodiscard]] SearchStack* root_stack() { return stack.data() + STACK_PAD; }

    void update_pv(Ply ply, Move m)
    {
        if (ply < 0 || ply >= MAX_PLY) return;

        const usize u_ply = static_cast<usize>(ply);
        pv_table[u_ply][0] = m;

        const Ply next_ply = ply + 1;
        if (next_ply >= MAX_PLY)
        {
            pv_length[u_ply] = 1;
            return;
        }

        const usize u_next = static_cast<usize>(next_ply);
        const i32 child_len = std::clamp(pv_length[u_next], 0, MAX_PLY - next_ply);
        std::copy_n(pv_table[u_next].begin(), child_len, pv_table[u_ply].begin() + 1);
        pv_length[u_ply] = child_len + 1;
    }

    void clear_pv(Ply ply)
    {
        if (ply >= 0 && ply < MAX_PLY)
        {
            const usize u_ply = static_cast<usize>(ply);
            pv_length[u_ply] = 0;
            pv_table[u_ply][0] = Move::NONE;
        }
    }

    // Full game reset
    void reset()
    {
        pv_length.fill(0);
        for (auto& row : pv_table) row.fill(Move::NONE);
        for (auto& row : root_nodes) row.fill(0);
        stack.fill(SearchStack {});
        history.clear();
    }

    // Preparation for a new search
    void prepare_search()
    {
        pv_length.fill(0);
        for (auto& row : pv_table) row.fill(Move::NONE);
        for (auto& row : root_nodes) row.fill(0);
        stack.fill(SearchStack {});
        history.clear_killers();
        history.age();
    }

    [[nodiscard]] bool should_stop()
    {
        __ASSERT__(stop != nullptr);
        if (stop->load(std::memory_order_relaxed)) return true;

        if (nodes >= max_nodes)
        {
            stop->store(true, std::memory_order_relaxed);
            return true;
        }

        if ((nodes & check_mask) == 0)
        {
            if (now_ms() - start_time >= hard_time_limit_ms)
            {
                stop->store(true, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }
};

Ply launch_search(
    Position pos, Ply max_depth, u64 hard_time_limit_ms, u64 soft_time_limit_ms, u64 max_nodes, SearchState* state,
    bool silent = false, bool use_time_mgmt = false
);
