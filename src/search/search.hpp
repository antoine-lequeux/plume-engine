#pragma once

#include "chess/position.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>

constexpr Score INF = 12000;
constexpr Score MATE_VALUE = 11000;
constexpr Score MATE_THRESHOLD = MATE_VALUE - 1000;
constexpr Score NO_EVAL = 12002;
constexpr Ply MAX_PLY = 128;

inline u64 now_ms()
{
    const auto now = std::chrono::steady_clock::now();
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count());
}

struct SearchState
{
    u64 nodes = 0;
    u64 start_time = 0;
    u64 hard_time_limit_ms = 1e12;
    u64 soft_time_limit_ms = 1e12;
    u64 max_nodes = 1e12;
    u32 check_mask = 1023;
    std::atomic_bool* stop = nullptr;

    std::array<std::array<Move, MAX_PLY>, MAX_PLY> pv_table {};
    std::array<i32, MAX_PLY> pv_length {};

    void update_pv(Ply ply, Move m)
    {
        if (ply < 0 || ply >= MAX_PLY) return;

        const usize p = static_cast<usize>(ply);
        pv_table[p][0] = m;

        const Ply next_ply = ply + 1;
        if (next_ply >= MAX_PLY)
        {
            pv_length[p] = 1;
            return;
        }

        const usize np = static_cast<usize>(next_ply);
        const i32 child_len = std::clamp(pv_length[np], 0, MAX_PLY - next_ply);
        std::copy_n(pv_table[np].begin(), child_len, pv_table[p].begin() + 1);
        pv_length[p] = child_len + 1;
    }

    void clear_pv(Ply ply)
    {
        if (ply >= 0 && ply < MAX_PLY)
        {
            const usize p = static_cast<usize>(ply);
            pv_length[p] = 0;
            pv_table[p][0] = Move::NONE;
        }
    }

    void reset()
    {
        pv_length.fill(0);
        for (auto& row : pv_table) row.fill(Move::NONE);
    }

    [[nodiscard]] bool should_stop()
    {
        if (stop && stop->load(std::memory_order_relaxed)) return true;

        if (nodes >= max_nodes)
        {
            if (stop) stop->store(true, std::memory_order_relaxed);
            return true;
        }

        if ((nodes & check_mask) == 0)
        {
            if (now_ms() - start_time >= hard_time_limit_ms)
            {
                if (stop) stop->store(true, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }
};

void launch_search(
    Position pos, i32 max_depth, u64 hard_time_limit_ms, u64 soft_time_limit_ms, u64 max_nodes, SearchState* state,
    bool silent = false
);
