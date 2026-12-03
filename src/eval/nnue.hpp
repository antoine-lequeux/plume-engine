#pragma once

#include "chess/position.hpp"

namespace nnue
{

[[nodiscard]] Score evaluate(const Position& pos);

} // namespace nnue

#ifdef NNUE_PROFILE

struct NnueStats
{
    u64 evals, refreshes, steps, acc, rows;
} inline g_stats;

struct StageTimes
{
    u64 acc = 0, pair = 0, l1 = 0, tail = 0;
} inline g_t;

#endif