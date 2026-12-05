#pragma once

#include "chess/position.hpp"

#include <string_view>

namespace nnue
{

namespace detail
{

using EvalFn = Score (*)(const Position&);
extern const EvalFn g_eval_fn;

} // namespace detail

[[nodiscard]] inline Score evaluate(const Position& pos)
{
    return detail::g_eval_fn(pos);
}

[[nodiscard]] std::string_view backend_name();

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
