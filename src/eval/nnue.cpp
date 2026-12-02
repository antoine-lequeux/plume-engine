#include "nnue.hpp"

#include "evaluator.hpp"
#include "network.hpp"

namespace
{

alignas(64) nnue::Evaluator g_evaluator;

[[nodiscard]] inline const nnue::ValueNetwork& value_network()
{
    __ASSERT__(VALUE_DATA_SIZE == sizeof(nnue::ValueNetwork));
    return *reinterpret_cast<const nnue::ValueNetwork*>(VALUE_DATA);
}

} // namespace

namespace nnue
{

Score evaluate(const Position& pos)
{
    ++g_stats.evals;
    return g_evaluator.evaluate(pos, value_network());
}

} // namespace nnue
