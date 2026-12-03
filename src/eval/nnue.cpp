#include "nnue.hpp"

#include "evaluator.hpp"
#include "network.hpp"

namespace
{

[[nodiscard]] inline const nnue::ValueNetwork& value_network()
{
    __ASSERT__(VALUE_DATA_SIZE == sizeof(nnue::ValueNetwork));
    return *reinterpret_cast<const nnue::ValueNetwork*>(VALUE_DATA);
}

alignas(64) nnue::Evaluator g_evaluator;
alignas(64) const nnue::PreparedWeights g_prepared = nnue::PreparedWeights::prepare(value_network());

} // namespace

namespace nnue
{

Score evaluate(const Position& pos)
{
#ifdef NNUE_PROFILE
    ++g_stats.evals;
#endif
    return g_evaluator.evaluate(pos, value_network(), g_prepared);
}

} // namespace nnue
