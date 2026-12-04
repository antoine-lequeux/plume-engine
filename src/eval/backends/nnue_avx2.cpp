#define PLUME_OP_NAMESPACE op_avx2
#include "eval/evaluator_impl.hpp"

namespace nnue::dispatch
{

Score evaluate_avx2(const Position& pos)
{
    return evaluate_impl(pos);
}

} // namespace nnue::dispatch
