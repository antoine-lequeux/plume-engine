#define PLUME_OP_NAMESPACE op_scalar
#include "eval/evaluator_impl.hpp"

namespace nnue::dispatch
{

Score evaluate_scalar(const Position& pos)
{
    return evaluate_impl(pos);
}

} // namespace nnue::dispatch
