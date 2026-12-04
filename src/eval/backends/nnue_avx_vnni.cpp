#define PLUME_OP_NAMESPACE op_avx_vnni
#include "eval/evaluator_impl.hpp"

namespace nnue::dispatch
{

Score evaluate_avx_vnni(const Position& pos)
{
    return evaluate_impl(pos);
}

} // namespace nnue::dispatch
