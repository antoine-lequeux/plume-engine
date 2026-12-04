#include "nnue.hpp"

#include "evaluator.hpp"

#ifdef PLUME_RUNTIME_DISPATCH
    #include <cpuid.h>
#else
    #include "evaluator_impl.hpp"
#endif

namespace nnue
{

namespace detail
{

alignas(64) EvaluatorState g_evaluator {};
alignas(64) const PreparedWeights g_prepared = PreparedWeights::prepare(value_network());

} // namespace detail

#ifndef PLUME_RUNTIME_DISPATCH
namespace dispatch
{

Score evaluate_native(const Position& pos)
{
    return evaluate_impl(pos);
}

} // namespace dispatch
#endif

namespace
{

struct SelectedBackend
{
    detail::EvalFn fn;
    const char* name;
};

#ifdef PLUME_RUNTIME_DISPATCH

[[nodiscard]] u64 read_xcr0()
{
    u32 eax = 0;
    u32 edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<u64>(edx) << 32) | static_cast<u64>(eax);
}

[[nodiscard]] SelectedBackend select_backend()
{
    u32 eax = 0;
    u32 ebx = 0;
    u32 ecx = 0;
    u32 edx = 0;

    const u32 max_leaf = __get_cpuid_max(0, nullptr);
    bool osxsave = false;
    bool fma = false;

    if (max_leaf >= 1)
    {
        __cpuid(1, eax, ebx, ecx, edx);
        osxsave = (ecx & (1u << 27)) != 0;
        fma = (ecx & (1u << 12)) != 0;
    }

    const u64 xcr0 = osxsave ? read_xcr0() : 0;
    const bool os_avx = (xcr0 & 0x6u) == 0x6u;
    const bool os_avx512 = (xcr0 & 0xE6u) == 0xE6u;

    bool avx2 = false;
    bool avx_vnni = false;
    bool avx512_base = false;
    bool avx512_vnni = false;

    if (max_leaf >= 7)
    {
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        const u32 max_subleaf = eax;

        avx2 = os_avx && fma && (ebx & (1u << 5)) != 0;

        const bool avx512f = (ebx & (1u << 16)) != 0;
        const bool avx512dq = (ebx & (1u << 17)) != 0;
        const bool avx512bw = (ebx & (1u << 30)) != 0;
        const bool avx512vl = (ebx & (1u << 31)) != 0;
        avx512_base = os_avx512 && avx2 && avx512f && avx512dq && avx512bw && avx512vl;
        avx512_vnni = avx512_base && (ecx & (1u << 11)) != 0;

        if (max_subleaf >= 1)
        {
            __cpuid_count(7, 1, eax, ebx, ecx, edx);
            avx_vnni = avx2 && (eax & (1u << 4)) != 0;
        }
    }

    if (avx512_vnni) return {&dispatch::evaluate_avx512_vnni, "AVX-512 VNNI"};
    if (avx512_base) return {&dispatch::evaluate_avx512, "AVX-512"};
    if (avx_vnni) return {&dispatch::evaluate_avx_vnni, "AVX-VNNI"};
    if (avx2) return {&dispatch::evaluate_avx2, "AVX2"};
    return {&dispatch::evaluate_scalar, "Scalar"};
}

#else

[[nodiscard]] constexpr SelectedBackend select_backend()
{
    #if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    return {&dispatch::evaluate_native, "AVX-512 VNNI (static)"};
    #elif defined(__AVX512F__) && defined(__AVX512BW__)
    return {&dispatch::evaluate_native, "AVX-512 (static)"};
    #elif defined(__AVX2__) && defined(__AVXVNNI__)
    return {&dispatch::evaluate_native, "AVX-VNNI (static)"};
    #elif defined(__AVX2__)
    return {&dispatch::evaluate_native, "AVX2 (static)"};
    #elif defined(__ARM_NEON) || defined(__aarch64__)
    return {&dispatch::evaluate_native, "ARM64/Scalar (static)"};
    #else
    return {&dispatch::evaluate_native, "Scalar (static)"};
    #endif
}

#endif

const SelectedBackend g_selected = select_backend();

} // namespace

namespace detail
{

const EvalFn g_eval_fn = g_selected.fn;

} // namespace detail

std::string_view backend_name()
{
    return g_selected.name;
}

} // namespace nnue
