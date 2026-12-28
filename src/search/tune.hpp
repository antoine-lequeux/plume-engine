#pragma once

#include "chess/defines.hpp"

#include <algorithm>
#include <array>

#ifdef TUNING
    #include <print>
    #include <string>
    #include <vector>
#endif

namespace tune
{
#ifdef TUNING

struct TunableParam
{
    std::string name;
    i32* ptr;
    i32 min, max, step;
};

inline std::vector<TunableParam>& tunable_registry()
{
    static std::vector<TunableParam> registry;
    return registry;
}

struct TunableRegistrar
{
    TunableRegistrar(const std::string& name, i32* ptr, i32 value, i32 min, i32 max, i32 step)
    {
        *ptr = value;
        tunable_registry().push_back({name, ptr, min, max, step});
    }
};

    #define TUNABLE_PARAM_ON(type, name, value, min, max, step)                                                                  \
        inline type name = value;                                                                                                \
        inline TunableRegistrar name##_registrar(#name, &name, value, min, max, step);

    #define TUNABLE_PARAM_OFF(type, name, value, min, max, step) inline constexpr type name = value;

inline void print_config_json()
{
    std::println("{{");
    const auto& registry = tunable_registry();
    for (usize i = 0; i < registry.size(); ++i)
    {
        const auto& p = registry[i];

        std::print(
            "  \"{}\": {{\"default\": {}, \"min\": {}, \"max\": {}, \"step\": {}}}{}\n", p.name, *p.ptr, p.min, p.max, p.step,
            (i < registry.size() - 1) ? "," : ""
        );
    }
    std::println("}}");
}
#else
    #define TUNABLE_PARAM_ON(type, name, value, min, max, step) inline constexpr type name = value;
    #define TUNABLE_PARAM_OFF(type, name, value, min, max, step) inline constexpr type name = value;
#endif

// RFP
TUNABLE_PARAM_OFF(Ply, RFP_MAX_DEPTH, 6, 3, 10, 1)
TUNABLE_PARAM_ON(i32, RFP_MARGIN_PER_DEPTH, 63, 40, 160, 8)
TUNABLE_PARAM_ON(i32, RFP_IMPROVING_MARGIN, 60, 0, 120, 8)

// Razoring
TUNABLE_PARAM_OFF(Ply, RAZOR_MAX_DEPTH, 3, 1, 5, 1)
TUNABLE_PARAM_ON(i32, RAZOR_BASE_MARGIN, 323, 150, 650, 30)
TUNABLE_PARAM_ON(i32, RAZOR_MARGIN_QUAD, 304, 120, 550, 25)

// FP
TUNABLE_PARAM_OFF(Ply, FP_MAX_DEPTH, 6, 3, 10, 1)
TUNABLE_PARAM_ON(i32, FP_BASE_MARGIN, 99, 20, 220, 15)
TUNABLE_PARAM_ON(i32, FP_MARGIN_PER_DEPTH, 86, 30, 160, 10)
TUNABLE_PARAM_ON(i32, FP_IMPROVING_MARGIN, 50, 0, 120, 8)

// LMP
TUNABLE_PARAM_OFF(Ply, LMP_MAX_DEPTH, 7, 3, 10, 1)
TUNABLE_PARAM_OFF(Ply, LMP_BASE_MOVES, 3, 1, 8, 1)

// Quiet history pruning
TUNABLE_PARAM_OFF(Ply, HIST_PRUNE_MAX_DEPTH, 4, 2, 7, 1)
TUNABLE_PARAM_ON(i32, HIST_PRUNE_MARGIN, 2488, 1000, 5000, 250)

// History bonus and malus
TUNABLE_PARAM_ON(i32, HIST_BONUS_MUL, 170, 50, 400, 20)
TUNABLE_PARAM_ON(i32, HIST_BONUS_OFF, 90, 0, 300, 20)
TUNABLE_PARAM_ON(i32, HIST_BONUS_MAX, 2000, 600, 4000, 150)
TUNABLE_PARAM_ON(i32, HIST_MALUS_MUL, 170, 50, 400, 20)
TUNABLE_PARAM_ON(i32, HIST_MALUS_OFF, 90, 0, 300, 20)
TUNABLE_PARAM_ON(i32, HIST_MALUS_MAX, 1500, 400, 3500, 150)

// Main search SEE pruning
TUNABLE_PARAM_OFF(Ply, SEE_QUIET_MAX_DEPTH, 6, 3, 9, 1)
TUNABLE_PARAM_ON(i32, SEE_QUIET_MARGIN, 23, 10, 55, 3)
TUNABLE_PARAM_OFF(Ply, SEE_CAPTURE_MAX_DEPTH, 8, 4, 12, 1)
TUNABLE_PARAM_ON(i32, SEE_CAPTURE_MARGIN, 110, 50, 200, 10)

// QSearch delta pruning
inline constexpr PieceTypeArray<Score> DELTA_PIECE_VALUES {
    135,  // PAWN
    480,  // KNIGHT
    490,  // BISHOP
    820,  // ROOK
    1420, // QUEEN
    0     // KING
};
TUNABLE_PARAM_ON(i32, QS_DELTA_MARGIN, 206, 80, 400, 20)
TUNABLE_PARAM_ON(i32, QS_BIG_DELTA, 1625, 1300, 2100, 50)

// NMP
TUNABLE_PARAM_OFF(Ply, NMP_MIN_DEPTH, 3, 2, 5, 1)
TUNABLE_PARAM_OFF(Ply, NMP_BASE_REDUCTION, 3, 2, 5, 1)
TUNABLE_PARAM_OFF(Ply, NMP_DEPTH_DIVISOR, 3, 2, 6, 1)
TUNABLE_PARAM_ON(i32, NMP_EVAL_DIVISOR, 190, 80, 400, 20)
TUNABLE_PARAM_OFF(Ply, NMP_MAX_EVAL_REDUCTION, 3, 1, 5, 1)
TUNABLE_PARAM_OFF(Ply, NMP_VERIFICATION_MIN_DEPTH, 12, 8, 16, 1)

// ProbCut
TUNABLE_PARAM_OFF(Ply, PROBCUT_MIN_DEPTH, 5, 4, 8, 1)
TUNABLE_PARAM_OFF(Ply, PROBCUT_REDUCTION, 3, 2, 5, 1)
TUNABLE_PARAM_ON(i32, PROBCUT_MARGIN, 150, 80, 300, 15)
TUNABLE_PARAM_ON(i32, PROBCUT_IMPROVING_MARGIN, 40, 0, 100, 8)

// IIR
TUNABLE_PARAM_OFF(Ply, IIR_MIN_DEPTH, 4, 3, 7, 1)

// Aspiration windows
TUNABLE_PARAM_OFF(Ply, ASP_MIN_DEPTH, 8, 4, 12, 1)
TUNABLE_PARAM_ON(i32, ASP_INIT_DELTA, 17, 10, 60, 4)
TUNABLE_PARAM_OFF(i32, ASP_MAX_DELTA, 400, 200, 1000, 50)

// Singular extensions and multi-cut
TUNABLE_PARAM_OFF(Ply, SE_MIN_DEPTH, 8, 5, 12, 1)
TUNABLE_PARAM_OFF(i32, SE_MARGIN_MULT, 3, 1, 6, 1)
TUNABLE_PARAM_ON(i32, SE_DOUBLE_MARGIN, 28, 15, 100, 6)
TUNABLE_PARAM_OFF(i32, SE_MAX_DOUBLE_EXT, 5, 2, 10, 1)

// LMR
inline constexpr usize LMR_TABLE_SIZE = 64;
TUNABLE_PARAM_OFF(Ply, LMR_MIN_DEPTH, 3, 2, 5, 1)
TUNABLE_PARAM_OFF(i32, LMR_PV_FULL_MOVES, 3, 1, 6, 1)
TUNABLE_PARAM_OFF(i32, LMR_NON_PV_FULL_MOVES, 1, 1, 4, 1)
TUNABLE_PARAM_ON(i32, LMR_QUIET_BASE, 67, 20, 160, 10)
TUNABLE_PARAM_ON(i32, LMR_QUIET_DIVISOR, 212, 140, 360, 15)
TUNABLE_PARAM_ON(i32, LMR_CAPTURE_BASE, 21, 0, 100, 8)
TUNABLE_PARAM_ON(i32, LMR_CAPTURE_DIVISOR, 357, 200, 550, 20)
TUNABLE_PARAM_ON(i32, LMR_QUIET_HIST_DIVISOR, 8128, 4096, 14336, 512)
TUNABLE_PARAM_ON(i32, LMR_CAPTURE_HIST_DIVISOR, 5479, 2048, 12288, 512)

#undef TUNABLE_PARAM_ON
#undef TUNABLE_PARAM_OFF

using LMRTable = std::array<std::array<Ply, LMR_TABLE_SIZE>, LMR_TABLE_SIZE>;

[[nodiscard]] constexpr f64 const_log(f64 x)
{
    if (x <= 1.0) return 0.0;

    i32 k = 0;
    while (x >= 2.0)
    {
        x *= 0.5;
        ++k;
    }

    const f64 y = (x - 1.0) / (x + 1.0);
    const f64 y2 = y * y;
    f64 term = y;
    f64 sum = 0.0;
    for (i32 n = 1; n <= 29; n += 2)
    {
        sum += term / static_cast<f64>(n);
        term *= y2;
    }

    constexpr f64 LN2 = 0.693147180559945309417232121458176568;
    return 2.0 * sum + static_cast<f64>(k) * LN2;
}

[[nodiscard]] constexpr LMRTable compute_lmr_table(i32 base_x100, i32 divisor_x100)
{
    LMRTable table {};
    const f64 base = static_cast<f64>(base_x100) / 100.0;
    const f64 divisor = static_cast<f64>(divisor_x100) / 100.0;

    for (usize d = 1; d < LMR_TABLE_SIZE; ++d)
    {
        const f64 log_d = const_log(static_cast<f64>(d));
        for (usize m = 1; m < LMR_TABLE_SIZE; ++m)
        {
            const f64 r = base + (log_d * const_log(static_cast<f64>(m))) / divisor;
            table[d][m] = static_cast<Ply>(r);
        }
    }
    return table;
}

#ifdef TUNING
inline LMRTable LMR_QUIET_TABLE = compute_lmr_table(LMR_QUIET_BASE, LMR_QUIET_DIVISOR);
inline LMRTable LMR_CAPTURE_TABLE = compute_lmr_table(LMR_CAPTURE_BASE, LMR_CAPTURE_DIVISOR);

inline void update_lmr_tables()
{
    LMR_QUIET_TABLE = compute_lmr_table(LMR_QUIET_BASE, LMR_QUIET_DIVISOR);
    LMR_CAPTURE_TABLE = compute_lmr_table(LMR_CAPTURE_BASE, LMR_CAPTURE_DIVISOR);
}
#else
inline constexpr LMRTable LMR_QUIET_TABLE = compute_lmr_table(LMR_QUIET_BASE, LMR_QUIET_DIVISOR);
inline constexpr LMRTable LMR_CAPTURE_TABLE = compute_lmr_table(LMR_CAPTURE_BASE, LMR_CAPTURE_DIVISOR);
#endif

[[nodiscard]] inline Ply lmr_quiet_reduction(Ply depth, usize moves_played)
{
    const usize d = std::clamp<usize>(static_cast<usize>(depth), 1, LMR_TABLE_SIZE - 1);
    const usize m = std::clamp<usize>(moves_played, 1, LMR_TABLE_SIZE - 1);
    return LMR_QUIET_TABLE[d][m];
}

[[nodiscard]] inline Ply lmr_capture_reduction(Ply depth, usize moves_played)
{
    const usize d = std::clamp<usize>(static_cast<usize>(depth), 1, LMR_TABLE_SIZE - 1);
    const usize m = std::clamp<usize>(moves_played, 1, LMR_TABLE_SIZE - 1);
    return LMR_CAPTURE_TABLE[d][m];
}

} // namespace tune
