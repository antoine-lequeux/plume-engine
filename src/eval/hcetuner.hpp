#pragma once

#include "eval.hpp"

#include <algorithm>
#include <barrier>
#include <cmath>
#include <fstream>
#include <print>
#include <thread>
#include <vector>

inline constexpr f32 TUNER_SCALE = 300.0f;
inline constexpr f64 TARGET_EVAL_K = 220.0; // Fixed output sigmoid scale
inline constexpr f32 WDL_WEIGHT = 0.15f;

// 2 bytes:
//   bits 0..9 = param index (0..1023)
//   bits 10..15 = signed coeff (-32..+31)
struct PackedFeature
{
    u16 data;

    [[nodiscard]] static constexpr PackedFeature make(u16 idx, i8 coeff)
    {
        return PackedFeature {
            static_cast<u16>((static_cast<u32>(idx) & 0x3FFu) | (static_cast<u32>(static_cast<u8>(coeff)) << 10u))
        };
    }
    [[nodiscard]] constexpr u16 index() const { return data & 0x3FFu; }
    [[nodiscard]] constexpr i32 coeff() const { return static_cast<i16>(data) >> 10; }
};
static_assert(sizeof(PackedFeature) == 2);

// 4 bytes per position
struct TunerSample
{
    u16 target_u16; // [0.0, 1.0] quantized to 0..65535
    u8 phase_scale; // bits 0..4 = phase (0..24), bits 5..7 = eg_scale_idx (0..7)
    u8 num_features;

    [[nodiscard]] constexpr f32 target() const { return static_cast<f32>(target_u16) * (1.0f / 65535.0f); }
    [[nodiscard]] constexpr u8 phase() const { return phase_scale & 0x1Fu; }
    [[nodiscard]] constexpr f32 eg_scale() const
    {
        return static_cast<f32>(EG_SCALE_LEVELS[phase_scale >> 5u]) * (1.0f / 128.0f);
    }
};
static_assert(sizeof(TunerSample) == 4);

struct alignas(8) TuneWeight
{
    f32 mg = 0.0f;
    f32 eg = 0.0f;
};

struct alignas(16) TuneGrad
{
    f64 mg = 0.0;
    f64 eg = 0.0;
};

struct ThreadShard
{
    std::vector<TunerSample> samples;
    std::vector<PackedFeature> features;
    std::vector<TunerSample> val_samples;
    std::vector<PackedFeature> val_features;
};

[[nodiscard]] inline f32 tuner_sigmoid(f32 x)
{
    return 1.0f / (1.0f + std::exp(-x * (1.0f / TUNER_SCALE)));
}

[[nodiscard]] inline EvalWeights
build_canonical_weights(const std::vector<TuneGrad>& w_raw, const std::vector<f64>& freq_mg, const std::vector<f64>& freq_eg)
{
    const EvalWeights dummy {};
    const i32* base_ptr = reinterpret_cast<const i32*>(&dummy);
    auto idx_of = [&](const i32& field) -> usize { return static_cast<usize>(&field - base_ptr); };

    // Compute raw middlegame pawn value across all valid pawn squares (8..55)
    // weighted by empirical occurrence frequency in the dataset
    const usize pawn_pst_base = idx_of(dummy.pst[PieceType::PAWN][Square(0)]);
    f64 w_pawn_mg_num = 0.0, w_pawn_mg_den = 0.0;
    for (usize sq = 8; sq < 56; ++sq)
    {
        const f64 f = std::max(1.0, freq_mg[pawn_pst_base + sq]);
        w_pawn_mg_num += f * w_raw[pawn_pst_base + sq].mg;
        w_pawn_mg_den += f;
    }
    const f64 raw_pawn_mg = w_pawn_mg_num / w_pawn_mg_den;
    const f64 cp_scale = TARGET_EVAL_K / static_cast<f64>(TUNER_SCALE);
    std::println("");
    std::println("Raw pawn MG    : {:.5f} (at K={:.0f})", raw_pawn_mg, static_cast<f64>(TUNER_SCALE));
    std::println("Centipawn scale: {:.8f} (at target K={:.0f})", cp_scale, TARGET_EVAL_K);

    // Quantize all parameters to i16 centipawns
    std::vector<i16> mg(NUM_EVAL_PARAMS, 0);
    std::vector<i16> eg(NUM_EVAL_PARAMS, 0);
    for (usize p = 0; p < NUM_EVAL_PARAMS; ++p)
    {
        mg[p] = static_cast<i16>(std::clamp(std::round(w_raw[p].mg * cp_scale), -32000.0, 32000.0));
        eg[p] = static_cast<i16>(std::clamp(std::round(w_raw[p].eg * cp_scale), -32000.0, 32000.0));
    }

    for (usize p = 0; p < 6; ++p) mg[p] = eg[p] = 0;

    auto shift_weighted_mean = [&](const i32* arr, usize count, usize start_off = 0) -> std::pair<i16, i16> {
        f64 num_mg = 0.0, den_mg = 0.0;
        f64 num_eg = 0.0, den_eg = 0.0;
        const usize base = idx_of(arr[0]);
        for (usize i = start_off; i < start_off + count; ++i)
        {
            const f64 fm = std::max(1.0, freq_mg[base + i]);
            const f64 fe = std::max(1.0, freq_eg[base + i]);
            num_mg += fm * static_cast<f64>(mg[base + i]);
            den_mg += fm;
            num_eg += fe * static_cast<f64>(eg[base + i]);
            den_eg += fe;
        }
        const i16 avg_mg = static_cast<i16>(std::lround(num_mg / den_mg));
        const i16 avg_eg = static_cast<i16>(std::lround(num_eg / den_eg));
        for (usize i = start_off; i < start_off + count; ++i)
        {
            mg[base + i] = static_cast<i16>(mg[base + i] - avg_mg);
            eg[base + i] = static_cast<i16>(eg[base + i] - avg_eg);
        }
        return {avg_mg, avg_eg};
    };

    auto add_to_mat = [&](PieceType pt, std::pair<i16, i16> delta) {
        const usize mat_idx = idx_of(dummy.material[pt]);
        mg[mat_idx] = static_cast<i16>(mg[mat_idx] + delta.first);
        eg[mat_idx] = static_cast<i16>(eg[mat_idx] + delta.second);
    };

    // Extract frequency-weighted material from valid pawn squares (8..55) and set ranks 1 and 8 to 0
    add_to_mat(PieceType::PAWN, shift_weighted_mean(&dummy.pst[PieceType::PAWN][Square(0)], 48, 8));
    for (usize sq = 0; sq < 8; ++sq)
    {
        mg[pawn_pst_base + sq] = eg[pawn_pst_base + sq] = 0;
        mg[pawn_pst_base + 56 + sq] = eg[pawn_pst_base + 56 + sq] = 0;
    }

    // Set unreachable pawn structure entries to 0
    {
        auto zero_idx = [&](const i32& field) {
            const usize idx = idx_of(field);
            mg[idx] = eg[idx] = 0;
        };

        // Non-passed phalanx: ranks 1..5 (0, 6, 7 unreachable)
        zero_idx(dummy.phalanx_pawn[0]);
        zero_idx(dummy.phalanx_pawn[6]);
        zero_idx(dummy.phalanx_pawn[7]);

        // Non-passed supported: ranks 2..5 (0, 1, 6, 7 unreachable)
        for (usize i = 0; i < 2; ++i)
        {
            zero_idx(dummy.supported_pawn[i][0]);
            zero_idx(dummy.supported_pawn[i][1]);
            zero_idx(dummy.supported_pawn[i][6]);
            zero_idx(dummy.supported_pawn[i][7]);

            // Candidate passed: ranks 1..5 (0, 6, 7 unreachable)
            zero_idx(dummy.candidate_passed[i][0]);
            zero_idx(dummy.candidate_passed[i][6]);
            zero_idx(dummy.candidate_passed[i][7]);
        }

        // Passed pawns: ranks 1..6 (0, 7 unreachable)
        for (usize s = 0; s < 5; ++s)
        {
            zero_idx(dummy.passed_pawn[s][0]);
            zero_idx(dummy.passed_pawn[s][7]);
        }

        // Passed connected: [0]=phalanx_only (1..6), [1..2]=supported (2..6)
        zero_idx(dummy.passed_connected[0][0]);
        zero_idx(dummy.passed_connected[0][7]);
        for (usize i = 1; i < 3; ++i)
        {
            zero_idx(dummy.passed_connected[i][0]);
            zero_idx(dummy.passed_connected[i][1]);
            zero_idx(dummy.passed_connected[i][7]);
        }
    }

    // Fold passed_pawn_file mean into passed_pawn[0..4][1..5] (since passed_pawn_file only triggers for rel_r < 6)
    {
        const auto [f_mg, f_eg] = shift_weighted_mean(dummy.passed_pawn_file, 8);
        for (usize s = 0; s < 5; ++s)
        {
            const usize b = idx_of(dummy.passed_pawn[s][0]);
            for (usize r = 1; r <= 5; ++r)
            {
                mg[b + r] = static_cast<i16>(mg[b + r] + f_mg);
                eg[b + r] = static_cast<i16>(eg[b + r] + f_eg);
            }
        }
    }

    // Fold passed_our_king_dist and passed_their_king_dist means into passed_pawn[0..4][1..6]
    {
        const auto [ok_mg, ok_eg] = shift_weighted_mean(dummy.passed_our_king_dist, 8);
        const auto [tk_mg, tk_eg] = shift_weighted_mean(dummy.passed_their_king_dist, 8);
        const i16 sum_mg = static_cast<i16>(ok_mg + tk_mg);
        const i16 sum_eg = static_cast<i16>(ok_eg + tk_eg);
        for (usize s = 0; s < 5; ++s)
        {
            const usize b = idx_of(dummy.passed_pawn[s][0]);
            for (usize r = 1; r <= 6; ++r)
            {
                mg[b + r] = static_cast<i16>(mg[b + r] + sum_mg);
                eg[b + r] = static_cast<i16>(eg[b + r] + sum_eg);
            }
        }
    }

    // Extract frequency-weighted means of PSTs, mobility, and pawn adjustments into piece material
    add_to_mat(PieceType::KNIGHT, shift_weighted_mean(&dummy.pst[PieceType::KNIGHT][Square(0)], 64));
    add_to_mat(PieceType::KNIGHT, shift_weighted_mean(dummy.knight_mobility, 9));
    add_to_mat(PieceType::KNIGHT, shift_weighted_mean(dummy.knight_pawn_adj, 9));

    add_to_mat(PieceType::BISHOP, shift_weighted_mean(&dummy.pst[PieceType::BISHOP][Square(0)], 64));
    add_to_mat(PieceType::BISHOP, shift_weighted_mean(dummy.bishop_mobility, 14));
    add_to_mat(PieceType::BISHOP, shift_weighted_mean(dummy.bishop_pawns_same_color, 9));

    add_to_mat(PieceType::ROOK, shift_weighted_mean(&dummy.pst[PieceType::ROOK][Square(0)], 64));
    add_to_mat(PieceType::ROOK, shift_weighted_mean(dummy.rook_mobility, 15));
    add_to_mat(PieceType::ROOK, shift_weighted_mean(dummy.rook_pawn_adj, 9));

    add_to_mat(PieceType::QUEEN, shift_weighted_mean(&dummy.pst[PieceType::QUEEN][Square(0)], 64));
    add_to_mat(PieceType::QUEEN, shift_weighted_mean(dummy.queen_mobility, 28));

    // Center King PST (both sides always have 1 King) and set unreachable king safety entries to 0
    mg[idx_of(dummy.material[PieceType::KING])] = 0;
    eg[idx_of(dummy.material[PieceType::KING])] = 0;
    (void)shift_weighted_mean(&dummy.pst[PieceType::KING][Square(0)], 64);

    // Center the exact 23-state king-file partition:
    // king_shelter[1][1..6] + king_open_file[0..7] + king_semi_open_file[0..7] + king_pawnless_flank == 1 per king
    {
        std::vector<usize> kfile_ids;
        kfile_ids.reserve(23);
        for (usize r = 1; r <= 6; ++r) kfile_ids.push_back(idx_of(dummy.king_shelter[1][r]));
        for (usize f = 0; f < 8; ++f) kfile_ids.push_back(idx_of(dummy.king_open_file[f]));
        for (usize f = 0; f < 8; ++f) kfile_ids.push_back(idx_of(dummy.king_semi_open_file[f]));
        kfile_ids.push_back(idx_of(dummy.king_pawnless_flank));

        f64 num_mg = 0.0, den_mg = 0.0;
        f64 num_eg = 0.0, den_eg = 0.0;
        for (usize id : kfile_ids)
        {
            const f64 fm = std::max(1.0, freq_mg[id]);
            const f64 fe = std::max(1.0, freq_eg[id]);
            num_mg += fm * static_cast<f64>(mg[id]);
            den_mg += fm;
            num_eg += fe * static_cast<f64>(eg[id]);
            den_eg += fe;
        }
        const i16 avg_mg = static_cast<i16>(std::lround(num_mg / den_mg));
        const i16 avg_eg = static_cast<i16>(std::lround(num_eg / den_eg));
        for (usize id : kfile_ids)
        {
            mg[id] = static_cast<i16>(mg[id] - avg_mg);
            eg[id] = static_cast<i16>(eg[id] - avg_eg);
        }
    }

    {
        const usize sh0 = idx_of(dummy.king_shelter[0][0]);
        const usize sh1 = idx_of(dummy.king_shelter[1][0]);
        mg[sh0 + 0] = eg[sh0 + 0] = 0;
        mg[sh1 + 0] = eg[sh1 + 0] = 0;
        mg[sh0 + 7] = eg[sh0 + 7] = 0;
        mg[sh1 + 7] = eg[sh1 + 7] = 0;

        const usize st0 = idx_of(dummy.king_storm[0][0]);
        const usize st1 = idx_of(dummy.king_storm[1][0]);
        mg[st0 + 0] = eg[st0 + 0] = 0;
        mg[st1 + 0] = eg[st1 + 0] = 0;
        mg[st1 + 1] = eg[st1 + 1] = 0;
        mg[idx_of(dummy.king_attack_count[0])] = eg[idx_of(dummy.king_attack_count[0])] = 0;
    }

    EvalWeights out {};
    i32* out_ptr = reinterpret_cast<i32*>(&out);
    for (usize p = 0; p < NUM_EVAL_PARAMS; ++p) out_ptr[p] = S(mg[p], eg[p]);

    return out;
}

inline void write_weights_cpp(const EvalWeights& w, const char* out_path)
{
    std::ofstream out(out_path);
    if (!out) return;

    auto fmt_s = [](i32 s) -> std::string { return std::format("S({:4d}, {:4d})", mg_val(s), eg_val(s)); };

    auto write_1d = [&](std::string_view name, const i32* arr, usize n, usize per_line = 8) {
        out << "    ." << name << " = {\n        ";
        for (usize i = 0; i < n; ++i)
        {
            out << fmt_s(arr[i]);
            if (i + 1 < n) out << ((i + 1) % per_line == 0 ? ",\n        " : ", ");
        }
        out << "\n    },\n";
    };

    auto write_2d = [&](std::string_view name, const i32* arr, usize d1, usize d2, usize per_line = 8) {
        out << "    ." << name << " = {\n";
        for (usize i = 0; i < d1; ++i)
        {
            out << "        {\n            ";
            for (usize j = 0; j < d2; ++j)
            {
                out << fmt_s(arr[i * d2 + j]);
                if (j + 1 < d2) out << ((j + 1) % per_line == 0 ? ",\n            " : ", ");
            }
            out << "\n        }" << (i + 1 < d1 ? "," : "") << "\n";
        }
        out << "    },\n";
    };

    out << "// Generated by hcetuner\n";
    out << "// clang-format off\n";
    out << "inline constexpr EvalWeights DEFAULT_WEIGHTS {\n";

    // Material
    out << "    .material = {\n        ";
    for (usize pt = 0; pt < 6; ++pt)
    {
        out << fmt_s(w.material[PieceType(static_cast<u8>(pt))]);
        if (pt < 5) out << ", ";
    }
    out << "\n    },\n";

    // PST
    out << "    .pst = {\n";
    for (usize pt = 0; pt < 6; ++pt)
    {
        out << "        SquareArray<i32> {\n            ";
        for (usize sq = 0; sq < 64; ++sq)
        {
            out << fmt_s(w.pst[PieceType(static_cast<u8>(pt))][Square(static_cast<u8>(sq))]);
            if (sq < 63) out << ((sq + 1) % 8 == 0 ? ",\n            " : ", ");
        }
        out << "\n        }" << (pt < 5 ? "," : "") << "\n";
    }
    out << "    },\n";

    out << "    .tempo = " << fmt_s(w.tempo) << ",\n";
    out << "    .bishop_pair = " << fmt_s(w.bishop_pair) << ",\n";
    out << "    .knight_pair = " << fmt_s(w.knight_pair) << ",\n";
    out << "    .rook_pair = " << fmt_s(w.rook_pair) << ",\n";
    out << "    .opposite_colored_bishops = " << fmt_s(w.opposite_colored_bishops) << ",\n";

    write_1d("knight_pawn_adj", w.knight_pawn_adj, 9, 9);
    write_1d("rook_pawn_adj", w.rook_pawn_adj, 9, 9);

    write_2d("isolated_pawn", &w.isolated_pawn[0][0], 2, 8);
    write_2d("doubled_pawn", &w.doubled_pawn[0][0], 2, 8);
    write_2d("backward_pawn", &w.backward_pawn[0][0], 2, 8);
    write_1d("phalanx_pawn", w.phalanx_pawn, 8);
    write_2d("supported_pawn", &w.supported_pawn[0][0], 2, 8);
    write_1d("blocked_pawn", w.blocked_pawn, 2);
    write_2d("candidate_passed", &w.candidate_passed[0][0], 2, 8);
    out << "    .pawn_island = " << fmt_s(w.pawn_island) << ",\n";

    write_2d("passed_pawn", &w.passed_pawn[0][0], 5, 8);
    write_1d("passed_pawn_file", w.passed_pawn_file, 8);
    write_2d("passed_connected", &w.passed_connected[0][0], 3, 8);
    write_1d("passed_our_king_dist", w.passed_our_king_dist, 8);
    write_1d("passed_their_king_dist", w.passed_their_king_dist, 8);
    write_1d("passed_rook_behind", w.passed_rook_behind, 2);

    write_1d("knight_mobility", w.knight_mobility, 9, 9);
    write_1d("bishop_mobility", w.bishop_mobility, 14, 7);
    write_1d("rook_mobility", w.rook_mobility, 15, 8);
    write_1d("queen_mobility", w.queen_mobility, 28, 7);

    write_2d("knight_outpost", &w.knight_outpost[0][0], 2, 2);
    write_2d("bishop_outpost", &w.bishop_outpost[0][0], 2, 2);
    out << "    .reachable_outpost = " << fmt_s(w.reachable_outpost) << ",\n";
    out << "    .minor_behind_pawn = " << fmt_s(w.minor_behind_pawn) << ",\n";
    write_1d("bishop_pawns_same_color", w.bishop_pawns_same_color, 9, 9);
    out << "    .bishop_rammed_pawns = " << fmt_s(w.bishop_rammed_pawns) << ",\n";
    out << "    .bishop_long_diagonal = " << fmt_s(w.bishop_long_diagonal) << ",\n";
    out << "    .knight_king_protector = " << fmt_s(w.knight_king_protector) << ",\n";
    out << "    .bishop_king_protector = " << fmt_s(w.bishop_king_protector) << ",\n";

    write_1d("rook_open_file", w.rook_open_file, 8);
    write_1d("rook_semi_open_file", w.rook_semi_open_file, 8);
    out << "    .rook_on_seventh = " << fmt_s(w.rook_on_seventh) << ",\n";
    out << "    .rook_connected = " << fmt_s(w.rook_connected) << ",\n";
    out << "    .rook_trapped = " << fmt_s(w.rook_trapped) << ",\n";
    out << "    .rook_on_king_ring = " << fmt_s(w.rook_on_king_ring) << ",\n";
    out << "    .queen_weak_slider = " << fmt_s(w.queen_weak_slider) << ",\n";
    out << "    .queen_infiltration = " << fmt_s(w.queen_infiltration) << ",\n";

    write_2d("king_shelter", &w.king_shelter[0][0], 2, 8);
    write_2d("king_storm", &w.king_storm[0][0], 2, 5);
    write_1d("king_open_file", w.king_open_file, 8);
    write_1d("king_semi_open_file", w.king_semi_open_file, 8);

    out << "    .king_pawnless_flank = " << fmt_s(w.king_pawnless_flank) << ",\n";
    write_1d("king_zone_attacks", w.king_zone_attacks, 4);
    write_1d("king_attack_count", w.king_attack_count, 8);
    out << "    .king_queenless_attack = " << fmt_s(w.king_queenless_attack) << ",\n";
    write_1d("safe_check", w.safe_check, 4);
    write_1d("contact_check", w.contact_check, 2);
    out << "    .king_zone_weak = " << fmt_s(w.king_zone_weak) << ",\n";
    write_1d("king_flank_attack", w.king_flank_attack, 2);

    write_1d("threat_by_pawn", w.threat_by_pawn, 4);
    write_1d("threat_by_minor", w.threat_by_minor, 5);
    write_1d("threat_by_rook", w.threat_by_rook, 5);
    out << "    .threat_by_king = " << fmt_s(w.threat_by_king) << ",\n";
    out << "    .hanging_piece = " << fmt_s(w.hanging_piece) << ",\n";
    out << "    .push_threat = " << fmt_s(w.push_threat) << ",\n";
    out << "    .restricted_piece = " << fmt_s(w.restricted_piece) << ",\n";
    out << "    .space = " << fmt_s(w.space) << "\n";
    out << "};\n";
    out << "// clang-format on\n";
}

inline void run_tuner(const char* path, usize max_positions, usize epochs, const char* out_path)
{
    std::ifstream probe(path, std::ios::binary | std::ios::ate);
    if (!probe)
    {
        std::println(stderr, "Failed to open dataset at '{}'", path);
        return;
    }

    const usize file_bytes = static_cast<usize>(probe.tellg());
    const usize total_positions = std::min(max_positions, file_bytes / sizeof(RawBinEntry));
    if (total_positions == 0)
    {
        std::println(stderr, "Dataset '{}' is empty", path);
        return;
    }

    // Sample first 2048 positions to estimate average active features per sample
    usize sample_n = std::min<usize>(2048, total_positions);
    std::vector<RawBinEntry> sample_buf(sample_n);
    probe.seekg(0, std::ios::beg);
    probe.read(reinterpret_cast<char*>(sample_buf.data()), static_cast<std::streamsize>(sample_n * sizeof(RawBinEntry)));
    probe.close();

    usize sample_feats = 0;
    for (usize i = 0; i < sample_n; ++i)
    {
        const Position pos = Position::from_raw_bin(sample_buf[i]);
        EvalTrace trace {};
        (void)evaluate_hce<true>(pos, DEFAULT_WEIGHTS, &trace);
        for (usize p = 0; p < NUM_EVAL_PARAMS; ++p)
        {
            i8 c = trace.coeffs[p];
            while (c != 0)
            {
                const i8 step = std::clamp<i8>(c, -31, 31);
                c = static_cast<i8>(c - step);
                ++sample_feats;
            }
        }
    }
    const usize est_feats_per_pos = (sample_feats / sample_n) + 2;

    const usize num_threads = std::max(1u, std::thread::hardware_concurrency());
    std::println(
        "Loading {} positions across {} threads ({} params, ~{} active features/pos)...", total_positions, num_threads,
        NUM_EVAL_PARAMS, est_feats_per_pos - 2
    );

    const auto load_start = std::chrono::steady_clock::now();
    std::vector<ThreadShard> shards(num_threads);

    // Set aside up to 1% (capped at 1M) for validation tracking when dataset is large enough
    const usize total_val_target = (total_positions >= 200'000) ? std::min<usize>(1'000'000, total_positions / 100) : 0;

    {
        std::vector<std::jthread> loaders;
        const usize per_thread = (total_positions + num_threads - 1) / num_threads;
        const usize val_per_thread = total_val_target / num_threads;

        for (usize t = 0; t < num_threads; ++t)
        {
            const usize start_pos = t * per_thread;
            const usize end_pos = std::min(total_positions, start_pos + per_thread);

            loaders.emplace_back([&, t, start_pos, end_pos, val_per_thread] {
                if (start_pos >= end_pos) return;
                const usize count_pos = end_pos - start_pos;
                const usize local_val = (val_per_thread < count_pos) ? val_per_thread : 0;
                const usize local_train = count_pos - local_val;

                ThreadShard& shard = shards[t];
                shard.samples.reserve(local_train);
                shard.features.reserve(local_train * est_feats_per_pos);
                shard.val_samples.reserve(local_val);
                shard.val_features.reserve(local_val * est_feats_per_pos);

                std::ifstream in(path, std::ios::binary);
                in.seekg(static_cast<std::streamoff>(start_pos * sizeof(RawBinEntry)), std::ios::beg);

                constexpr usize CHUNK_SIZE = 65536;
                std::vector<RawBinEntry> chunk(CHUNK_SIZE);
                usize processed = 0;

                while (processed < count_pos && in)
                {
                    const usize to_read = std::min(CHUNK_SIZE, count_pos - processed);
                    in.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(to_read * sizeof(RawBinEntry)));
                    const usize read_n = static_cast<usize>(in.gcount()) / sizeof(RawBinEntry);
                    if (read_n == 0) break;

                    for (usize i = 0; i < read_n; ++i)
                    {
                        const RawBinEntry& raw = chunk[i];
                        const Position pos = Position::from_raw_bin(raw);

                        EvalTrace trace {};
                        (void)evaluate_hce<true>(pos, DEFAULT_WEIGHTS, &trace);

                        const bool is_val = (processed + i) >= local_train;
                        auto& dst_samples = is_val ? shard.val_samples : shard.samples;
                        auto& dst_features = is_val ? shard.val_features : shard.features;

                        u8 feat_count = 0;
                        constexpr usize NUM_WORDS = (NUM_EVAL_PARAMS + 7) / 8;
                        const u64* words = reinterpret_cast<const u64*>(trace.coeffs);

                        for (usize w_idx = 0; w_idx < NUM_WORDS; ++w_idx)
                        {
                            if (words[w_idx] == 0) continue;
                            const usize base_p = w_idx * 8;
                            const usize end_p = std::min(NUM_EVAL_PARAMS, base_p + 8);
                            for (usize p = base_p; p < end_p; ++p)
                            {
                                i8 c = trace.coeffs[p];
                                while (c != 0)
                                {
                                    const i8 step = std::clamp<i8>(c, -31, 31);
                                    dst_features.push_back(PackedFeature::make(static_cast<u16>(p), step));
                                    c = static_cast<i8>(c - step);
                                    ++feat_count;
                                }
                            }
                        }

                        i32 phase = static_cast<i32>(
                            pos.pieces(PieceType::KNIGHT).popcount() * 1 + pos.pieces(PieceType::BISHOP).popcount() * 1 +
                            pos.pieces(PieceType::ROOK).popcount() * 2 + pos.pieces(PieceType::QUEEN).popcount() * 4
                        );
                        phase = std::min(phase, 24);
                        const i32 sign_hint = (raw.score != 0) ? static_cast<i32>(raw.score) : (static_cast<i32>(raw.wdl) - 1);
                        const u8 scale_idx = (phase <= 12) ? compute_eg_scale_idx(pos, sign_hint) : 7u;

                        const f32 eval_t = tuner_sigmoid(static_cast<f32>(raw.score));
                        const f32 wdl_t = static_cast<f32>(raw.wdl) * 0.5f;
                        const f32 target = (1.0f - WDL_WEIGHT) * eval_t + WDL_WEIGHT * wdl_t;

                        dst_samples.push_back(
                            TunerSample {
                                .target_u16 = static_cast<u16>(std::clamp(target * 65535.0f + 0.5f, 0.0f, 65535.0f)),
                                .phase_scale =
                                    static_cast<u8>((static_cast<u32>(phase) & 0x1Fu) | (static_cast<u32>(scale_idx) << 5u)),
                                .num_features = feat_count,
                            }
                        );
                    }
                    processed += read_n;
                }
            });
        }
    }

    usize total_samples = 0;
    usize total_val_samples = 0;
    usize total_features = 0;
    for (const auto& shard : shards)
    {
        total_samples += shard.samples.size();
        total_val_samples += shard.val_samples.size();
        total_features += shard.features.size() + shard.val_features.size();
    }

    const auto load_end = std::chrono::steady_clock::now();
    const f64 load_sec = std::chrono::duration<f64>(load_end - load_start).count();
    std::println(
        "Loaded {} train + {} val samples, {} active features ({:.2f} feats/pos) in {:.2f}s.", total_samples, total_val_samples,
        total_features,
        static_cast<f64>(total_features) / static_cast<f64>(std::max<usize>(1, total_samples + total_val_samples)), load_sec
    );

    // Compute empirical feature frequencies for canonicalization (parallelized across shards)
    std::vector<f64> freq_mg(NUM_EVAL_PARAMS, 0.0);
    std::vector<f64> freq_eg(NUM_EVAL_PARAMS, 0.0);
    {
        std::vector<std::vector<f64>> t_fmg(num_threads, std::vector<f64>(NUM_EVAL_PARAMS, 0.0));
        std::vector<std::vector<f64>> t_feg(num_threads, std::vector<f64>(NUM_EVAL_PARAMS, 0.0));
        {
            std::vector<std::jthread> f_workers;
            for (usize t = 0; t < num_threads; ++t)
            {
                f_workers.emplace_back([&, t] {
                    const PackedFeature* pf_ptr = shards[t].features.data();
                    for (const TunerSample& s : shards[t].samples)
                    {
                        const f64 mw = static_cast<f64>(s.phase()) * (1.0 / 24.0);
                        const f64 ew = (1.0 - mw) * static_cast<f64>(s.eg_scale());
                        for (u8 k = 0; k < s.num_features; ++k)
                        {
                            const PackedFeature pf = pf_ptr[k];
                            const u16 idx = pf.index();
                            const f64 c = std::abs(static_cast<f64>(pf.coeff()));
                            t_fmg[t][idx] += c * mw;
                            t_feg[t][idx] += c * ew;
                        }
                        pf_ptr += s.num_features;
                    }
                });
            }
        }
        for (usize t = 0; t < num_threads; ++t)
        {
            for (usize p = 0; p < NUM_EVAL_PARAMS; ++p)
            {
                freq_mg[p] += t_fmg[t][p];
                freq_eg[p] += t_feg[t][p];
            }
        }
    }

    std::vector<TuneGrad> w_f64(NUM_EVAL_PARAMS);
    std::vector<TuneWeight> w(NUM_EVAL_PARAMS);
    // Warm-start PSTs with standard piece values so there is zero collinearity with w.material during optimization
    {
        const EvalWeights dummy {};
        const i32* base_ptr = reinterpret_cast<const i32*>(&dummy);
        auto idx_of = [&](const i32& field) -> usize { return static_cast<usize>(&field - base_ptr); };

        constexpr TuneGrad INIT_MAT[6] = {{140.0, 165.0}, {500.0, 480.0},   {540.0, 500.0},
                                          {800.0, 880.0}, {1580.0, 1550.0}, {0.0, 0.0}};
        for (usize pt = 0; pt < 5; ++pt)
        {
            const usize pst_base = idx_of(dummy.pst[PieceType(static_cast<u8>(pt))][Square(0)]);
            const usize sq_start = (pt == 0) ? 8 : 0;
            const usize sq_end = (pt == 0) ? 56 : 64;
            for (usize sq = sq_start; sq < sq_end; ++sq)
            {
                w_f64[pst_base + sq] = INIT_MAT[pt];
                w[pst_base + sq] = {static_cast<f32>(INIT_MAT[pt].mg), static_cast<f32>(INIT_MAT[pt].eg)};
            }
        }
    }

    std::vector<TuneGrad> best_w = w_f64;
    f64 best_val_mse = std::numeric_limits<f64>::infinity();

    std::vector<TuneGrad> m(NUM_EVAL_PARAMS), v(NUM_EVAL_PARAMS);
    std::vector<std::vector<TuneGrad>> thread_grads(num_threads, std::vector<TuneGrad>(NUM_EVAL_PARAMS));
    std::vector<f64> thread_loss(num_threads, 0.0);
    std::vector<f64> thread_val_loss(num_threads, 0.0);
    std::vector<usize> thread_batch_n(num_threads, 0);

    // Mini-batch Adam
    constexpr usize TARGET_BATCH_SIZE = 65536;
    const usize num_batches = std::max<usize>(1, total_samples / TARGET_BATCH_SIZE);
    const usize total_steps = epochs * num_batches;

    constexpr f64 BETA1 = 0.9;
    constexpr f64 BETA2 = 0.999;
    constexpr f64 ADAM_EPS = 1e-12;
    constexpr f64 LR_START = 2.5;
    constexpr f64 LR_END = 0.005;
    constexpr f64 LAMBDA_MGEG = 2e-12; // Tiny MG-EG coupling on non-PST features to fix potential drift
    constexpr usize NON_PST_START = 6 + 6 * 64;
    constexpr f64 PI = 3.14159265358979323846;
    constexpr f32 INV_SCALE = 1.0f / TUNER_SCALE;

    std::println(
        "Training using mini-batch Adam: {} epochs x {} batches/epoch ({} total steps, ~{} pos/batch, lr {:.2f} -> {:.3f})...",
        epochs, num_batches, total_steps, total_samples / num_batches, LR_START, LR_END
    );

    const auto tune_start = std::chrono::steady_clock::now();

    std::barrier sync_point(static_cast<std::ptrdiff_t>(num_threads));
    std::vector<std::jthread> workers;
    workers.reserve(num_threads);

    const usize print_stride = (epochs <= 40) ? 1 : (epochs <= 120 ? 5 : 10);

    for (usize t = 0; t < num_threads; ++t)
    {
        workers.emplace_back([&, t] {
            usize step = 0;
            const auto& samples = shards[t].samples;
            const usize n_local = samples.size();
            const auto& val_samples = shards[t].val_samples;

            for (usize epoch = 1; epoch <= epochs; ++epoch)
            {
                const PackedFeature* pf_ptr = shards[t].features.data();
                f64 epoch_local_loss = 0.0;

                for (usize b = 0; b < num_batches; ++b)
                {
                    ++step;
                    const usize s0 = (b * n_local) / num_batches;
                    const usize s1 = ((b + 1) * n_local) / num_batches;

                    auto& g = thread_grads[t];
                    std::fill(g.begin(), g.end(), TuneGrad {});
                    f64 batch_loss = 0.0;

                    for (usize i = s0; i < s1; ++i)
                    {
                        const TunerSample& s = samples[i];
                        f32 mg_sum = 0.0f;
                        f32 eg_sum = 0.0f;
                        const u8 nf = s.num_features;

                        for (u8 k = 0; k < nf; ++k)
                        {
                            const PackedFeature pf = pf_ptr[k];
                            const u16 idx = pf.index();
                            const f32 c = static_cast<f32>(pf.coeff());
                            mg_sum += w[idx].mg * c;
                            eg_sum += w[idx].eg * c;
                        }

                        const f32 mg_w = static_cast<f32>(s.phase()) * (1.0f / 24.0f);
                        const f32 eg_w = (1.0f - mg_w) * s.eg_scale();
                        const f32 eval = mg_sum * mg_w + eg_sum * eg_w;

                        const f32 pred = 1.0f / (1.0f + std::exp(-eval * INV_SCALE));
                        const f32 err = pred - s.target();
                        batch_loss += static_cast<f64>(err) * static_cast<f64>(err);

                        // Gradient of MSE
                        const f64 d_loss = 2.0 * static_cast<f64>(err * pred * (1.0f - pred) * INV_SCALE);
                        const f64 d_mg = d_loss * static_cast<f64>(mg_w);
                        const f64 d_eg = d_loss * static_cast<f64>(eg_w);

                        for (u8 k = 0; k < nf; ++k)
                        {
                            const PackedFeature pf = pf_ptr[k];
                            const u16 idx = pf.index();
                            const f64 c = static_cast<f64>(pf.coeff());
                            g[idx].mg += d_mg * c;
                            g[idx].eg += d_eg * c;
                        }

                        pf_ptr += nf;
                    }

                    epoch_local_loss += batch_loss;
                    thread_batch_n[t] = s1 - s0;
                    sync_point.arrive_and_wait();

                    if (t == 0)
                    {
                        usize batch_n = 0;
                        for (usize th = 0; th < num_threads; ++th) batch_n += thread_batch_n[th];
                        const f64 inv_b = 1.0 / static_cast<f64>(std::max<usize>(1, batch_n));

                        const f64 prog = static_cast<f64>(step - 1) / static_cast<f64>(std::max<usize>(1, total_steps - 1));
                        const f64 lr = LR_END + 0.5 * (LR_START - LR_END) * (1.0 + std::cos(PI * prog));
                        const f64 bc1 = 1.0 - std::pow(BETA1, static_cast<f64>(step));
                        const f64 bc2 = 1.0 - std::pow(BETA2, static_cast<f64>(step));

                        for (usize p = 6; p < NUM_EVAL_PARAMS; ++p)
                        {
                            f64 sum_mg = 0.0;
                            f64 sum_eg = 0.0;
                            for (usize th = 0; th < num_threads; ++th)
                            {
                                sum_mg += thread_grads[th][p].mg;
                                sum_eg += thread_grads[th][p].eg;
                            }

                            const f64 diff_reg = (p >= NON_PST_START) ? (LAMBDA_MGEG * (w_f64[p].mg - w_f64[p].eg)) : 0.0;
                            const f64 g_m = sum_mg * inv_b + diff_reg;
                            const f64 g_e = sum_eg * inv_b - diff_reg;

                            m[p].mg = BETA1 * m[p].mg + (1.0 - BETA1) * g_m;
                            v[p].mg = BETA2 * v[p].mg + (1.0 - BETA2) * (g_m * g_m);
                            w_f64[p].mg -= lr * (m[p].mg / bc1) / (std::sqrt(v[p].mg / bc2) + ADAM_EPS);

                            m[p].eg = BETA1 * m[p].eg + (1.0 - BETA1) * g_e;
                            v[p].eg = BETA2 * v[p].eg + (1.0 - BETA2) * (g_e * g_e);
                            w_f64[p].eg -= lr * (m[p].eg / bc1) / (std::sqrt(v[p].eg / bc2) + ADAM_EPS);

                            w[p].mg = static_cast<f32>(w_f64[p].mg);
                            w[p].eg = static_cast<f32>(w_f64[p].eg);
                        }
                    }

                    sync_point.arrive_and_wait();
                }

                // Evaluate validation MSE at end of epoch
                f64 local_val_loss = 0.0;
                if (!val_samples.empty())
                {
                    const PackedFeature* vpf = shards[t].val_features.data();
                    for (const TunerSample& s : val_samples)
                    {
                        f32 mg_sum = 0.0f;
                        f32 eg_sum = 0.0f;
                        const u8 nf = s.num_features;
                        for (u8 k = 0; k < nf; ++k)
                        {
                            const PackedFeature pf = vpf[k];
                            const u16 idx = pf.index();
                            const f32 c = static_cast<f32>(pf.coeff());
                            mg_sum += w[idx].mg * c;
                            eg_sum += w[idx].eg * c;
                        }
                        const f32 mg_w = static_cast<f32>(s.phase()) * (1.0f / 24.0f);
                        const f32 eg_w = (1.0f - mg_w) * s.eg_scale();
                        const f32 eval = mg_sum * mg_w + eg_sum * eg_w;
                        const f32 pred = 1.0f / (1.0f + std::exp(-eval * INV_SCALE));
                        const f64 err = static_cast<f64>(pred - s.target());
                        local_val_loss += err * err;
                        vpf += nf;
                    }
                }

                thread_loss[t] = epoch_local_loss;
                thread_val_loss[t] = local_val_loss;
                sync_point.arrive_and_wait();

                if (t == 0)
                {
                    f64 total_loss = 0.0;
                    f64 total_vloss = 0.0;
                    for (usize th = 0; th < num_threads; ++th)
                    {
                        total_loss += thread_loss[th];
                        total_vloss += thread_val_loss[th];
                    }

                    const f64 train_mse = total_loss / static_cast<f64>(total_samples);
                    const f64 val_mse = (total_val_samples > 0) ? (total_vloss / static_cast<f64>(total_val_samples)) : train_mse;
                    const bool is_best = val_mse < best_val_mse;
                    if (is_best)
                    {
                        best_val_mse = val_mse;
                        best_w = w_f64;
                    }

                    if (epoch % print_stride == 0 || epoch == 1 || epoch == epochs)
                    {
                        const f64 prog = static_cast<f64>(step - 1) / static_cast<f64>(std::max<usize>(1, total_steps - 1));
                        const f64 lr = LR_END + 0.5 * (LR_START - LR_END) * (1.0 + std::cos(PI * prog));
                        const auto now = std::chrono::steady_clock::now();
                        const f64 elapsed = std::chrono::duration<f64>(now - tune_start).count();
                        if (total_val_samples > 0)
                        {
                            std::println(
                                "Epoch {:3d}/{} | Train MSE: {:.8f} | Val MSE: {:.8f}{} | lr: {:.3f} | time: {:.1f}s", epoch,
                                epochs, train_mse, val_mse, is_best ? " *" : "  ", lr, elapsed
                            );
                        }
                        else
                        {
                            std::println(
                                "Epoch {:3d}/{} | Train MSE: {:.8f} | lr: {:.3f} | time: {:.1f}s", epoch, epochs, train_mse, lr,
                                elapsed
                            );
                        }
                    }
                }

                sync_point.arrive_and_wait();
            }
        });
    }
    workers.clear();

    const std::vector<TuneGrad>& final_w = (total_val_samples > 0) ? best_w : w_f64;
    const EvalWeights tuned = build_canonical_weights(final_w, freq_mg, freq_eg);

    // Ensure canonicalization preserves exact evaluation on sample positions
    usize max_diff = 0;
    {
        const f64 cp_scale = TARGET_EVAL_K / static_cast<f64>(TUNER_SCALE);

        EvalWeights raw_rounded {};
        i32* raw_ptr = reinterpret_cast<i32*>(&raw_rounded);
        for (usize p = 6; p < NUM_EVAL_PARAMS; ++p)
        {
            const i16 r_mg = static_cast<i16>(std::clamp(std::round(final_w[p].mg * cp_scale), -32000.0, 32000.0));
            const i16 r_eg = static_cast<i16>(std::clamp(std::round(final_w[p].eg * cp_scale), -32000.0, 32000.0));
            raw_ptr[p] = S(r_mg, r_eg);
        }

        for (usize i = 0; i < std::min<usize>(256, sample_buf.size()); ++i)
        {
            const Position pos = Position::from_raw_bin(sample_buf[i]);
            const i32 e1 = evaluate_hce<false>(pos, raw_rounded);
            const i32 e2 = evaluate_hce<false>(pos, tuned);
            max_diff = std::max(max_diff, static_cast<usize>(std::abs(e1 - e2)));
        }
    }

    std::println("\nTuned Material (MG, EG) in centipawns (canonical max diff: {} cp):", max_diff);
    std::println("  Pawn  : ({:4d}, {:4d})", mg_val(tuned.material[PieceType::PAWN]), eg_val(tuned.material[PieceType::PAWN]));
    std::println(
        "  Knight: ({:4d}, {:4d})", mg_val(tuned.material[PieceType::KNIGHT]), eg_val(tuned.material[PieceType::KNIGHT])
    );
    std::println(
        "  Bishop: ({:4d}, {:4d})", mg_val(tuned.material[PieceType::BISHOP]), eg_val(tuned.material[PieceType::BISHOP])
    );
    std::println("  Rook  : ({:4d}, {:4d})", mg_val(tuned.material[PieceType::ROOK]), eg_val(tuned.material[PieceType::ROOK]));
    std::println("  Queen : ({:4d}, {:4d})", mg_val(tuned.material[PieceType::QUEEN]), eg_val(tuned.material[PieceType::QUEEN]));
    std::println("  Bishop Pair: ({:4d}, {:4d})", mg_val(tuned.bishop_pair), eg_val(tuned.bishop_pair));
    std::println("  Tempo      : ({:4d}, {:4d})", mg_val(tuned.tempo), eg_val(tuned.tempo));

    if (out_path != nullptr)
    {
        write_weights_cpp(tuned, out_path);
        std::println("Saved tuned weights definition to '{}'.", out_path);
    }
}
