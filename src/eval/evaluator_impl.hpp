#pragma once

#include "evaluator.hpp"
#include "operations.hpp"

#include <array>
#include <span>
#include <utility>

#ifdef NNUE_PROFILE
    #if defined(_MSC_VER)
        #include <intrin.h>
    #else
        #include <x86intrin.h>
    #endif
#endif

namespace nnue::dispatch
{

namespace
{

namespace ops = ::PLUME_OP_NAMESPACE;

inline void refresh_from_finny(
    EvaluatorState& state, Color persp, const Position& pos, Accumulator<i16, FT_SIZE>& dst_acc, const ValueNetwork& net
)
{
#ifdef NNUE_PROFILE
    ++g_stats.refreshes;
#endif
    const KingBucketInfo info = king_bucket_info(persp, pos.king_square(persp));
    __ASSERT__(info.finny_idx < NUM_FINNY_BUCKETS);
    FinnyEntry& entry = state.finny[persp][info.finny_idx];

    std::array<usize, 32> adds;
    std::array<usize, 32> subs;
    usize num_adds = 0;
    usize num_subs = 0;

    for (Color c : Color::all())
    {
        const Bitboard color_bb = pos.pieces(c);
        for (PieceType pt : PieceType::all())
        {
            const Piece p = Piece::make(c, pt);
            const Bitboard curr_bb = pos.pieces(pt) & color_bb;
            const Bitboard prev_bb = entry.pieces[p];

            if (curr_bb == prev_bb) continue;
            entry.pieces[p] = curr_bb;

            const usize base = static_cast<usize>(info.bucket_offset) + PIECE_OFFSET[persp][p];

            for (Square sq : curr_bb & ~prev_bb) adds[num_adds++] = base + (sq.raw ^ info.flip);
            for (Square sq : prev_bb & ~curr_bb) subs[num_subs++] = base + (sq.raw ^ info.flip);
        }
    }

#ifdef NNUE_PROFILE
    g_stats.rows += num_adds + num_subs;
#endif

    if (entry.initialized && num_adds == 0 && num_subs == 0)
    {
        dst_acc = entry.acc;
        return;
    }

    const i16* src_ptr = entry.initialized ? entry.acc.data() : net.l0_biases.data();
    entry.initialized = true;

    ops::update_finny_and_copy<FT_SIZE>(
        dst_acc.data(), entry.acc.data(), src_ptr, std::span<const usize> {adds.data(), num_adds},
        std::span<const usize> {subs.data(), num_subs}, net.l0_weights[0].data()
    );
}

inline void apply_incremental_step(
    Color persp, KingBucketInfo info, const StateInfo& st, Accumulator<i16, FT_SIZE>& dst_acc,
    const Accumulator<i16, FT_SIZE>& src_acc, const ValueNetwork& net
)
{
#ifdef NNUE_PROFILE
    ++g_stats.steps;
#endif
    const Move m = st.last_move;
    const Square from = m.from();
    const Square to = m.to();
    const Piece moved = st.moved_piece;
    const u16 flag = m.flag();

    i16* dst = dst_acc.data();
    const i16* src = src_acc.data();
    const auto& w = net.l0_weights;

    const usize sub1 = feature_index(persp, info, moved, from);

    if (flag == Move::QUIET || flag == Move::DOUBLE_PUSH)
    {
        const usize add1 = feature_index(persp, info, moved, to);
        ops::sub_add<FT_SIZE>(dst, src, w[sub1].data(), w[add1].data());
    }
    else if (flag == Move::CAPTURE)
    {
        const usize sub2 = feature_index(persp, info, st.captured_piece, to);
        const usize add1 = feature_index(persp, info, moved, to);
        ops::sub_sub_add<FT_SIZE>(dst, src, w[sub1].data(), w[sub2].data(), w[add1].data());
    }
    else if (m.is_promotion())
    {
        const Piece promo = Piece::make(moved.color(), m.promotion_type());
        const usize add1 = feature_index(persp, info, promo, to);
        if (m.is_capture())
        {
            const usize sub2 = feature_index(persp, info, st.captured_piece, to);
            ops::sub_sub_add<FT_SIZE>(dst, src, w[sub1].data(), w[sub2].data(), w[add1].data());
        }
        else
        {
            ops::sub_add<FT_SIZE>(dst, src, w[sub1].data(), w[add1].data());
        }
    }
    else if (flag == Move::EN_PASSANT)
    {
        const Square cap_sq = to - pawn_push(moved.color());
        const usize sub2 = feature_index(persp, info, st.captured_piece, cap_sq);
        const usize add1 = feature_index(persp, info, moved, to);
        ops::sub_sub_add<FT_SIZE>(dst, src, w[sub1].data(), w[sub2].data(), w[add1].data());
    }
    else if (flag == Move::KING_CASTLE)
    {
        const Color us = moved.color();
        const Piece rook = Piece::make(us, PieceType::ROOK);
        const Square r_from = Square::H1.relative_to(us);
        const Square r_to = Square::F1.relative_to(us);
        const usize sub2 = feature_index(persp, info, rook, r_from);
        const usize add1 = feature_index(persp, info, moved, to);
        const usize add2 = feature_index(persp, info, rook, r_to);
        ops::sub_sub_add_add<FT_SIZE>(dst, src, w[sub1].data(), w[sub2].data(), w[add1].data(), w[add2].data());
    }
    else if (flag == Move::QUEEN_CASTLE)
    {
        const Color us = moved.color();
        const Piece rook = Piece::make(us, PieceType::ROOK);
        const Square r_from = Square::A1.relative_to(us);
        const Square r_to = Square::D1.relative_to(us);
        const usize sub2 = feature_index(persp, info, rook, r_from);
        const usize add1 = feature_index(persp, info, moved, to);
        const usize add2 = feature_index(persp, info, rook, r_to);
        ops::sub_sub_add_add<FT_SIZE>(dst, src, w[sub1].data(), w[sub2].data(), w[add1].data(), w[add2].data());
    }
    else
    {
        __ASSERT__(false);
        std::unreachable();
    }
}

[[nodiscard]] inline ColorArray<const Accumulator<i16, FT_SIZE>*>
ensure_accumulators(EvaluatorState& state, const Position& pos, const ValueNetwork& net)
{
    const usize ply = pos.game_ply();
    __ASSERT__(ply < EvaluatorState::MAX_PLY);

    // Skip 3 KB copies by ignoring trailing null moves
    usize eff_ply = ply;
    while (eff_ply > 0 && pos.state_at(eff_ply).last_move.is_none()) --eff_ply;
    const u64 eff_hash = pos.hash_at(eff_ply);

    ColorArray<const Accumulator<i16, FT_SIZE>*> result {};

    for (Color persp : Color::all())
    {
        if (state.stack[eff_ply].valid[persp] && state.stack[eff_ply].hash[persp] == eff_hash)
        {
            result[persp] = &state.stack[eff_ply].acc[persp];
            continue;
        }

        const Piece our_king = Piece::make(persp, PieceType::KING);
        usize ancestor_ply = eff_ply;
        bool found_ancestor = false;
        usize non_null_steps = 0;

        for (usize k = eff_ply; k > 0; --k)
        {
            const StateInfo& st = pos.state_at(k);

            if (!st.last_move.is_none())
            {
                if (++non_null_steps > EvaluatorState::MAX_INCREMENTAL_STEPS) break;

                if (st.moved_piece == our_king)
                {
                    const u8 from_finny = king_bucket_info(persp, st.last_move.from()).finny_idx;
                    const u8 to_finny = king_bucket_info(persp, st.last_move.to()).finny_idx;
                    if (from_finny != to_finny) break;
                }
            }

            const usize prev_ply = k - 1;
            if (state.stack[prev_ply].valid[persp] && state.stack[prev_ply].hash[persp] == pos.hash_at(prev_ply))
            {
                ancestor_ply = prev_ply;
                found_ancestor = true;
                break;
            }
        }

        if (found_ancestor)
        {
            const KingBucketInfo info = king_bucket_info(persp, pos.king_square(persp));
            const Accumulator<i16, FT_SIZE>* cur_acc = &state.stack[ancestor_ply].acc[persp];
            for (usize k = ancestor_ply + 1; k <= eff_ply; ++k)
            {
                const StateInfo& st = pos.state_at(k);
                if (st.last_move.is_none()) continue;

                apply_incremental_step(persp, info, st, state.stack[k].acc[persp], *cur_acc, net);
                state.stack[k].hash[persp] = pos.hash_at(k);
                state.stack[k].valid[persp] = true;
                cur_acc = &state.stack[k].acc[persp];
            }
            result[persp] = cur_acc;
        }
        else
        {
            refresh_from_finny(state, persp, pos, state.stack[eff_ply].acc[persp], net);
            state.stack[eff_ply].hash[persp] = eff_hash;
            state.stack[eff_ply].valid[persp] = true;
            result[persp] = &state.stack[eff_ply].acc[persp];
        }
    }

    return result;
}

inline Score evaluate_impl(const Position& pos)
{
#ifdef NNUE_PROFILE
    ++g_stats.evals;
    const u64 t0 = __rdtsc();
#endif
    EvaluatorState& state = detail::g_evaluator;
    const ValueNetwork& net = detail::value_network();
    const PreparedWeights& prep = detail::g_prepared;

    const auto accs = ensure_accumulators(state, pos, net);
#ifdef NNUE_PROFILE
    const u64 t1 = __rdtsc();
#endif

    const Color stm = pos.side_to_move();
    const Color ntm = !stm;

    const auto& stm_acc = *accs[stm];
    const auto& ntm_acc = *accs[ntm];

    alignas(64) std::array<u8, FT_SIZE> hl1_act;
    alignas(64) std::array<u16, FT_SIZE / 4 + 8> nnz;
    usize nnz_count = ops::crelu_pairwise_sparse<HALF_FT_SIZE, QA>(hl1_act.data(), stm_acc.data(), nnz.data(), 0);
    nnz_count += ops::crelu_pairwise_sparse<HALF_FT_SIZE, QA>(
        hl1_act.data() + HALF_FT_SIZE, ntm_acc.data(), nnz.data() + nnz_count, HALF_FT_SIZE / 4
    );
#ifdef NNUE_PROFILE
    const u64 t2 = __rdtsc();
#endif

    const usize bucket = output_bucket(pos);

    alignas(64) std::array<f32, 2 * L1_OUT> hl2_act;
    ops::forward_l1_sparse<FT_SIZE, L1_OUT, QA, QB>(
        hl2_act.data(), hl1_act.data(), nnz.data(), nnz_count, prep.l1_weights_t[bucket][0].data(), net.l1_biases[bucket].data()
    );
#ifdef NNUE_PROFILE
    const u64 t3 = __rdtsc();
#endif

    const f32 out = ops::forward_l2_l3<2 * L1_OUT, L2_OUT>(
        hl2_act.data(), prep.l2_weights_t[bucket][0].data(), net.l2_biases[bucket].data(), net.l3_weights[bucket].data(),
        net.l3_biases[bucket]
    );
#ifdef NNUE_PROFILE
    const u64 t4 = __rdtsc();
    g_t.acc += t1 - t0;
    g_t.pair += t2 - t1;
    g_t.l1 += t3 - t2;
    g_t.tail += t4 - t3;
#endif

    return static_cast<Score>(out * static_cast<f32>(SCALE));
}

} // namespace

} // namespace nnue::dispatch
