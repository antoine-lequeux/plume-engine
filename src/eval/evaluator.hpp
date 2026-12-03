#pragma once

#include "chess/position.hpp"
#include "features.hpp"
#include "operations.hpp"

#include <array>
#include <utility>

#ifdef NNUE_PROFILE
    #include "nnue.hpp"
    #if defined(_MSC_VER)
        #include <intrin.h>
    #else
        #include <x86intrin.h>
    #endif
#endif

namespace nnue
{

struct alignas(64) ValueNetwork
{
    std::array<Accumulator<i16, FT_SIZE>, NUM_INPUTS> l0_weights;
    Accumulator<i16, FT_SIZE> l0_biases;
    std::array<std::array<std::array<i8, FT_SIZE>, L1_OUT>, NUM_OUTPUT_BUCKETS> l1_weights;
    std::array<std::array<f32, L1_OUT>, NUM_OUTPUT_BUCKETS> l1_biases;
    std::array<std::array<std::array<f32, 2 * L1_OUT>, L2_OUT>, NUM_OUTPUT_BUCKETS> l2_weights;
    std::array<std::array<f32, L2_OUT>, NUM_OUTPUT_BUCKETS> l2_biases;
    std::array<std::array<f32, L2_OUT>, NUM_OUTPUT_BUCKETS> l3_weights;
    std::array<f32, NUM_OUTPUT_BUCKETS> l3_biases;
};

static_assert(sizeof(ValueNetwork) == 37983808, "ValueNetwork layout does not match binary size");
static_assert(offsetof(ValueNetwork, l1_biases) % 64 == 0, "l1_biases must be 64-byte aligned");
static_assert(offsetof(ValueNetwork, l2_biases) % 64 == 0, "l2_biases must be 64-byte aligned");
static_assert(offsetof(ValueNetwork, l3_weights) % 64 == 0, "l3_weights must be 64-byte aligned");

struct alignas(64) PreparedWeights
{
    std::array<std::array<std::array<i8, L1_OUT * 4>, FT_SIZE / 4>, NUM_OUTPUT_BUCKETS> l1_weights_t;
    std::array<std::array<std::array<f32, L2_OUT>, 2 * L1_OUT>, NUM_OUTPUT_BUCKETS> l2_weights_t;

    [[nodiscard]] static PreparedWeights prepare(const ValueNetwork& net)
    {
        PreparedWeights pw {};
        for (usize b = 0; b < NUM_OUTPUT_BUCKETS; ++b)
        {
            for (usize c = 0; c < FT_SIZE / 4; ++c)
            {
                for (usize o = 0; o < L1_OUT; ++o)
                    for (usize lane = 0; lane < 4; ++lane)
                        pw.l1_weights_t[b][c][o * 4 + lane] = net.l1_weights[b][o][c * 4 + lane];
            }
            for (usize i = 0; i < 2 * L1_OUT; ++i)
                for (usize o = 0; o < L2_OUT; ++o) pw.l2_weights_t[b][i][o] = net.l2_weights[b][o][i];
        }
        return pw;
    }
};

struct alignas(64) FinnyEntry
{
    Accumulator<i16, FT_SIZE> acc;
    PieceArray<Bitboard> pieces {};
    bool initialized = false;

    [[nodiscard]] constexpr bool operator==(const FinnyEntry&) const = default;
};

struct alignas(64) StackEntry
{
    ColorArray<Accumulator<i16, FT_SIZE>> acc;
    ColorArray<u64> hash {};
    ColorArray<bool> valid {};
};

class Evaluator
{
public:

    [[nodiscard]] Score evaluate(const Position& pos, const ValueNetwork& net, const PreparedWeights& prep)
    {
#ifdef NNUE_PROFILE
        const u64 t0 = __rdtsc();
#endif
        ensure_accumulators(pos, net);
#ifdef NNUE_PROFILE
        const u64 t1 = __rdtsc();
#endif

        const usize ply = pos.game_ply();
        const Color stm = pos.side_to_move();
        const Color ntm = !stm;

        const auto& stm_acc = m_stack[ply].acc[stm];
        const auto& ntm_acc = m_stack[ply].acc[ntm];

        alignas(64) std::array<u8, FT_SIZE> hl1_act;
        alignas(64) std::array<u16, FT_SIZE / 4 + 8> nnz;
        usize nnz_count = op::crelu_pairwise_sparse<HALF_FT_SIZE, QA>(hl1_act.data(), stm_acc.data(), nnz.data(), 0);
        nnz_count += op::crelu_pairwise_sparse<HALF_FT_SIZE, QA>(
            hl1_act.data() + HALF_FT_SIZE, ntm_acc.data(), nnz.data() + nnz_count, HALF_FT_SIZE / 4
        );
#ifdef NNUE_PROFILE
        const u64 t2 = __rdtsc();
#endif

        const usize bucket = output_bucket(pos);

        alignas(64) std::array<f32, 2 * L1_OUT> hl2_act;
        op::forward_l1_sparse<FT_SIZE, L1_OUT, QA, QB>(
            hl2_act.data(), hl1_act.data(), nnz.data(), nnz_count, prep.l1_weights_t[bucket][0].data(),
            net.l1_biases[bucket].data()
        );
#ifdef NNUE_PROFILE
        const u64 t3 = __rdtsc();
#endif

        const f32 out = op::forward_l2_l3<2 * L1_OUT, L2_OUT>(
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

private:

    static constexpr usize MAX_PLY = 512;
    static constexpr usize MAX_INCREMENTAL_STEPS = 4;

    void ensure_accumulators(const Position& pos, const ValueNetwork& net)
    {
        const usize ply = pos.game_ply();
        __ASSERT__(ply < MAX_PLY);
        const u64 curr_hash = pos.hash_at(ply);

        for (Color persp : Color::all())
        {
            if (m_stack[ply].valid[persp] && m_stack[ply].hash[persp] == curr_hash) continue;

            const Piece our_king = Piece::make(persp, PieceType::KING);
            const usize min_ply = ply > MAX_INCREMENTAL_STEPS ? ply - MAX_INCREMENTAL_STEPS : 0;

            usize ancestor_ply = ply;
            bool found_ancestor = false;

            for (usize k = ply; k > min_ply; --k)
            {
                const StateInfo& st = pos.state_at(k);

                if (!st.last_move.is_none() && st.moved_piece == our_king)
                {
                    const u8 from_finny = king_bucket_info(persp, st.last_move.from()).finny_idx;
                    const u8 to_finny = king_bucket_info(persp, st.last_move.to()).finny_idx;
                    if (from_finny != to_finny) break;
                }

                const usize prev_ply = k - 1;
                if (m_stack[prev_ply].valid[persp] && m_stack[prev_ply].hash[persp] == pos.hash_at(prev_ply))
                {
                    ancestor_ply = prev_ply;
                    found_ancestor = true;
                    break;
                }
            }

            if (found_ancestor)
            {
                const KingBucketInfo info = king_bucket_info(persp, pos.king_square(persp));
                for (usize k = ancestor_ply + 1; k <= ply; ++k)
                {
                    if (pos.state_at(k).last_move.is_none())
                        m_stack[k].acc[persp] = m_stack[k - 1].acc[persp];
                    else
                        apply_incremental_step(
                            persp, info, pos.state_at(k), m_stack[k].acc[persp], m_stack[k - 1].acc[persp], net
                        );
                    m_stack[k].hash[persp] = pos.hash_at(k);
                    m_stack[k].valid[persp] = true;
                }
            }
            else
            {
                refresh_from_finny(persp, pos, m_stack[ply].acc[persp], net);
                m_stack[ply].hash[persp] = curr_hash;
                m_stack[ply].valid[persp] = true;
            }
        }
    }

    void refresh_from_finny(Color persp, const Position& pos, Accumulator<i16, FT_SIZE>& dst_acc, const ValueNetwork& net)
    {
#ifdef NNUE_PROFILE
        ++g_stats.refreshes;
#endif
        const KingBucketInfo info = king_bucket_info(persp, pos.king_square(persp));
        __ASSERT__(info.finny_idx < NUM_FINNY_BUCKETS);
        FinnyEntry& entry = m_finny[persp][info.finny_idx];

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

        op::update_finny_and_copy<FT_SIZE>(
            dst_acc.data(), entry.acc.data(), src_ptr, std::span<const usize> {adds.data(), num_adds},
            std::span<const usize> {subs.data(), num_subs}, net.l0_weights[0].data()
        );
    }

    static void apply_incremental_step(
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
            op::sub_add<FT_SIZE>(dst, src, w[sub1].data(), w[add1].data());
        }
        else if (flag == Move::CAPTURE)
        {
            const usize sub2 = feature_index(persp, info, st.captured_piece, to);
            const usize add1 = feature_index(persp, info, moved, to);
            op::sub_sub_add<FT_SIZE>(dst, src, w[sub1].data(), w[sub2].data(), w[add1].data());
        }
        else if (m.is_promotion())
        {
            const Piece promo = Piece::make(moved.color(), m.promotion_type());
            const usize add1 = feature_index(persp, info, promo, to);
            if (m.is_capture())
            {
                const usize sub2 = feature_index(persp, info, st.captured_piece, to);
                op::sub_sub_add<FT_SIZE>(dst, src, w[sub1].data(), w[sub2].data(), w[add1].data());
            }
            else
            {
                op::sub_add<FT_SIZE>(dst, src, w[sub1].data(), w[add1].data());
            }
        }
        else if (flag == Move::EN_PASSANT)
        {
            const Square cap_sq = to - pawn_push(moved.color());
            const usize sub2 = feature_index(persp, info, st.captured_piece, cap_sq);
            const usize add1 = feature_index(persp, info, moved, to);
            op::sub_sub_add<FT_SIZE>(dst, src, w[sub1].data(), w[sub2].data(), w[add1].data());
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
            op::sub_sub_add_add<FT_SIZE>(dst, src, w[sub1].data(), w[sub2].data(), w[add1].data(), w[add2].data());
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
            op::sub_sub_add_add<FT_SIZE>(dst, src, w[sub1].data(), w[sub2].data(), w[add1].data(), w[add2].data());
        }
        else
        {
            __ASSERT__(false);
            std::unreachable();
        }
    }

    ColorArray<std::array<FinnyEntry, NUM_FINNY_BUCKETS>> m_finny {};
    std::array<StackEntry, MAX_PLY> m_stack {};
};

} // namespace nnue
