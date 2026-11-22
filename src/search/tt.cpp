#include "tt.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace
{

[[nodiscard]] constexpr Score score_to_tt(Score score, Ply ply)
{
    if (score >= MATE_THRESHOLD) return static_cast<Score>(score + ply);
    if (score <= -MATE_THRESHOLD) return static_cast<Score>(score - ply);
    return score;
}

[[nodiscard]] constexpr Score score_from_tt(Score score, Ply ply)
{
    if (score >= MATE_THRESHOLD) return static_cast<Score>(score - ply);
    if (score <= -MATE_THRESHOLD) return static_cast<Score>(score + ply);
    return score;
}

} // namespace

TranspositionTable::TranspositionTable(usize megabytes)
{
    resize(megabytes);
}

void TranspositionTable::resize(usize megabytes)
{
    const usize bytes = megabytes * 1024 * 1024;
    usize num_clusters = bytes / sizeof(TTCluster);

    // Round down to the nearest power of 2 for fast bitmask indexing
    if (num_clusters == 0)
        num_clusters = 1;
    else
        num_clusters = std::bit_floor(num_clusters);

    if (table.size() == num_clusters) return;

    cluster_mask = num_clusters - 1;
    table.resize(num_clusters);
    m_entries = table.data();
    clear();
}

void TranspositionTable::clear()
{
    if (m_entries != nullptr) std::memset(m_entries, 0, table.size() * sizeof(TTCluster));
    current_age = 0;
}

void TranspositionTable::new_search()
{
    current_age = static_cast<u8>((current_age + 1) & 0x3F);
}

bool TranspositionTable::probe(u64 key, Ply ply, TTEntry& out)
{
    __ASSERT__(m_entries != nullptr);
    TTCluster& cluster = m_entries[key & cluster_mask];

    for (auto& entry : cluster.entries)
    {
        const Bound b = entry.bound();
        if (entry.key == key && b != Bound::NONE)
        {
            if (entry.age() != current_age) entry.set_bound_age(b, current_age);
            out = entry;
            out.score = score_from_tt(out.score, ply);
            return true;
        }
    }

    return false;
}

void TranspositionTable::store(u64 key, Ply depth, Ply ply, Score score, Bound bound, Move best_move, Score static_eval)
{
    __ASSERT__(m_entries != nullptr);
    __ASSERT__(bound.raw != 0);
    __ASSERT__(score > -INF && score < INF);

    TTCluster& cluster = m_entries[key & cluster_mask];

    TTEntry* target = &cluster.entries[0];
    bool same_position = false;
    i32 worst_priority = 1'000'000;

    for (auto& entry : cluster.entries)
    {
        const Bound b = entry.bound();

        // Empty entry slot
        if (b == Bound::NONE)
        {
            target = &entry;
            break;
        }

        // Existing entry match
        if (entry.key == key)
        {
            target = &entry;
            same_position = true;
            break;
        }

        // Prefer replacing stale entries and shallow depths
        const i32 age_diff = static_cast<i32>((static_cast<u32>(current_age) - static_cast<u32>(entry.age())) & 0x3Fu);
        const i32 priority = static_cast<i32>(entry.depth) + (b == Bound::EXACT ? 2 : 0) - (age_diff * 4);

        if (priority < worst_priority)
        {
            worst_priority = priority;
            target = &entry;
        }
    }

    const i32 age_diff = static_cast<i32>((static_cast<u32>(current_age) - static_cast<u32>(target->age())) & 0x3Fu);
    const bool replace = !same_position || depth >= target->depth ||
                         (bound == Bound::EXACT && depth > 0 && depth >= target->depth - 2) || age_diff > 2;

    if (replace)
    {
        // Only update move if not empty, and do not overwrite a proven move on fail-low
        if (!best_move.is_none())
        {
            if (!same_position || bound != Bound::UPPER || target->move.is_none()) target->move = best_move;
        }
        else if (!same_position)
        {
            target->move = Move::NONE;
        }

        // Preserve static eval across probes if already recorded
        if (static_eval != NO_EVAL)
            target->static_eval = static_eval;
        else if (!same_position)
            target->static_eval = NO_EVAL;

        target->key = key;
        target->score = score_to_tt(score, ply);
        target->depth = static_cast<i8>(std::clamp(depth, -128, 127));
        target->set_bound_age(bound, current_age);
    }
    else
    {
        if (!best_move.is_none() && target->move.is_none()) target->move = best_move;
        if (static_eval != NO_EVAL && target->static_eval == NO_EVAL) target->static_eval = static_eval;
        // Refresh age so the entry is retained
        if (target->age() != current_age) target->set_bound_age(target->bound(), current_age);
    }
}

usize TranspositionTable::get_hashfull() const
{
    if (table.empty()) return 0;

    usize used = 0;
    const usize sample_size = std::min(table.size(), static_cast<usize>(250)); // 1000 entries

    for (usize i = 0; i < sample_size; ++i)
    {
        for (const auto& entry : table[i].entries)
            if (entry.bound() != Bound::NONE && entry.age() == current_age) used++;
    }

    return (used * 1000) / (sample_size * 4);
}