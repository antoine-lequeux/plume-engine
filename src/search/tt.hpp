#pragma once

#include "chess/defines.hpp"

#include <array>
#include <type_traits>
#include <vector>

struct Bound
{
    u8 raw;

    constexpr Bound() : raw(0) {}
    explicit constexpr Bound(u8 v) : raw(v) {}

    static const Bound NONE;
    static const Bound EXACT;
    static const Bound LOWER;
    static const Bound UPPER;

    constexpr bool operator==(this Bound self, Bound other) { return self.raw == other.raw; }
};

inline constexpr Bound Bound::NONE {0};
inline constexpr Bound Bound::EXACT {1};
inline constexpr Bound Bound::LOWER {2};
inline constexpr Bound Bound::UPPER {3};

struct alignas(16) TTEntry
{
    u64 key = 0;
    Move move = Move::NONE;
    Score score = 0;
    i8 depth = 0;
    u8 bound_age = 0; // bits [0..1] = bound, bits [2..7] = age
    Score static_eval = NO_EVAL;

    [[nodiscard]] constexpr Bound bound() const { return Bound {static_cast<u8>(bound_age & 0x3)}; }
    [[nodiscard]] constexpr u8 age() const { return static_cast<u8>(bound_age >> 2); }
    constexpr void set_bound_age(Bound b, u8 age) { bound_age = static_cast<u8>(b.raw | (age << 2)); }
};

static_assert(sizeof(TTEntry) == 16);
static_assert(std::is_trivially_copyable_v<TTEntry>);

struct alignas(64) TTCluster
{
    std::array<TTEntry, 4> entries {};
};

static_assert(sizeof(TTCluster) == 64);
static_assert(std::is_trivially_copyable_v<TTCluster>);

class TranspositionTable
{
public:

    TranspositionTable() = default;
    explicit TranspositionTable(usize megabytes);
    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;
    TranspositionTable(TranspositionTable&&) = delete;
    TranspositionTable& operator=(TranspositionTable&&) = delete;

    void resize(usize megabytes);
    void clear();
    void new_search();

    void prefetch(u64 key) const
    {
        __ASSERT__(m_entries != nullptr);
        __builtin_prefetch(&m_entries[key & cluster_mask]);
    }

    void store(u64 key, i32 depth, Ply ply, Score score, Bound bound, Move best_move, Score static_eval = NO_EVAL);
    [[nodiscard]] bool probe(u64 key, Ply ply, TTEntry& out) const;
    [[nodiscard]] usize get_hashfull() const;

private:

    std::vector<TTCluster> table;
    TTCluster* m_entries = nullptr;
    u64 cluster_mask = 0;
    u8 current_age = 0;
};