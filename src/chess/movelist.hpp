#pragma once

#include "defines.hpp"

// The max number of legal moves is 218 but we need to store pseudo-legal moves, so potentially up to 256
constexpr usize MAX_MOVES = 256;

class MoveList
{
public:

    constexpr MoveList() = default;

    constexpr void push_back(Move mv)
    {
        [[assume(m_size < MAX_MOVES)]];
        m_moves[m_size++] = mv;
    }

    [[nodiscard]] constexpr Move operator[](usize index) const
    {
        [[assume(index < MAX_MOVES)]];
        return m_moves[index];
    }

    [[nodiscard]] constexpr Move& operator[](usize index)
    {
        [[assume(index < MAX_MOVES)]];
        return m_moves[index];
    }

    constexpr void clear() { m_size = 0; }

    constexpr void pop_back()
    {
        [[assume(m_size > 0)]];
        m_size--;
    }

    constexpr void remove(usize index)
    {
        [[assume(index < m_size)]];
        m_moves[index] = m_moves[--m_size];
    }

    constexpr void set_size(usize n)
    {
        [[assume(n <= MAX_MOVES)]];
        m_size = static_cast<u32>(n);
    }

    [[nodiscard]] constexpr usize size() const { return m_size; }
    [[nodiscard]] constexpr usize len() const { return m_size; }
    [[nodiscard]] constexpr bool empty() const { return m_size == 0; }
    [[nodiscard]] constexpr usize capacity() const { return MAX_MOVES; }

    constexpr void set_king_start() { m_king_start = m_size; }
    [[nodiscard]] constexpr usize king_start() const { return m_king_start; }
    [[nodiscard]] constexpr usize get_king_start() const { return m_king_start; }

    [[nodiscard]] constexpr bool contains(Move mv) const
    {
        for (usize i = 0; i < m_size; ++i)
            if (m_moves[i] == mv) return true;
        return false;
    }

    [[nodiscard]] constexpr const Move* begin() const { return m_moves.data(); }
    [[nodiscard]] constexpr const Move* end() const { return m_moves.data() + m_size; }

    [[nodiscard]] constexpr Move* begin() { return m_moves.data(); }
    [[nodiscard]] constexpr Move* end() { return m_moves.data() + m_size; }

    [[nodiscard]] constexpr const Move* data() const { return m_moves.data(); }
    [[nodiscard]] constexpr Move* data() { return m_moves.data(); }

private:

    alignas(16) std::array<Move, MAX_MOVES> m_moves;
    u32 m_size = 0;
    u32 m_king_start = 0;
};
