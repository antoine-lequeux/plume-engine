#include "zobrist.hpp"
#include "defines.hpp"
#include "position.hpp"

namespace zobrist
{

u64 compute_hash(const Position& pos)
{
    u64 h = 0;
    for (Square sq : pos.occupancy()) h ^= piece_key(pos.piece_at(sq), sq);

    if (pos.side_to_move() == Color::BLACK) h ^= side_key();

    h ^= castling_key(pos.state().castling_rights);
    if (pos.state().ep_square != Square::NONE) h ^= ep_key(pos.state().ep_square);

    return h;
}
} // namespace zobrist