#include <cstdio>

#include "chess/magic.hpp"
#include "chess/position.hpp"

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stdin, nullptr, _IONBF, 0);

    init_magic();

    Position p1 = Position::startpos();
    p1.display();
    p1.display(false);

    Position p2 = Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -").value();

    p2.display();

    return 0;
}
