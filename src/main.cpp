#include <cstdio>

#include "chess/magic.hpp"
#include "utils/uci.hpp"

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stdin, nullptr, _IONBF, 0);

    init_magic();

    uci_loop();

    return 0;
}
