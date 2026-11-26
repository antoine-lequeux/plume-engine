#include <cstdio>

#include "chess/magic.hpp"
#include "utils/benchmark.hpp"
#include "utils/uci.hpp"

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stdin, nullptr, _IONBF, 0);

    init_magic();

    if (argc > 1 && std::string_view(argv[1]) == "bench")
    {
        run_benchmark<true>();
        return 0;
    }

    uci_loop();

    return 0;
}
