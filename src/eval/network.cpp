#include "network.hpp"

alignas(64) const unsigned char VALUE_DATA[] = {
#ifndef CLANGD_IDE_PARSER
    #embed "network.nnue"
#else
    0
#endif
};
const size_t VALUE_DATA_SIZE = sizeof(VALUE_DATA);
