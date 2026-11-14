#include <cstdio>
#include <print>

int main()
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stdin, nullptr, _IONBF, 0);

    std::println("Hello World");

    return 0;
}