#include "uci.hpp"

#include "chess/movegen.hpp"

#include <chrono>
#include <iostream>
#include <iterator>
#include <print>

namespace
{
inline u64 count_nodes(Position& pos, u8 depth)
{
    if (depth == 0) return 1;

    MoveList list;
    generate_moves(pos, list);
    filter_legal_moves(pos, list);

    if (depth <= 1) return list.size();

    u64 nodes = 0;
    for (Move mv : list)
    {
        pos.make_move(mv);
        nodes += count_nodes(pos, depth - 1);
        pos.unmake_move(mv);
    }

    return nodes;
}

inline void launch_perft(Position& pos, u8 max_depth)
{
    MoveList list;
    generate_moves(pos, list);
    filter_legal_moves(pos, list);

    const auto start = std::chrono::steady_clock::now();

    u64 total = 0;
    for (Move mv : list)
    {
        pos.make_move(mv);
        u64 nodes = count_nodes(pos, max_depth - 1);
        pos.unmake_move(mv);
        total += nodes;
        std::println("{}: {}", mv, nodes);
    }

    const auto end = std::chrono::steady_clock::now();
    const std::chrono::duration<f64> duration_seconds = end - start;
    const f64 seconds = duration_seconds.count();
    const f64 milliseconds = duration_seconds.count() * 1000.0;
    const f64 nps = static_cast<f64>(total) / seconds;

    std::println();
    std::println("Nodes searched: {}", total);
    std::println("Time: {:.0f}ms", milliseconds);
    std::println("NPS: {}", static_cast<u32>(nps));
}

inline void launch_enum(Position& pos, u8 max_depth)
{
    for (u8 d = 1; d <= max_depth; d++)
    {
        const auto start = std::chrono::steady_clock::now();
        u64 nodes = count_nodes(pos, d);
        const auto end = std::chrono::steady_clock::now();
        const std::chrono::duration<f64> duration_seconds = end - start;
        const f64 milliseconds = duration_seconds.count() * 1000.0;
        std::println("Depth: {}, positions: {}, time: {:.0f}ms", d, nodes, milliseconds);
    }
}
} // namespace

void uci_loop()
{
    Position pos = Position::startpos();

    std::string line;
    while (std::getline(std::cin, line))
    {
        std::istringstream iss(line);
        std::vector<std::string> tokens {std::istream_iterator<std::string> {iss}, std::istream_iterator<std::string> {}};
        if (tokens.empty()) continue;

        const std::string& cmd = tokens[0];

        if (cmd == "position")
        {
            if (tokens.size() >= 2)
            {
                usize moves_idx = 0;
                if (tokens[1] == "startpos")
                {
                    pos = Position::startpos();
                    moves_idx = 2;
                }
                else if (tokens[1] == "fen" && tokens.size() >= 6)
                {
                    std::string fen = "";
                    moves_idx = 2;
                    while (moves_idx < tokens.size() && tokens[moves_idx] != "moves")
                    {
                        fen += tokens[moves_idx] + " ";
                        moves_idx++;
                    }
                    auto res = Position::from_fen(fen);
                    if (res)
                        pos = res.value();
                    else
                        std::println(stderr, "Error: {}", res.error());
                }

                if (moves_idx < tokens.size() && tokens[moves_idx] == "moves")
                {
                    moves_idx++;
                    for (usize i = moves_idx; i < tokens.size(); i++)
                    {
                        MoveList list;
                        generate_moves(pos, list);
                        filter_legal_moves(pos, list);
                        for (Move mv : list)
                        {
                            if (mv.to_uci() == tokens[i])
                            {
                                pos.make_move(mv);
                                break;
                            }
                        }
                    }
                }
            }
        }
        else if (cmd == "d" || cmd == "display")
        {
            pos.display();
        }
        else if (cmd == "go")
        {
            auto get_depth_safe = [](const std::string& tok) -> u8 {
                u8 depth = 0;
                auto [_, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), depth);
                if (ec == std::errc::invalid_argument)
                    std::println(stderr, "The argument is not a number");
                else if (ec == std::errc::result_out_of_range || depth < 1 || depth > 64)
                    std::println(stderr, "Depth must be between 1 and 64");
                else
                    return depth;

                return 0;
            };
            for (usize i = 1; i < tokens.size(); i++)
                if (tokens[i] == "perft" && i + 1 < tokens.size())
                {
                    u8 depth = get_depth_safe(tokens[++i]);
                    if (depth > 0) launch_perft(pos, depth);
                }
                else if (tokens[i] == "enum" && i + 1 < tokens.size())
                {
                    u8 depth = get_depth_safe(tokens[++i]);
                    if (depth > 0) launch_enum(pos, depth);
                }
        }
        else if (cmd == "quit")
        {
            break;
        }
    }
}
