#include "benchmark.hpp"
#include "search/search.hpp"

#include <print>
#include <string_view>
#include <utility>

struct TestPosition
{
    std::string_view fen;
    std::string_view move;
};

inline constexpr u64 NB_POSITIONS = 50;

inline constexpr std::array<TestPosition, NB_POSITIONS> POSITIONS = {{
    {"8/R4pk1/p5p1/2n1P1p1/2P3P1/2Nr3P/5K2/8 b - - 2 46", "d3c3"},
    {"5Q2/7p/5P1P/3K4/1q6/8/k7/8 b - - 0 55", "b4f8"},
    {"2R2r2/6pk/7p/3pQ2P/5PP1/1P6/3B4/1q2K3 w - - 0 49", "c8c1"},
    {"3r1rk1/6p1/p7/1p2Bn1R/5P2/3p4/PP6/3B3K w - - 6 41", "d1b3"},
    {"rn3rk1/pp3p1p/1qp1b1pB/4P3/8/3R1Q2/PPP3PP/2K3bR w - - 0 15", "f3f6"},
    {"8/6p1/p4p1k/1p1R3P/8/1P4R1/P4PK1/1q6 b - - 4 52", "b1e4"},
    {"8/7p/3q2p1/2p5/2N2P1P/6K1/6P1/2k5 w - - 0 47", "c4d6"},
    {"8/7p/p1kp2p1/8/4PP2/2K4P/r2R2P1/8 b - - 1 38", "a2d2"},
    {"6Q1/8/5b1p/2p2p1k/5Pb1/4K3/1p6/8 w - - 2 59", "g8f7"},
    {"2k5/7p/6p1/5n2/4B3/1P6/K6P/8 w - - 1 47", "e4f5"},
    {"r4rk1/p2q1ppp/2pb2n1/8/8/5N1P/PPPP1P2/RNBQR1K1 w - - 1 13", "e1e3"},
    {"4r3/8/1p1kP3/p4K1p/8/8/PP6/4R3 w - - 9 38", "e1d1"},
    {"2k4r/ppp5/4R1p1/8/3P1PP1/1PP5/P4KP1/R6r b - - 2 31", "h1a1"},
    {"7k/5p2/p3pBq1/1p1pP3/3Pb3/7P/PPrQ1RPK/8 b - - 3 40", "h8h7"},
    {"3b2k1/p4pp1/1pQ3p1/2p2q2/5P2/1P2B3/P4P1P/7K w - - 0 30", "c6e8"},
    {"r4rk1/p4ppp/2pb2n1/8/8/3P1N1q/PPP2P2/RNBQR1K1 w - - 0 14", "f3g5"},
    {"5rk1/1p1nbpp1/p1n4p/4p3/8/1N4P1/PP2PPKP/3R1R2 w - - 0 19", "d1d7"},
    {"r2q2k1/1p3rpp/p1p1Qp2/8/8/1P2n1P1/PB4PP/R4RK1 w - - 4 21", "e6e3"},
    {"8/3b4/2p2kp1/NpPp4/1P1P2KP/8/8/8 w - - 1 46", "g4f4"},
    {"3q2k1/pp3p2/5N2/2b2Q1r/5P1r/8/PPP1R2P/7K b - - 0 32", "g8h8"},
    {"r3r1k1/2q2R1p/p1n1p1p1/1p1p4/3P3b/P3PN1P/1PB3P1/R6K w - - 0 26", "f7c7"},
    {"r1b3k1/pp3pbp/4p1p1/2B3q1/1PP5/P7/2Q1BPPP/4K2R b K - 0 20", "g5g2"},
    {"1R6/8/8/p7/k1K5/1p2p3/8/8 b - - 3 45", "e3e2"},
    {"2k4r/p6p/5n2/8/PpR1P3/1N3P2/1n1r2P1/3N1RK1 b - - 1 27", "b2c4"},
    {"5r1k/2b1Q1pp/p7/8/7q/PN6/1P2R2P/7K b - - 1 32", "f8f1"},
    {"r4rk1/bp3pp1/pp2p2p/P2bP3/Q3Pq2/2B5/5PPP/R1R2BK1 w - - 0 23", "e4d5"},
    {"r7/2P1kpp1/7p/1B6/1P6/7P/3K1PP1/8 w - - 1 43", "b5a6"},
    {"6k1/1b1r1pp1/p6p/1p2q3/8/P4P1P/1P1Q2P1/3R1N1K b - - 1 32", "d7d2"},
    {"1k6/p7/p3p1pp/3pP3/2qB1PP1/1rP5/1R4R1/K7 w - - 0 44", "b2b3"},
    {"6k1/5pp1/p1P5/6Kp/5P1P/7q/P3Q3/8 b - - 3 44", "h3g3"},
    {"8/1p6/p2k2p1/3Bp2p/5p1P/2P2PP1/PP1K4/8 b - - 0 39", "f4g3"},
    {"7k/pQR4p/6p1/4PqP1/4r3/1PK5/P5PP/8 b - - 12 33", "f5e5"},
    {"1rb1r3/ppqn3k/7p/5p2/2PpB1Q1/P2P2P1/P4P1P/1R4K1 w - - 0 20", "g4f5"},
    {"4r2k/5P1p/p6q/1p6/8/5pr1/PPP4P/3R3K w - - 0 38", "f7e8q"},
    {"3r1rk1/1p3p1p/p2R1p2/2p1p3/4P1P1/1b2KN1P/1qP2PB1/3Q3R b - - 6 19", "b3c2"},
    {"5k2/7p/5bpP/3B4/1pq2P2/8/6P1/4R2K w - - 1 43", "d5c4"},
    {"3rnr1k/p1q1b1pp/1pb1Bp2/2p1P2Q/5P2/PP2P1P1/1BP4P/1R3RK1 w - - 3 19", "e6f5"},
    {"2R5/p2r1k1p/5qpP/3r1pQ1/4p1P1/4P3/P4R2/6K1 w - - 1 44", "c8f8"},
    {"rn2k2r/p3b1pp/4p1n1/2p1Pp2/8/2P1BbP1/PP2K1BP/RN5R w kq - 0 14", "g2f3"},
    {"6k1/p4ppp/2p5/q7/2Pp2P1/3P4/P1P2R1N/4Q2K b - - 0 30", "a5e1"},
    {"r1b2rk1/ppppb3/4p3/5p1Q/8/2PB2qN/PP4P1/4RR1K w - - 0 26", "d3f5"},
    {"8/R3b3/3p1k2/2PPn1p1/4K3/8/8/8 w - - 0 52", "a7a8"},
    {"4r1k1/p5pp/1p3n2/2p3N1/1nPp4/1N1P1Q2/q5PP/5RK1 w - - 0 25", "f3b7"},
    {"5rk1/ppp1qppp/5n2/8/8/3b4/PP1N1PPP/R3R1K1 w - - 0 19", "e1e7"},
    {"r1b2rk1/p5bp/2p3p1/3p1p2/q2PnB2/2N1PN1P/5PP1/2R1KB1R w K - 0 17", "c3a4"},
    {"6k1/4Rpbp/3p2p1/p2P1qQ1/1p3N2/1P5P/r5P1/6K1 w - - 2 27", "e7e8"},
    {"r6r/3b1kp1/2p1p1p1/p1P2p2/P2P4/1B2RQ2/5PPq/1R3K2 b - - 1 32", "h2h1"},
    {"r4k1r/pp2ppbp/2nN2p1/5q2/6b1/2P2N2/PP4PP/2RQR2K w - - 8 20", "d6f5"},
    {"3R1nk1/5p1p/1q2p1pP/2N3P1/1P1p4/K7/8/8 w - - 2 45", "d8f8"},
    {"8/p7/2bp4/1pp1k1p1/4N1P1/1P1PK3/P1P5/8 b - - 3 38", "c6e4"},
}};

inline constexpr u64 THINK_TIME_MS = 400;

static std::atomic_bool stop_search {false};

template <bool pgo>
void run_benchmark()
{
    auto main_state = std::make_unique<SearchState>();
    main_state->stop = &stop_search;
    auto tt = std::make_unique<TranspositionTable>(64);
    main_state->tt = tt.get();

    usize i = 1;
    u32 n_passed = 0;
    std::vector<std::pair<usize, Move>> failed_pos {};
    for (const auto& test_pos : POSITIONS)
    {
        tt->clear();
        main_state->reset();
        stop_search = false;
        Position pos = Position::from_fen(test_pos.fen).value();
        const u64 true_search_time = pgo ? (THINK_TIME_MS * 6) / (i / 5 + 1) : THINK_TIME_MS;
        Ply depth = launch_search(pos, 99, true_search_time, true_search_time, 9999999999, main_state.get(), true);
        if (!pgo)
        {
            const auto nps = (main_state->nodes * 1000) / true_search_time;
            const auto uci = main_state->best_move.to_uci();
            bool passed = false;
            if (uci == test_pos.move)
            {
                passed = true;
                n_passed++;
            }
            else
            {
                failed_pos.push_back(std::make_pair(i - 1, main_state->best_move));
            }
            std::println("{:3d}: depth {:2d} nps {:7d} bestmove {:5} {}", i, depth, nps, uci, passed ? "[PASSED]" : "[FAILED]");
        }
        i++;
    }
    if (!pgo)
    {
        std::println("PASSED: {}/{}", n_passed, NB_POSITIONS);
        if (failed_pos.size() > 0)
        {
            std::println("FAILED:");
            for (auto failed : failed_pos)
                std::println(
                    "  {} (expected {}, got {})", POSITIONS[failed.first].fen, POSITIONS[failed.first].move, failed.second
                );
        }
    }
}

template void run_benchmark<true>();
template void run_benchmark<false>();