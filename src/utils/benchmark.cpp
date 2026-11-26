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
    {"3r1rk1/1p1q1p1p/p5p1/P6n/3nN3/2QB1R2/1P4PP/R1B3K1 b - - 1 19", "d4f3"},
    {"8/p2R4/k1p1r3/Pp2p3/1P2Np2/2r4P/2P5/2K5 w - - 3 38", "e4c3"},
    {"6k1/3br1p1/p2p1q1Q/5P2/4P1R1/p6P/6PK/1r6 w - - 0 44", "h6f6"},
    {"8/Q4Rk1/6pp/3q4/8/6PP/P4P1K/2r5 b - - 0 36", "d5f7"},
    {"5rk1/2b2pp1/2q2n1p/2N4P/1pP2P2/3QP3/rB3P2/2KR2R1 b - - 1 31", "a2b2"},
    {"2rq1rk1/bp3ppp/8/3pB3/1P4b1/P3P3/4BPPP/2RQ1RK1 b - - 0 21", "c8c1"},
    {"2R5/5ppk/1pB3r1/p3PN2/P4pn1/1P5p/2P1KP2/8 b - - 0 40", "g6c6"},
    {"1r3rk1/1B3ppp/p7/5b2/3P4/P6P/5PP1/2R2RK1 b - - 0 24", "b8b7"},
    {"r5k1/2p1qb1p/1p1P4/p3pp2/2B5/P6P/1P3PP1/R3R1K1 w - - 1 26", "d6e7"},
    {"5b1k/2pn1p1p/3p3P/4r1Q1/8/4P2P/1qP2P2/2KR2R1 w - - 0 26", "c1b2"},
    {"r2r1k2/p5pp/1p1R1p2/4p3/bP5P/P2R4/4BPP1/6K1 w - - 4 29", "d6d8"},
    {"r4rk1/ppp1qppp/8/3p4/3n4/3BP3/PP2QPPP/R4RK1 w - - 0 13", "e3d4"},
    {"6k1/R4pp1/7p/1B2q3/1n2p3/4P1P1/1P2QPKP/2r5 b - - 2 27", "b4c2"},
    {"r1bq3k/p1p2R2/2p3Q1/8/5b2/P1NP4/1PPK2PP/4r2n w - - 9 24", "f7f4"},
    {"2kr1b1r/pbpp1ppp/1p2pq1n/3Pn1B1/4P3/2N2N2/PPP1BPPP/R2Q1RK1 b - - 2 9", "e5f3"},
    {"8/8/4p3/3pPppk/2pP1P2/2P3P1/3bK3/3N4 b - - 0 50", "g5f4"},
    {"r1b2bnr/pp1nkqp1/2p4p/5Q2/4PB2/2N5/PPP2PPP/2KRR3 w - - 6 14", "c3d5"},
    {"b7/8/1P4p1/4p3/P1K1P2p/2P2P2/4B1k1/8 b - - 0 46", "h4h3"},
    {"r4rk1/pp3p1p/1bn1Nqp1/7Q/5B2/6P1/P2RPPBP/5RK1 b - - 0 18", "g6h5"},
    {"6k1/1R3p2/2p3p1/8/p1P5/5QKP/PP4P1/4r1q1 b - - 6 34", "e1e3"},
    {"rn2k2r/pQbq1bpp/2p1pn2/8/2BPP3/2N2P2/PP2N1PP/R1B1K2R b KQkq - 0 12", "c7g3"},
    {"r6k/1p3p2/q6p/3Q1R2/np1P4/8/P2N1P2/K1R5 b - - 0 38", "a4c3"},
    {"8/pp6/2k2p2/3p1Pp1/1P1P2Pp/3K3P/2B5/8 w - - 1 38", "b4b5"},
    {"8/p1k4p/1pn3pP/5BP1/2P2P2/P1K5/8/8 b - - 0 36", "g6f5"},
    {"8/8/2p5/k2p1pp1/3P4/K2PP1P1/8/8 b - - 2 41", "c6c5"},
    {"8/1b3kp1/p2Bp3/1p6/7Q/P7/1P1p1PP1/7K b - - 0 36", "d2d1q"},
    {"8/8/8/8/3pk1P1/2r4P/4R2K/8 b - - 1 59", "e4f3"},
    {"8/8/1p6/1P4p1/4K2k/p7/N7/8 b - - 3 68", "g5g4"},
    {"8/pR3pkp/r3p1p1/4q3/4p1P1/3bP2P/1R1Q2K1/8 b - - 1 39", "a6a1"},
    {"8/P1k2ppp/1R6/2n5/3p4/3B2P1/r5PP/6K1 w - - 3 34", "b6a6"},
    {"8/7k/4BKp1/2B3P1/8/6n1/8/1b6 w - - 43 67", "f6f7"},
    {"1k1r3r/ppp1bpp1/1nbq3p/5B2/8/7P/PPQ2PP1/RNBR2K1 w - - 4 17", "d1d6"},
    {"6k1/1b2rppp/3R1n2/1B2p3/1p2P3/Pr3P2/6PP/R6K w - - 0 24", "d6d8"},
    {"r5r1/2qbn1pk/p3p2p/4Pp1P/1ppP1BQ1/1P1B4/P7/RN2K1R1 w Q - 1 26", "b3c4"},
    {"8/3r4/4K2k/5Pp1/8/8/8/8 w - - 0 59", "e6d7"},
    {"8/p7/P7/5kpp/1R6/2N3P1/1n6/2K5 b - - 0 40", "b2d3"},
    {"8/5p2/4p1p1/2K1P1Pp/5P2/6P1/3k4/8 w - - 6 44", "c5d6"},
    {"r2q3k/5Q1p/pp4p1/8/2B5/7P/Pb3PP1/4R1K1 w - - 0 23", "e1e7"},
    {"4R3/8/5K2/5p2/5k1p/2pP4/4p1P1/8 b - - 0 63", "c3c2"},
    {"r3kb1r/pp3ppp/q1n1P3/2pp1Q2/3P4/8/PPPBNPPP/R3K2R b KQkq - 0 13", "a6e2"},
    {"4k2r/1b1n1ppp/p3p3/1p2P3/4NB2/P4N2/2r1BPPP/3R2K1 b k - 0 19", "b7e4"},
    {"3r1rk1/pppq1ppp/2n1b3/3nP3/8/P3P1P1/1P1PN1BP/R1BQ1RK1 b - - 0 13", "d5e3"},
    {"7Q/8/3r2p1/3pn1k1/3Npr2/8/P3K3/8 w - - 4 50", "h8e5"},
    {"8/8/4b2N/4P1p1/8/7k/5K2/8 b - - 1 56", "h3h4"},
    {"r7/pp3kpB/2nq3p/3p4/3p4/Q5P1/PP2P2P/6K1 w - - 0 25", "a3d6"},
    {"8/8/8/3kQ3/8/2p5/P4PPK/8 b - - 0 62", "d5e5"},
    {"2r3k1/1p2ppbp/p3q3/3NPp2/6P1/8/PPP1Q3/2KR4 w - - 0 23", "g4f5"},
    {"r3r1k1/pp1R1B1p/5qpB/2b4n/8/8/PPP2PPP/R3Q1K1 b - - 0 20", "f6f7"},
    {"3rr1k1/1p2npp1/p6p/3N1b2/8/1P3N2/P2RBPPP/2qR2K1 w - - 0 25", "d5e7"},
    {"5r2/3R1p1k/1p3P2/5KP1/2p5/3p4/8/8 w - - 1 40", "g5g6"},
}};

inline constexpr u64 THINK_TIME_MS = 500;

template <bool silent>
void run_benchmark()
{
    auto main_state = std::make_unique<SearchState>();
    auto tt = std::make_unique<TranspositionTable>(64);
    main_state->tt = tt.get();

    usize i = 0;
    u32 n_passed = 0;
    std::vector<std::pair<usize, Move>> failed_pos {};
    for (const auto& test_pos : POSITIONS)
    {
        tt->clear();
        Position pos = Position::from_fen(test_pos.fen).value();
        Ply depth = launch_search(pos, 99, THINK_TIME_MS, THINK_TIME_MS, 9999999999, main_state.get(), true);
        if (!silent)
        {
            const auto nps = (main_state->nodes * 1000) / THINK_TIME_MS;
            const auto uci = main_state->best_move.to_uci();
            bool passed = false;
            if (uci == test_pos.move)
            {
                passed = true;
                n_passed++;
            }
            else
            {
                failed_pos.push_back(std::make_pair(i, main_state->best_move));
            }
            i++;
            std::println("{:3d}: depth {:2d} nps {:7d} bestmove {:5} {}", i, depth, nps, uci, passed ? "[PASSED]" : "[FAILED]");
        }
    }
    if (!silent)
    {
        std::println("PASSED: {}/{}", n_passed, NB_POSITIONS);
        std::println("FAILED:");
        for (auto failed : failed_pos)
            std::println("  {} (expected {}, got {})", POSITIONS[failed.first].fen, POSITIONS[failed.first].move, failed.second);
    }
}

template void run_benchmark<true>();
template void run_benchmark<false>();