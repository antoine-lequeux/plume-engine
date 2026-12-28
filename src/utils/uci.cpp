#include "uci.hpp"

#include "benchmark.hpp"
#include "chess/movegen.hpp"
#include "eval/eval.hpp"
#include "eval/nnue.hpp"
#include "search/search.hpp"

#ifdef TUNING
    #include "search/tune.hpp"
#endif

#include <chrono>
#include <iostream>
#include <iterator>
#include <optional>
#include <print>
#include <thread>

#ifdef TUNING
    #include "eval/hcetuner.hpp"
#endif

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

static std::atomic_bool stop_search {false};
static std::thread search_thread;

static void stop_search_thread()
{
    if (search_thread.joinable())
    {
        stop_search = true;
        search_thread.join();
    }
}

void uci_loop()
{
    Position pos = Position::startpos();

    auto main_state = std::make_unique<SearchState>();
    main_state->stop = &stop_search;
    auto tt = std::make_unique<TranspositionTable>(64);
    main_state->tt = tt.get();

    std::string line;
    while (std::getline(std::cin, line))
    {
        std::istringstream iss(line);
        std::vector<std::string> tokens {std::istream_iterator<std::string> {iss}, std::istream_iterator<std::string> {}};
        if (tokens.empty()) continue;

        const std::string& cmd = tokens[0];

        auto get_integer_safe = []<std::integral T>(const std::string& tok, T min, T max) -> std::optional<T> {
            T result = 0;
            auto [_, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), result);
            if (ec == std::errc::invalid_argument)
                std::println(stderr, "The argument is not a number, got {}", tok);
            else if (ec == std::errc::result_out_of_range || result < min || result > max)
                std::println(stderr, "Value must be between {} and {}, got {}", min, max, tok);
            else
                return std::optional(result);

            return std::nullopt;
        };

        if (cmd == "uci")
        {
            std::println("id name Plume 3.7");
            std::println("id author Antoine Lequeux");
            std::println("option name Hash type spin default 64 min 1 max 65536");
#ifdef TUNING
            for (const auto& param : tune::tunable_registry())
            {
                std::cout << "option name " << param.name << " type spin default " << *param.ptr << " min " << param.min
                          << " max " << param.max << "\n";
            }
#endif
            std::println("uciok");
        }
#ifdef TUNING
        else if (cmd == "json")
            tune::print_config_json();
#endif
        else if (cmd == "isready")
        {
            main_state->output.write_sync("readyok\n");
        }
        else if (cmd == "ucinewgame")
        {
            stop_search_thread();
            pos = Position::startpos();
            tt->clear();
            main_state->reset();
        }
        else if (cmd == "clear")
        {
            stop_search_thread();
            tt->clear();
            main_state->reset();
        }
        else if (cmd == "setoption")
        {
            stop_search_thread();

            if (tokens.size() >= 5 && tokens[1] == "name")
            {
                if (tokens[2] == "Hash" && tokens[3] == "value")
                {
                    if (auto res = get_integer_safe(tokens[4], usize {1}, usize {65536})) main_state->tt->resize(res.value());
                }
#ifdef TUNING
                else if (tokens[3] == "value")
                {
                    for (auto& param : tune::tunable_registry())
                    {
                        if (tokens[2] == param.name)
                        {
                            if (auto res = get_integer_safe(tokens[4], param.min, param.max))
                            {
                                *param.ptr = res.value();
                                if (tokens[2] == "LMR_QUIET_BASE" || tokens[2] == "LMR_QUIET_DIVISOR" ||
                                    tokens[2] == "LMR_CAPTURE_BASE" || tokens[2] == "LMR_CAPTURE_DIVISOR")
                                    tune::update_lmr_tables();
                            }
                            break;
                        }
                    }
                }
#endif
            }
        }
        else if (cmd == "position")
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
        else if (cmd == "eval")
        {
            std::println("NNUE score: {} cp", nnue::evaluate(pos));
            std::println("HCE score: {} cp", hce::evaluate(pos));
        }
        else if (cmd == "cpu")
        {
            std::println("NNUE backend: {}", nnue::backend_name());
        }
#ifdef TUNING
        else if (cmd == "tune")
        {
            const char* path = tokens.size() > 1 ? tokens[1].c_str() : "src/eval/hcedata.bin";
            usize max_pos = 40'000'000;
            usize epochs = 300;
            if (tokens.size() > 2)
                if (auto res = get_integer_safe(tokens[2], usize {1}, usize {200'000'000})) max_pos = res.value();
            if (tokens.size() > 3)
                if (auto res = get_integer_safe(tokens[3], usize {1}, usize {10'000})) epochs = res.value();
            run_tuner(path, max_pos, epochs, "src/eval/tuned_weights.hpp");
        }
#endif
        else if (cmd == "d" || cmd == "display")
        {
            pos.display();
        }
        else if (cmd == "go")
        {
            stop_search_thread();

            stop_search = false;

            i32 max_depth = 64;
            u64 max_nodes = std::numeric_limits<u64>::max();
            u64 move_time_ms = 0;

            i64 wtime = -1, btime = -1;
            u64 winc = 0, binc = 0;
            i64 movestogo = -1;

            bool has_depth = false;
            bool has_nodes = false;
            bool is_infinite = false;
            bool skip_search = false;

            for (usize i = 1; i < tokens.size(); ++i)
            {
                const std::string& tok = tokens[i];

                if (tok == "perft" && i + 1 < tokens.size())
                {
                    if (auto res = get_integer_safe(tokens[++i], u8 {1}, u8 {64})) launch_perft(pos, *res);
                    skip_search = true;
                    break;
                }
                else if (tok == "enum" && i + 1 < tokens.size())
                {
                    if (auto res = get_integer_safe(tokens[++i], u8 {1}, u8 {64})) launch_enum(pos, *res);
                    skip_search = true;
                    break;
                }
                else if (tok == "infinite")
                {
                    is_infinite = true;
                }
                else if (tok == "depth" && i + 1 < tokens.size())
                {
                    if (auto res = get_integer_safe(tokens[++i], i32 {1}, i32 {64}))
                    {
                        max_depth = *res;
                        has_depth = true;
                    }
                    else
                        skip_search = true;
                }
                else if (tok == "nodes" && i + 1 < tokens.size())
                {
                    if (auto res = get_integer_safe(tokens[++i], u64 {1}, std::numeric_limits<u64>::max()))
                    {
                        max_nodes = *res;
                        has_nodes = true;
                    }
                    else
                        skip_search = true;
                }
                else if (tok == "wtime" && i + 1 < tokens.size())
                {
                    if (auto res = get_integer_safe(tokens[++i], i64 {-1'000'000}, std::numeric_limits<i64>::max()))
                        wtime = std::max<i64>(0, *res);
                    else
                        skip_search = true;
                }
                else if (tok == "btime" && i + 1 < tokens.size())
                {
                    if (auto res = get_integer_safe(tokens[++i], i64 {-1'000'000}, std::numeric_limits<i64>::max()))
                        btime = std::max<i64>(0, *res);
                    else
                        skip_search = true;
                }
                else if (tok == "winc" && i + 1 < tokens.size())
                {
                    if (auto res = get_integer_safe(tokens[++i], u64 {0}, std::numeric_limits<u64>::max()))
                        winc = *res;
                    else
                        skip_search = true;
                }
                else if (tok == "binc" && i + 1 < tokens.size())
                {
                    if (auto res = get_integer_safe(tokens[++i], u64 {0}, std::numeric_limits<u64>::max()))
                        binc = *res;
                    else
                        skip_search = true;
                }
                else if (tok == "movestogo" && i + 1 < tokens.size())
                {
                    if (auto res = get_integer_safe(tokens[++i], i64 {1}, i64 {10'000}))
                        movestogo = *res;
                    else
                        skip_search = true;
                }
                else if (tok == "movetime" && i + 1 < tokens.size())
                {
                    if (auto res = get_integer_safe(tokens[++i], u64 {1}, std::numeric_limits<u64>::max()))
                        move_time_ms = *res;
                    else
                        skip_search = true;
                }
            }

            if (skip_search) continue;

            constexpr i64 INF_TIME_MS = std::numeric_limits<i64>::max() / 4;
            constexpr i64 MOVE_OVERHEAD_MS = 15; // Safety buffer for latency

            i64 hard_limit_ms = INF_TIME_MS;
            i64 soft_limit_ms = INF_TIME_MS;
            bool use_time_mgmt = false;

            if (move_time_ms > 0)
            {
                const i64 safe_move_time = std::max<i64>(1, static_cast<i64>(move_time_ms) - MOVE_OVERHEAD_MS);
                hard_limit_ms = safe_move_time;
                soft_limit_ms = safe_move_time;
            }
            else if (!has_depth && !has_nodes && !is_infinite)
            {
                const i64 our_time_raw = (pos.side_to_move() == Color::WHITE) ? wtime : btime;
                const u64 our_inc = (pos.side_to_move() == Color::WHITE) ? winc : binc;

                if (our_time_raw >= 0)
                {
                    use_time_mgmt = true;
                    const u64 usable_time = static_cast<u64>(std::max<i64>(1, our_time_raw - MOVE_OVERHEAD_MS));
                    const u64 inc_bonus = (usable_time > our_inc * 2) ? ((our_inc * 3) / 4) : (our_inc / 2);

                    if (movestogo > 0)
                    {
                        const u64 base = (usable_time / static_cast<u64>(movestogo + 1)) + inc_bonus;
                        const u64 max_soft = std::max<u64>(1, (usable_time * 55) / 100);
                        soft_limit_ms = static_cast<i64>(std::clamp<u64>((base * 75) / 100, 1, max_soft));

                        const u64 max_hard = std::max<u64>(1, (usable_time * 75) / 100);
                        hard_limit_ms = static_cast<i64>(std::clamp<u64>(base * 3, static_cast<u64>(soft_limit_ms), max_hard));
                    }
                    else
                    {
                        // Expected remaining moves (40 in opening, 20 in middlegame/endgame)
                        const u64 est_moves_to_go = std::max<u64>(20, 40 - std::min<u64>(pos.game_ply() / 2, 14));
                        const u64 base = (usable_time / est_moves_to_go) + inc_bonus;

                        // Neutral soft target
                        const u64 max_soft = std::max<u64>(1, (usable_time * 40) / 100);
                        soft_limit_ms = static_cast<i64>(std::clamp<u64>((base * 70) / 100, 1, max_soft));

                        // Hard ceiling to abort mid-search
                        const u64 max_hard = std::max<u64>(1, (usable_time * 65) / 100);
                        hard_limit_ms = static_cast<i64>(std::clamp<u64>(base * 3, static_cast<u64>(soft_limit_ms), max_hard));
                    }
                }
            }

            search_thread = std::thread(
                launch_search, pos, max_depth, static_cast<u64>(hard_limit_ms), static_cast<u64>(soft_limit_ms), max_nodes,
                main_state.get(), false, use_time_mgmt
            );
        }
        else if (cmd == "stop")
        {
            stop_search_thread();
        }
        else if (cmd == "bench")
        {
            stop_search_thread();
            run_benchmark();
        }
        else if (cmd == "quit")
        {
            stop_search_thread();
            break;
        }
    }

    stop_search_thread();
}
