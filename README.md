# Plume

**Plume** is a high-performance, UCI-compatible command-line chess engine written from scratch in modern **C++23**.

The engine currently plays at around **3100 Elo** and is still under active development. It combines low-level systems optimizations and custom neural network inference. It embeds its own neural network directly into a binary via `#embed`, automatically detects CPU vector capabilities at startup (`AVX-512 VNNI`, `AVX-512`, `AVX-VNNI`, `AVX2`, or scalar fallback), and runs at over **1.5–2.2 million nodes per second** on a single core.

### Engineering and Validation Process

Performance and playing strength are never guessed, every feature is treated as a measurable experiment:

- **Statistical Elo Testing (`fastchess`)**: Every change is tested against the previous version across thousands of games in [`fastchess`](https://github.com/Disservin/fastchess) using Sequential Probability Ratio Testing (SPRT) to confirm real Elo gains before keeping it.
- **Automated Parameter Optimization (SPSA)**: Search heuristics rely on dozens of interacting thresholds. Plume includes a dedicated `TUNE=ON` build mode ([`src/search/tune.hpp#L40`](src/search/tune.hpp#L40)) that exposes internal constants as UCI options, allowing Simultaneous Perturbation Stochastic Approximation (SPSA) to tune them automatically through self-play.
- **Profile-Guided Optimization & LTO**: The build system supports Clang and GCC with Link-Time Optimization (LTO) and automated two-stage Profile-Guided Optimization (PGO) ([`build.cmake#L4`](build.cmake#L4)).

---

## Architecture Overview

Plume is organized into three core modules, plus a lightweight UCI interface and benchmark suite (`src/utils/`):

1. **[`chess`](#1-chess--board-representation-and-move-generation)** — Representing the board and generating legal moves at high speed.
2. **[`eval`](#2-eval--position-evaluation-hce-and-nnue)** — Judging who is winning in the current position, without looking ahead.
3. **[`search`](#3-search--decision-tree-and-pruning)** — Exploring millions of future positions per second while discarding bad lines early.

---

## 1. `chess` — Board Representation and Move Generation

A chess engine's inner loop makes, evaluates, and unmakes millions of moves per second. Even a handful of wasted CPU cycles here directly reduces search depth.

### Bitboards and Compact State
Instead of storing an 8×8 array of squares, Plume represents the board with **bitboards**: 64-bit integers where each bit corresponds to one square on the chessboard ([`src/chess/defines.hpp#L631`](src/chess/defines.hpp#L631)). Asking questions like *"which squares are attacked by white pawns?"* or *"is the king in check?"* becomes a few bitwise shifts, masks, and hardware bit-scans (`std::countr_zero`, `std::popcount`). Each chess move is packed into a single 16-bit integer ([`src/chess/defines.hpp#L865`](src/chess/defines.hpp#L865)), and undo history is maintained on a fixed stack inside [`Position`](src/chess/position.hpp#L27) for zero heap allocations during search ([`src/chess/position.cpp#L191`](src/chess/position.cpp#L191)).

### Magic Bitboards and Legal Move Generation
Rooks, bishops, and queens slide across the board until blocked by another piece. Looping square by square to find their attacks is far too slow. Plume uses **magic bitboards** ([`src/chess/magic.hpp#L5`](src/chess/magic.hpp#L5)): a precomputed hash function multiplies the relevant blocker bits by a "magic" constant and shifts the result into a flat lookup table, returning all sliding attacks in a single memory lookup. Move generation is strictly **legal** (no pseudo-legal moves that later have to be rejected for leaving the king in check) and templated on side-to-move and move type: captures only, quiets only, or all moves ([`src/chess/movegen.cpp#L722`](src/chess/movegen.cpp#L722)).

### Incremental Hashing and Static Exchange Evaluation
Every position maintains an incrementally updated 64-bit **Zobrist hash** ([`src/chess/zobrist.hpp#L7`](src/chess/zobrist.hpp#L7)) (XORing pre-generated random keys whenever a piece moves) so the engine can recognize repeated or transposed positions in $O(1)$ time. Plume also implements **Static Exchange Evaluation (SEE)** ([`src/chess/position.cpp#L92`](src/chess/position.cpp#L92)), which simulates a sequence of captures and recaptures on a single square to tell the search whether a capture wins or loses material without expanding a full subtree.

---

## 2. `eval` — Position Evaluation (HCE and NNUE)

The evaluation function turns a board state into a single score (in centipawns, where 100 represents an advantage of one pawn). Plume contains both its original Hand-Crafted Evaluation and the modern NNUE that replaced it.

### Hand-Crafted Evaluation (HCE) and Texel Tuner
Plume originally used a tapered **Hand-Crafted Evaluation** ([`src/eval/hce.hpp#L176`](src/eval/hce.hpp#L176)) that scores material, piece-square placement, pawn structure (passed, isolated, doubled pawns), king safety, piece mobility, and threats, smoothly blending opening and endgame weights by remaining material phase. Rather than hand-guessing hundreds of weights, Plume includes a custom multithreaded **Texel tuner** ([`src/eval/hcetuner.hpp#L430`](src/eval/hcetuner.hpp#L430)) that optimizes all HCE parameters via gradient descent against labeled chess positions.

### Moving to NNUE: Why it's better and how it was trained
Human-written rules struggle to capture subtle interactions between all pieces at once (like a weak king combined with an opposite-colored bishop and an open file). An **NNUE** (*Efficiently Updatable Neural Network*) replaces those manual heuristics with a small specialized neural network that learns piece interactions directly from data (gaining roughly **+280 Elo** over the tuned HCE in fast games).

Plume's network uses a `(768×16 → 1536)×2 → 16 → 32 → 1` architecture with 16 king-position input buckets, pairwise activation, and 8 material-based output buckets ([`src/eval/features.hpp#L10`](src/eval/features.hpp#L10)), embedded directly into the executable at compile time ([`src/eval/network.cpp#L5`](src/eval/network.cpp#L5)). It was trained with **[Bullet](https://github.com/jw1912/bullet)** on **1.4 billion positions** evaluated by **Leela Chess Zero**, blending engine evaluations with game outcomes (WDL) so the network understands both tactical precision and long-term winning chances.

### Making a large network run millions of times per second
Running a neural network with a 1,536-wide hidden layer from scratch on every search node would make the engine too slow. Plume solves this with four layers of optimization:

- **Incremental Updates and Lazy Evaluation**: Because a chess move only changes 1 to 4 pieces on the board, the first layer doesn't need to be recomputed from scratch: Plume adds the entering piece's weights and subtracts the leaving piece's weights from the previous accumulator. Updates are also **lazy**: positions pruned before evaluation never pay for the update, and null moves reuse the parent accumulator with zero copies ([`src/eval/evaluator_impl.hpp#L162`](src/eval/evaluator_impl.hpp#L162)).
- **Finny Tables (King-Bucket Caching)**: When a king crosses into a new input bucket, the whole perspective normally requires a full 32-piece refresh. Plume caches the last computed accumulator and board state for every king bucket in a **Finny table** ([`src/eval/evaluator.hpp#L53`](src/eval/evaluator.hpp#L53)), so a refresh only applies the *diff* between the cached board and the current board (typically just a few pieces).
- **Quantization, Sparse Activations, and SIMD**: Weights are quantized to 16-bit and 8-bit integers and transposed into cache-line-aligned blocks ([`src/eval/evaluator.hpp#L30`](src/eval/evaluator.hpp#L30)). After pairwise activation, most hidden neurons are zero, and Plume builds a compact non-zero index list using a compile-time lookup table ([`src/eval/operations.hpp#L50`](src/eval/operations.hpp#L50)) and skips zero blocks completely in the hidden-layer dot products ([`src/eval/operations.hpp#L405`](src/eval/operations.hpp#L405)), executing 4-way unrolled vector math via hand-written **AVX-512 VNNI**, **AVX-512**, **AVX-VNNI**, and **AVX2** intrinsics.
- **Single portable binary with runtime dispatch**: All five SIMD backends are compiled into separate translation units and selected **once at startup** via `CPUID` and `XGETBV` ([`src/eval/nnue.cpp#L45`](src/eval/nnue.cpp#L45)). One universal binary runs at peak native hardware speed on any x86-64 machine without crashing on older CPUs.

---

## 3. `search` — Decision Tree and Pruning

Even at 2 million positions per second, brute-forcing chess is impossible (a typical position has around 35 legal moves, meaning just 10 plies would be $35^{10} \approx 2.7 \times 10^{15}$ nodes). Plume reaches depths of 20+ plies in under a second by searching the best moves first and aggressively pruning irrelevant branches.

### Principal Variation Search, Quiescence, and Transposition Table
Plume searches with **Iterative Deepening** and **Principal Variation Search (PVS)** ([`src/search/search.cpp#L207`](src/search/search.cpp#L207)), an enhanced alpha-beta algorithm that proves non-best moves are inferior using narrow windows. At the leaves of the main search, **Quiescence Search** ([`src/search/search.cpp#L103`](src/search/search.cpp#L103)) continues exploring captures and checks until the board settles, preventing the "horizon effect" (stopping right before a piece gets recaptured). Results are cached in a **64-byte cache-aligned Transposition Table** organized into 4-entry clusters ([`src/search/tt.hpp#L44`](src/search/tt.hpp#L44)), shared by both main search and quiescence search, with hardware memory prefetching ahead of every probe.

### Staged Move Ordering and History Heuristics
Alpha-beta pruning only works at full efficiency if the best move is tried first. Plume's [`MovePicker`](src/search/movepicker.hpp#L25) generates and scores moves lazily in stages: Hash move → Winning captures (MVV-LVA + capture history) → Killer moves → Quiet moves → Losing captures. So an early cutoff avoids ever generating quiet moves. Quiet move ordering is driven by a multi-table **History Heuristic** ([`src/search/history.hpp#L176`](src/search/history.hpp#L176)) combining butterfly history, capture history, and 1-, 2-, and 4-ply **continuation history** (remembering which responses work well after specific prior moves).

### Pruning, Extensions, and Dynamic Time Management
To focus search effort where it actually matters, Plume layers modern pruning and extension techniques inside [`src/search/search.cpp`](src/search/search.cpp#L288):

- **Pre-move Pruning**: Reverse Futility Pruning ([`#L288`](src/search/search.cpp#L288)), Razoring, **Null Move Pruning** with verification search ([`#L308`](src/search/search.cpp#L308)), **ProbCut** ([`#L344`](src/search/search.cpp#L344)), and Internal Iterative Reductions (IIR).
- **Move-loop Pruning and Reductions**: Late Move Pruning, Futility Pruning, History, SEE pruning, and **Late Move Reductions (LMR)** ([`#L583`](src/search/search.cpp#L583)): searching late, unlikely moves at greatly reduced depth unless they beat expectations.
- **Extensions**: **Singular, Double, and Negative Extensions** with multi-cut ([`#L490`](src/search/search.cpp#L490)) spend extra depth on forced tactical lines while trimming redundant branches.
- **Aspiration Windows and Adaptive Clock**: Narrow search windows around the previous depth's score ([`#L848`](src/search/search.cpp#L848)) speed up re-searches, while **dynamic time management** ([`#L924`](src/search/search.cpp#L924)) spends less time on obvious, stable moves and extends thinking time when the best move changes or the score suddenly drops.

---

## Building and Running

Requires CMake 3.24+ and a C++23 compiler (Clang 19+ or GCC 15+, Ninja optional).

```bash
# Default universal release build (Clang, runtime dispatch to the best SIMD backend)
cmake -P build.cmake

# Profile-Guided Optimization build (recommended for maximum speed)
cmake -DCOMP=clang -DPGO=ON -P build.cmake

# SPSA tuning build (exposes search constants as UCI options)
cmake -DCOMP=clang -DTUNE=ON -P build.cmake
```

Plume communicates over standard **UCI** ([`src/utils/uci.cpp#L103`](src/utils/uci.cpp#L103)), so it plugs directly into GUIs like CuteChess, Arena, En Croissant, or `fastchess`, and also includes a built-in tactical benchmark (`bench`) and `perft` move-generator verifier from the CLI.
