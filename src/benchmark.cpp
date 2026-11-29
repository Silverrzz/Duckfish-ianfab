/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "benchmark.h"
#include "engine.h"
#include "numa.h"
#include "misc.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

namespace {

// clang-format off
// Duck chess positions, taken from self-play games with random openings.
// The duck is denoted by "*" in the FEN.
const std::vector<std::string> Defaults = {
  "setoption name UCI_Chess960 value false",
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "r1b1kb1r/pppp1p1p/2n1p1p1/8/1P1N1Pnq/2P1P3/P2P*1PP/RNBQKB1R w KQkq - 1 7",
  "r1b1k2r/1pp2p1p/p1n3p1/3pN3/1b1P1PPq/4P3/P2P*1P1/R1BQKB2 w Qkq - 0 15",
  "1r3rk1/1pp5/p1n2pp1/3p1*1p/Pb1P1P2/1R2PN2/2QP1KP1/2B4q b - - 2 25",
  "5rk1/2p3r1/5p2/p2p3p/P2n1P2/1R1Qb3/6PK/*1q5 w - - 0 38",
  "r1bqk2r/p1pp*pp1/1pn2n2/2b1p1Np/2N1P3/3P4/PPP2PPP/R1BQKBR1 b Qkq - 0 7",
  "r2nk2r/2p2pp1/p4*2/2p1p1N1/2P1P1np/2P4P/PP3PP1/R3K1R1 b Qkq - 0 15",
  "r6r/2pk1n2/3n4/p3p1p1/2P1N1Pp/1PP2P1P/P2*2R1/3RK3 w - - 2 26",
  "2r*4/r4k2/2p1n3/p1P1p1p1/2P3Pp/PPN2K1P/2R5/4R3 b - - 0 38",
  "rn1qkb2/ppp1pp2/3p1npr/5b1p/*P1P4/P1N3P1/2PQPP1P/R1B1KBNR b KQq - 5 8",
  "r2qkb1r/1pp1*p2/p1n1p3/3p2Np/1P1Pp3/P3P1P1/2PQ1P1P/R1B1K2R b KQq - 1 16",
  "r6r/1p1k4/p2b4/3p*pNp/1P1BpP2/P5P1/2R4P/5RK1 w - - 0 27",
  "r1*3r1/8/p1k5/1p1pBpNp/1P2pP1P/P3b1P1/2R5/1R5K b - - 21 39",
  "r1bq1rk1/ppppppbp/2nn4/3N2p1/1P6/3P1P2/P1P*P1PP/R1BQKBNR w KQ - 5 8",
  "r4rk1/p1p4p/2pnbq2/4p1p1/1P2Pp2/2NP1P2/P1Q1N1PP/b1B1KB*R w K - 4 16",
  "4*rk1/Q6p/2P5/3Ppnp1/1q3pP1/2NP1P2/Pb1B3P/4KB1R b K g3 0 26",
  "6k1/2q4p/8/3Pp1p1/8/3Pp2P/r5*R/6K1 w - - 2 39",
  "rn1qkb1r/pp2pp1p/2p1b1p1/3p4/6n*/P1NBPN2/1PPP1P1P/R1BQK2R w KQkq - 0 7",
  "rn1q1rk1/p3ppbp/2p3p1/1p1p4/1P6/P2BPN1b/1BPPN3/R*1nR1K1 w - - 0 15",
  "1r4k1/2qn2bp/4N*p1/1p1p1p2/1Pp2P2/P2B4/2PP4/1R1R2K1 b - - 1 25",
  "r7/2R*3k/8/1p1p1p2/1P1q2np/P7/6R1/7K w - - 2 38",
  "r1bqkb1r/pppp2pp/3*1p1n/n2Pp3/4Q3/N1P5/PP2PPPP/R1B1KBNR b KQkq - 1 6",
  "r1*2rk1/pbqpb1pp/2p2p1n/3Pp3/1Pp1Q1P1/P1P1BN1P/4PPB1/R3K2R b KQ - 2 14",
  "r4rk1/3p3p/2b2pp1/p2*4/1PB3nP/P1P5/3q1P2/R4RK1 w - - 0 25",
  "2R3k1/r6p/5rp1/8/7P/3p4/q4*2/6K1 b - - 1 37",
  "1nbqkb1r/2p1pppp/1r6/pp1pN3/3Pn3/NPP1P3/PB1*1PPP/R2QKB1R b KQk - 2 8",
  "3qkb1r/4pp2/1rn5/pB1p1b1p/3P3P/NPP1P1R1/PB6/R*1QK3 b Qk - 0 16",
  "4k2r/4bp2/1r6/p2P3p/4Q3/1P2P3/q3*R2/5K2 w k - 0 27",
  "7r/4k3/5p2/p6p/4Q3/6q1/5R*1/6K1 b - - 13 39",
  "rnb1kbnr/pp3p1p/8/3pp3/4*p1q/2N4N/PPPPQ1P1/R1B1KB1R w KQkq - 0 8",
  "r3k1nr/pp1b1p2/2n5/1B5p/2*2R2/2P1B3/PPP3P1/R3K3 w Qkq - 2 16",
  "4k2r/1p6/p1n1B3/5p1p/1P4b1/2P1B3/n2K*1P1/5R2 b k - 0 26",
  "5k2/8/p2*3R/1pBb1p2/1P3n2/2P5/K7/8 w - - 8 39",
  "r1bqk2r/ppp1*ppp/2nbpn2/3p4/P2P4/1PN1PN2/2P2PPP/R1BQKB1R b KQkq - 2 6",
  "r1bqk2r/ppp*1ppp/4p3/8/P2PP3/1P6/1nQ2PBP/R4RK1 b kq - 1 14",
  "r4rk1/pp1b2p1/2p5/P2*1p1p/2Q2P2/8/1q4BP/4R1K1 w - - 2 25",
  "1r3r1k/1p6/p1p4R/P4p2/2Q2P2/5B1p/1q*2K1P/8 b - - 3 37",
  "rn1qkb1r/p4ppp/2pppn2/1P6/Q6P/2N2NP1/PP1PPP2/R*B1KB1b w Qkq - 0 8",
  "2rqkb1r/Q*3ppp/3ppn2/8/3NP2P/2NP2P1/PP3P2/R1B1KB1b w Qk - 1 16",
  "2r2rk1/3nb1pp/3pp3/1P3p2/Q3PB1P/P1qP2P1/1*2K3/R7 b - - 0 26",
  "5rk1/1r2b1pp/3p4/3*p3/2Q5/P3p3/K4q2/R1B5 w - - 2 39",
  "r1bqkb1r/2p*1ppp/2n5/pp1NpP2/8/P4N2/1PPP2PP/R1BQKB1R b KQkq - 0 8",
  "4k2r/2p2ppp/r*Q5/ppb1pbB1/8/PP1P2P1/2P2q2/R2K1B2 b k - 2 16",
  "1*1k3r/6pp/2p1Q3/8/1bP5/3P2P1/3K4/7q w - - 1 27",
  "2rk4/8/7p/3PQ1p1/2q5/3*4/3K4/8 b - - 1 39",

  // Positions with moves (in Fairy-Stockfish duck chess notation)
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 moves e2e4,e4e6 d7d5,d5d4",
  "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1 moves e1g1,g1e3",

  // Endgames and decided positions: king capture available, stalemate (a win
  // for the stalemated side), and a position where a king has been captured
  "4k3/8/8/8/8/8/8/4R1K1 w - - 0 1",
  "krb5/pp1p4/*p1p4/1P1P4/8/8/8/7K b - - 0 1",
  "k7/P7/1K6/8/8/8/8/8 b - - 0 1",
  "8/8/8/3k4/8/2N5/2B5/3K4 w - - 0 1",
  "8/8/3k4/8/8/8/3PK3/8 w - - 0 1",

  // Chess 960
  "setoption name UCI_Chess960 value true",
  "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w HFhf - 0 1 moves g2g3,g3e6 d7d5,d5b4",
  "nqbnrkrb/pppppppp/8/8/8/8/PPPPPPPP/NQBNRKRB w KQkq - 0 1",
  "setoption name UCI_Chess960 value false"
};
// clang-format on

// clang-format off
// Positions from duck chess self-play games, used by the speedtest command
const std::vector<std::vector<std::string>> BenchmarkPositions = {
    {
        "r1b1kb1r/pppp1p1p/2n1p1p1/8/1P1N1Pnq/2P1P3/P2P*1PP/RNBQKB1R w KQkq - 1 7",
        "r1b1k2r/1pp2p1p/p1n3p1/3pN3/1b1P1PPq/4P3/P2P*1P1/R1BQKB2 w Qkq - 0 15",
        "1r3rk1/1pp5/p1n2pp1/3p1*1p/Pb1P1P2/1R2PN2/2QP1KP1/2B4q b - - 2 25",
        "5rk1/2p3r1/5p2/p2p3p/P2n1P2/1R1Qb3/6PK/*1q5 w - - 0 38",
        "1r4k1/5r*1/2p1n1Q1/3q4/8/6P1/p7/6K1 w - - 0 53",
    },
    {
        "r1bqk2r/p1pp*pp1/1pn2n2/2b1p1Np/2N1P3/3P4/PPP2PPP/R1BQKBR1 b Qkq - 0 7",
        "r2nk2r/2p2pp1/p4*2/2p1p1N1/2P1P1np/2P4P/PP3PP1/R3K1R1 b Qkq - 0 15",
        "r6r/2pk1n2/3n4/p3p1p1/2P1N1Pp/1PP2P1P/P2*2R1/3RK3 w - - 2 26",
        "2r*4/r4k2/2p1n3/p1P1p1p1/2P3Pp/PPN2K1P/2R5/4R3 b - - 0 38",
        "2r5/6k1/2p5/p1P1N3/P4nPp/5R1P/8/1r*2K2 b - - 0 53",
    },
    {
        "rn1qkb2/ppp1pp2/3p1npr/5b1p/*P1P4/P1N3P1/2PQPP1P/R1B1KBNR b KQq - 5 8",
        "r2qkb1r/1pp1*p2/p1n1p3/3p2Np/1P1Pp3/P3P1P1/2PQ1P1P/R1B1K2R b KQq - 1 16",
        "r6r/1p1k4/p2b4/3p*pNp/1P1BpP2/P5P1/2R4P/5RK1 w - - 0 27",
        "r1*3r1/8/p1k5/1p1pBpNp/1P2pP1P/P3b1P1/2R5/1R5K b - - 21 39",
        "2r2k2/r7/p7/1p*p1pNp/1P1BpP1P/PR4P1/8/2R4K b - - 10 54",
    },
    {
        "r1bq1rk1/ppppppbp/2nn4/3N2p1/1P6/3P1P2/P1P*P1PP/R1BQKBNR w KQ - 5 8",
        "r4rk1/p1p4p/2pnbq2/4p1p1/1P2Pp2/2NP1P2/P1Q1N1PP/b1B1KB*R w K - 4 16",
        "4*rk1/Q6p/2P5/3Ppnp1/1q3pP1/2NP1P2/Pb1B3P/4KB1R b K g3 0 26",
        "6k1/2q4p/8/3Pp1p1/8/3Pp2P/r5*R/6K1 w - - 2 39",
        "8/5qk1/R*5p/4p3/8/8/2q5/6K1 w - - 2 54",
    },
    {
        "rn1qkb1r/pp2pp1p/2p1b1p1/3p4/6n*/P1NBPN2/1PPP1P1P/R1BQK2R w KQkq - 0 7",
        "rn1q1rk1/p3ppbp/2p3p1/1p1p4/1P6/P2BPN1b/1BPPN3/R*1nR1K1 w - - 0 15",
        "1r4k1/2qn2bp/4N*p1/1p1p1p2/1Pp2P2/P2B4/2PP4/1R1R2K1 b - - 1 25",
        "r7/2R*3k/8/1p1p1p2/1P1q2np/P7/6R1/7K w - - 2 38",
        "8/1R3nk1/6*1/3p4/8/7R/5p2/r6K w - - 2 53",
    },
    {
        "r1bqkb1r/pppp2pp/3*1p1n/n2Pp3/4Q3/N1P5/PP2PPPP/R1B1KBNR b KQkq - 1 6",
        "r1*2rk1/pbqpb1pp/2p2p1n/3Pp3/1Pp1Q1P1/P1P1BN1P/4PPB1/R3K2R b KQ - 2 14",
        "r4rk1/3p3p/2b2pp1/p2*4/1PB3nP/P1P5/3q1P2/R4RK1 w - - 0 25",
        "2R3k1/r6p/5rp1/8/7P/3p4/q4*2/6K1 b - - 1 37",
        "6k1/r7/5r2/3q1*2/7p/8/5K2/3q4 b - - 7 52",
    },
    {
        "1nbqkb1r/2p1pppp/1r6/pp1pN3/3Pn3/NPP1P3/PB1*1PPP/R2QKB1R b KQk - 2 8",
        "3qkb1r/4pp2/1rn5/pB1p1b1p/3P3P/NPP1P1R1/PB6/R*1QK3 b Qk - 0 16",
        "4k2r/4bp2/1r6/p2P3p/4Q3/1P2P3/q3*R2/5K2 w k - 0 27",
        "7r/4k3/5p2/p6p/4Q3/6q1/5R*1/6K1 b - - 13 39",
        "6r1/8/1k6/pq*2Q2/8/8/4R3/5K2 b - - 4 54",
    },
    {
        "rnb1kbnr/pp3p1p/8/3pp3/4*p1q/2N4N/PPPPQ1P1/R1B1KB1R w KQkq - 0 8",
        "r3k1nr/pp1b1p2/2n5/1B5p/2*2R2/2P1B3/PPP3P1/R3K3 w Qkq - 2 16",
        "4k2r/1p6/p1n1B3/5p1p/1P4b1/2P1B3/n2K*1P1/5R2 b k - 0 26",
        "5k2/8/p2*3R/1pBb1p2/1P3n2/2P5/K7/8 w - - 8 39",
        "7*/8/p7/3bk3/1P6/2K1B3/8/8 w - - 1 54",
    },
    {
        "r1bqk2r/ppp1*ppp/2nbpn2/3p4/P2P4/1PN1PN2/2P2PPP/R1BQKB1R b KQkq - 2 6",
        "r1bqk2r/ppp*1ppp/4p3/8/P2PP3/1P6/1nQ2PBP/R4RK1 b kq - 1 14",
        "r4rk1/pp1b2p1/2p5/P2*1p1p/2Q2P2/8/1q4BP/4R1K1 w - - 2 25",
        "1r3r1k/1p6/p1p4R/P4p2/2Q2P2/5B1p/1q*2K1P/8 b - - 3 37",
        "2r5/6k1/3QR3/Pp6/8/5B2/q1*2K2/8 b - - 12 52",
    },
    {
        "rn1qkb1r/p4ppp/2pppn2/1P6/Q6P/2N2NP1/PP1PPP2/R*B1KB1b w Qkq - 0 8",
        "2rqkb1r/Q*3ppp/3ppn2/8/3NP2P/2NP2P1/PP3P2/R1B1KB1b w Qk - 1 16",
        "2r2rk1/3nb1pp/3pp3/1P3p2/Q3PB1P/P1qP2P1/1*2K3/R7 b - - 0 26",
        "5rk1/1r2b1pp/3p4/3*p3/2Q5/P3p3/K4q2/R1B5 w - - 2 39",
        "6r1/1r3k2/5*2/5Q2/8/P1B5/4p2p/K6q w - - 0 54",
    },
    {
        "r1bqkb1r/2p*1ppp/2n5/pp1NpP2/8/P4N2/1PPP2PP/R1BQKB1R b KQkq - 0 8",
        "4k2r/2p2ppp/r*Q5/ppb1pbB1/8/PP1P2P1/2P2q2/R2K1B2 b k - 2 16",
        "1*1k3r/6pp/2p1Q3/8/1bP5/3P2P1/3K4/7q w - - 1 27",
        "2rk4/8/7p/3PQ1p1/2q5/3*4/3K4/8 b - - 1 39",
        "3r4/5k2/3*4/4Q3/8/8/3K2p1/8 b - - 0 54",
    },
    {
        "r3kbnr/ppq1*ppp/2npb3/2p1p3/2B1P3/2NP1P1N/PPP3PP/R1BQK2R b KQkq - 0 8",
        "r3k2r/2q1bpp1/p2p1*1p/1ppPp3/3nN3/P2PBP2/1PP3PP/R2Q1RK1 b kq - 4 16",
        "r4rk1/2P1b1p1/7p/1p2p3/p1pn2p1/P1N1B3/1P3*PP/5R1K w - - 0 27",
        "6k1/2P5/r6p/4p1p1/3B4/1p5P/1pp3P1/2*2N1K b - - 0 39",
        "7k/3Q4/8/4q1p1/7p/q1*4P/6P1/7K b - - 9 54",
    },
    {
        "r1bqkbnr/1pp3pp/2np4/4pp2/p1P1P2P/N2P1N2/PP*2PP1/R1BQKB1R w KQkq - 0 7",
        "4kb2/1Qpq4/2np1np1/4p1N1/2P5/N2b4/PP1B*PP1/R3KB1r w Q - 0 15",
        "Q5k1/2N5/2n2PB1/2bq2N1/P1p5/8/1P1B4/2R1K1*r b - - 0 25",
        "2Q5/3*1k2/8/P7/1B1RB1q1/8/1P2K2r/8 w - - 6 38",
        "1*2k3/8/8/3B4/1P3q2/2B5/8/5K2 w - - 2 53",
    },
};
// clang-format on

}  // namespace

namespace Stockfish::Benchmark {

// Builds a list of UCI commands to be run by bench. There
// are five parameters: TT size in MB, number of search threads that
// should be used, the limit value spent for each position, a file name
// where to look for positions in FEN format, and the type of the limit:
// depth, perft, nodes and movetime (in milliseconds). Examples:
//
// bench                            : search default positions up to depth 10
// bench 64 1 15                    : search default positions up to depth 15 (TT = 64MB)
// bench 64 1 100000 default nodes  : search default positions for 100K nodes each
// bench 64 4 5000 current movetime : search current position with 4 threads for 5 sec
// bench 16 1 5 blah perft          : run a perft 5 on positions in file "blah"
std::vector<std::string> setup_bench(const std::string& currentFen, std::istream& is) {

    std::vector<std::string> fens, list;
    std::string              go, token;

    // Assign default values to missing arguments
    std::string ttSize    = (is >> token) ? token : "16";
    std::string threads   = (is >> token) ? token : "1";
    std::string limit     = (is >> token) ? token : "10";
    std::string fenFile   = (is >> token) ? token : "default";
    std::string limitType = (is >> token) ? token : "depth";

    go = limitType == "eval" ? "eval" : "go " + limitType + " " + limit;

    if (fenFile == "default")
        fens = Defaults;

    else if (fenFile == "current")
        fens.push_back(currentFen);

    else
    {
        std::string   fen;
        std::ifstream file(fenFile);

        if (!file.is_open())
        {
            std::cerr << "Unable to open file " << fenFile << std::endl;
            exit(EXIT_FAILURE);
        }

        while (getline(file, fen))
            if (!fen.empty())
                fens.push_back(fen);
    }

    list.emplace_back("setoption name Threads value " + threads);
    list.emplace_back("setoption name Hash value " + ttSize);
    list.emplace_back("ucinewgame");

    for (const std::string& fen : fens)
        if (fen.find("setoption") != std::string::npos)
            list.emplace_back(fen);
        else
        {
            list.emplace_back("position fen " + fen);
            list.emplace_back(go);
        }

    return list;
}

BenchmarkSetup setup_benchmark(std::istream& is) {
    // TT_SIZE_PER_THREAD is chosen such that roughly half of the hash is used all positions
    // for the current sequence have been searched.
    static constexpr int TT_SIZE_PER_THREAD = 128;

    static constexpr int DEFAULT_DURATION_S = 150;

    static constexpr int MaxDurationS = std::numeric_limits<int>::max() / 1000;

    BenchmarkSetup setup{};

    auto clamped = [](const char* what, i64 value, i64 lo, i64 hi) {
        const i64 fixed = std::clamp(value, lo, hi);
        if (fixed != value)
            std::cerr << "info string speedtest: " << what << ' ' << value << " is outside [" << lo
                      << ", " << hi << "]; using " << fixed << std::endl;
        return int(fixed);
    };

    // Assign default values to missing arguments
    i64 desiredTimeS;
    i64 requested;

    if (!(is >> requested))
        setup.threads = int(get_hardware_concurrency());
    else
    {
        setup.threads = clamped("threads", requested, 1, MaxThreads);
        setup.originalInvocation += std::to_string(setup.threads);
    }

    if (!(is >> requested))
        setup.ttSize = clamped("hash", i64(TT_SIZE_PER_THREAD) * setup.threads, 1, MaxHashMB);
    else
    {
        setup.ttSize = clamped("hash", requested, 1, MaxHashMB);
        setup.originalInvocation += " " + std::to_string(setup.ttSize);
    }

    if (!(is >> desiredTimeS))
        desiredTimeS = DEFAULT_DURATION_S;
    else
    {
        desiredTimeS = clamped("seconds", desiredTimeS, 1, MaxDurationS);
        setup.originalInvocation += " " + std::to_string(desiredTimeS);
    }

    setup.filledInvocation += std::to_string(setup.threads) + " " + std::to_string(setup.ttSize)
                            + " " + std::to_string(desiredTimeS);

    auto getCorrectedTime = [&](int ply) {
        // time per move is fit roughly based on LTC games
        // seconds = 50/{ply+15}
        // ms = 50000/{ply+15}
        // with this fit 10th move gets 2000ms
        // adjust for desired 10th move time
        return 50000.0 / (static_cast<double>(ply) + 15.0);
    };

    float totalTime = 0;
    for (const auto& game : BenchmarkPositions)
        for (usize i = 0; i < game.size(); ++i)
            totalTime += float(getCorrectedTime(int(i + 1)));

    float timeScaleFactor = static_cast<float>(desiredTimeS * 1000) / totalTime;

    for (const auto& game : BenchmarkPositions)
    {
        setup.commands.emplace_back("ucinewgame");
        int ply = 1;
        for (const std::string& fen : game)
        {
            setup.commands.emplace_back("position fen " + fen);
            const int correctedTime = static_cast<int>(getCorrectedTime(ply++) * timeScaleFactor);
            setup.commands.emplace_back("go movetime " + std::to_string(correctedTime));
        }
    }

    return setup;
}

}  // namespace Stockfish::Benchmark
