/*
  Duckfish, a duck chess engine derived from Stockfish
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Duckfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Duckfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

// NNUE evaluation for duck chess.
//
// Architecture (network format 3):
//   accumulator: 768 piece-square inputs -> L1, per perspective (own/enemy
//     pieces x 6 piece types x 64 squares, flipped vertically for black and,
//     optionally, horizontally when the king of the perspective is on files
//     e-h; shared weights)
//   at evaluation time, added to the accumulator: one weight row for the
//     duck square and one for the rule-50 bucket (so the duck, which moves
//     every ply, causes no accumulator updates)
//   -> pairwise product of the two clipped halves (L1 / 2 per perspective)
//   -> head per output bucket (number of pieces): L1 -> 1, or
//      L1 -> L2 -> L3 -> 1 with clipped ReLU
//   (+ optional PSQT term). The output is the evaluation: no hand-crafted terms are added.

#ifndef NNUE_H_INCLUDED
#define NNUE_H_INCLUDED

#include <cstdint>
#include <string>

#include "types.h"

namespace Stockfish {

class Position;
struct StateInfo;

namespace Eval::NNUE {

#ifndef NNUE_L1
    #define NNUE_L1 1024
#endif

// The accumulator size is fixed at compile time, the other sizes are set by
// the network file (up to the maximum values)
constexpr int L1               = NNUE_L1;
constexpr int MaxL2            = 32;
constexpr int MaxL3            = 32;
constexpr int MaxOutputBuckets = 8;
constexpr int MaxR50Buckets    = 16;

static_assert(L1 % 64 == 0);

// The network file stores float32 values, they are quantized when loading:
// accumulator weights int16 at scale QA (the clipped activation is
// clamp(a, 0, QA), the pairwise product (c1 * c2) >> 8), weights of the
// first head layer int16 at scale QB, PSQT weights int32 at scale QP. The
// rest of the head is computed in floating point. Networks with the flag
// 'fine quantization' (64) use QA = QAFine and the product (c1 * c2) >> 10.
constexpr int QA     = 255;
constexpr int QAFine = 1020;
constexpr int QB     = 1024;
constexpr int QP     = 65536;

// Pieces changed by a move, for the incremental accumulator update
struct DirtyPieces {
    int    count;  // 0 .. 3
    Piece  piece[3];
    Square from[3];  // SQ_NONE: the piece is added
    Square to[3];    // SQ_NONE: the piece is removed
};

// The first layer output of both perspectives (indexed by color)
struct alignas(64) Accumulator {
    std::int16_t values[COLOR_NB][L1];
    std::int32_t psqt[COLOR_NB][MaxOutputBuckets];  // sums of the PSQT weights
    std::uint8_t orientKey[COLOR_NB];  // files flipped (bit 0) and king bucket of the perspective
    bool         computed;
};

// The default network, embedded in the binary (see the Makefile target 'net').
// The name of the macro is used by the Makefile.
#define EvalFileDefaultName "nn-5b4b09aaf432.nnue"

// Loads a network from a file (an empty name unloads the network, the
// hand-crafted evaluation is used then; the default name loads the embedded
// network). Returns an error message on failure.
std::string load(const std::string& evalFile);

bool is_loaded();

// Evaluation of the position from the side to move's point of view, in
// internal units. Updates the accumulator of the current StateInfo.
Value evaluate(const Position& pos);

// Description of the loaded network (for the 'eval' command and errors)
std::string info();

}  // namespace Eval::NNUE

}  // namespace Stockfish

#endif  // #ifndef NNUE_H_INCLUDED
