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

// Duck chess endgame knowledge, a layer on top of the static evaluation. The
// idea to drive the lone king to the edge and to bring the strong king close
// (Endgame<KXK, EG_EVAL_DUCK>) is adapted from Fairy-Stockfish
// (src/endgame.cpp, GPL v3).
//
// Duck chess specifics, checked with self-play from random positions:
// * Any material wins against a lone king, even a single minor piece.
// * A single pawn can be blockaded forever by the duck of the defender.

#include "endgame.h"

#include <algorithm>
#include <cstdlib>

#include "attacks.h"
#include "bitboard.h"
#include "position.h"
#include "types.h"

namespace Stockfish::Endgames {

using namespace Attacks;

namespace {

// Weights of the terms to hunt down a lone king
constexpr int CornerWeight = 24;  // per step closer to a corner
constexpr int KingDistance = 20;  // per step of king distance beyond two
constexpr int FlightSquare = 25;  // per safe flight square of the lone king
constexpr int PawnsOnlyDiv = 4;   // the terms are divided by this if we only have pawns

int distance(Square a, Square b) {
    return std::max(std::abs(file_of(a) - file_of(b)), std::abs(rank_of(a) - rank_of(b)));
}

// Distance to the nearest corner, 0 (corner) .. 3 (center)
int corner_distance(Square s) {
    return std::max(edge_distance(file_of(s)), edge_distance(File(rank_of(s))));
}

// Squares attacked by the given side, the duck blocking slider attacks
Bitboard attacked_by(const Position& pos, Color c) {

    const Bitboard occupied = pos.pieces();
    const Bitboard pawns    = pos.pieces(c, PAWN);
    Bitboard       att = c == WHITE ? pawn_attacks_bb<WHITE>(pawns) : pawn_attacks_bb<BLACK>(pawns);

    for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN, KING})
        for (Bitboard b = pos.pieces(c, pt); b;)
            att |= attacks_bb(pt, pop_lsb(b), occupied);

    return att;
}

// Terms to hunt down the king of the weak side, used for a lone king against
// any material. A lone king can never be stalemated: it may
// move to attacked squares and the duck covers only one of its flight squares.
// But it can be trapped in a corner (with more material also at the edge) and
// captured, e.g. by the strong king at a knight's distance from the cornered
// king and the duck on the remaining flight square. So drive the lone king to
// a corner, bring the strong king close and take away its flight squares.
// These terms are added to the normal evaluation. A large constant bonus for
// the won endgame (like VALUE_KNOWN_WIN in chess) made the conversion worse.
int hunt_bonus(const Position& pos, Color strongSide) {

    const Color  weakSide   = ~strongSide;
    const Square strongKing = pos.square<KING>(strongSide);
    const Square weakKing   = pos.square<KING>(weakSide);

    const Bitboard flights =
      attacks_bb(KING, weakKing) & ~pos.pieces(weakSide) & ~attacked_by(pos, strongSide);

    return CornerWeight * (3 - corner_distance(weakKing))
         - KingDistance * std::max(distance(strongKing, weakKing) - 2, 0)
         - FlightSquare * popcount(flights);
}

}  // namespace

Value evaluate(const Position& pos, Value v) {

    for (Color c : {WHITE, BLACK})
    {
        if (pos.count<ALL_PIECES>(~c) != 1 || pos.count<ALL_PIECES>(c) == 1)
            continue;

        // With pawns only (a single pawn can be blockaded by the duck
        // forever) the endgame is much less clear.
        const int bonus =
          pos.non_pawn_material(c) ? hunt_bonus(pos, c) : hunt_bonus(pos, c) / PawnsOnlyDiv;

        v += c == pos.side_to_move() ? bonus : -bonus;
        break;
    }

    return std::clamp(v, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}

}  // namespace Stockfish::Endgames
