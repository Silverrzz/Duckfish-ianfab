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

// Features of duck placements, used to order the duck squares of a piece move.

#ifndef DUCKORDER_H_INCLUDED
#define DUCKORDER_H_INCLUDED

#include "types.h"

namespace Stockfish {

class Position;

namespace DuckOrder {

enum Feature : int {
    THEM_K_D1,     // Chebyshev distance 1 to the enemy king
    THEM_K_D2,     // ... 2
    THEM_K_D3,     // ... 3
    US_K_D1,       // distance 1 to our king
    US_K_D2,       // distance 2 to our king
    ENEMY_Q_ATT,   // attacked by an enemy queen
    ENEMY_R_ATT,   // attacked by an enemy rook
    ENEMY_B_ATT,   // attacked by an enemy bishop
    ENEMY_N_ATT,   // attacked by an enemy knight
    ENEMY_P_PUSH,  // single push square of an enemy pawn
    ENEMY_P_ADV,   // push square of an advanced enemy pawn
    ENEMY_P_ATT,   // attacked by an enemy pawn
    THEM_ATT,      // attacked by them
    OLD_DUCK_D1,   // next to the old duck square
    EDGE0,         // on the edge of the board
    EDGE1,         // on the second ring
    EDGE2,         // on the third ring
    REL_RANK2,     // relative ranks 2..8 (from the point of view of the mover)
    REL_RANK3,
    REL_RANK4,
    REL_RANK5,
    REL_RANK6,
    REL_RANK7,
    REL_RANK8,
    FEATURE_NB
};

// Initializes the weights and the precomputed tables
void init();

// Writes the prior score of every duck square to tbl (64 entries): the weighted
// sum of the features which only depend on the position (enemy attacks, enemy
// pawn pushes, king distances, square tables).
void cheap_table(const Position& pos, i16* tbl);

}  // namespace DuckOrder

}  // namespace Stockfish

#endif  // #ifndef DUCKORDER_H_INCLUDED
