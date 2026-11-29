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

#ifndef ENDGAME_H_INCLUDED
#define ENDGAME_H_INCLUDED

#include "types.h"

namespace Stockfish {

class Position;

// Duck chess endgame knowledge. It is a separate layer on top of the static
// evaluation (hand-crafted or NNUE): given the evaluation v of a position
// (from the point of view of the side to move), it returns the value adjusted
// by specialized knowledge for the material configuration, or v unchanged.
namespace Endgames {

Value evaluate(const Position& pos, Value v);

}  // namespace Endgames

}  // namespace Stockfish

#endif  // #ifndef ENDGAME_H_INCLUDED
