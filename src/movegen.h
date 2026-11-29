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

#ifndef MOVEGEN_H_INCLUDED
#define MOVEGEN_H_INCLUDED

#include <algorithm>  // IWYU pragma: keep

#include "misc.h"
#include "types.h"

namespace Stockfish {

class Position;

enum GenType {
    CAPTURES,  // Captures (including king captures) and queen promotions
    QUIETS,    // Non-captures and underpromotions
    ALL
};

struct ExtMove: public Move {
    int value;

    void operator=(Move m) { data = m.raw(); }

    // Inhibit unwanted implicit conversions to Move
    // with an ambiguity that yields to a compile error.
    operator float() const = delete;
};

static_assert(sizeof(ExtMove) == 8, "ExtMove should be 8 bytes");

inline bool operator<(const ExtMove& f, const ExtMove& s) { return f.value < s.value; }

// Generates the piece part of all legal moves of the given type. The duck
// square of the generated moves is set to SQ_A1 and has to be replaced, see
// duck_squares(). At most MAX_PIECE_MOVES moves are generated.
template<GenType>
Move* generate_piece_moves(const Position& pos, Move* moveList);

// Returns the squares where the duck can be placed after the given piece move,
// i.e. all squares that are empty after the piece has moved, except for the
// current duck square (the duck has to move).
Bitboard duck_squares(const Position& pos, Move pieceMove);

// Returns the squares where the duck has to be placed after the given piece
// move so that the opponent cannot capture our king on the next move. Moves
// with the duck elsewhere lose immediately. Empty if the move loses anyway,
// all squares if our king is safe after the piece move (or it captures the
// enemy king).
Bitboard king_safe_ducks(const Position& pos, Move pieceMove);
Bitboard king_safe_slow_from(const Position& pos);

// Duck square dominance. After a piece move, the duck on square A dominates the
// duck on square B if every move the duck on B takes away from the opponent
// (moves to B and through B: slider rays, pawn pushes, castling) is also taken
// away by the duck on A. Then the opponent's replies after A are a subset of
// those after B, and as the opponent has to move the duck, the positions after
// their reply do not depend on where our duck was. Only approximately: after A
// the opponent may put their duck on B, after B not on A. This matters next to
// our king (escape squares), so these squares are never dominated.
// Returns the given duck squares which are not dominated by another of them.
// Squares which take away nothing at all are all equivalent: if no other
// square remains, they are returned in 'neutral' (otherwise it is empty) and
// the caller keeps one of them. (A real stalemate, which would be a win for
// the opponent, is so rare in duck chess that it is ignored.)
Bitboard undominated_ducks(const Position& pos, Move pieceMove, Bitboard ducks, Bitboard& neutral);

// Returns the empty squares where the duck takes away no move of the opponent,
// whatever piece move we make: they are not reached by any enemy piece, with
// only the enemy pieces as blockers, nor by enemy pawn pushes and captures, nor
// on a castling path of the enemy. Squares next to our king are excluded.
Bitboard neutral_ducks(const Position& pos);

// Returns the enemy pieces that attack our king, ignoring the duck (which has
// to move). A single slider can be blocked by the duck, a "hard" threat (by a
// pawn, knight or king, or by several pieces) can not.
Bitboard king_threats(const Position& pos);
bool     hard_threat(const Position& pos, Bitboard threats);

// Generates all legal (piece move, duck square) combinations
template<GenType>
Move* generate(const Position& pos, Move* moveList);

// The MoveList struct wraps the generate() function and returns a convenient
// list of moves. Using MoveList is sometimes preferable to directly calling
// the lower level generate() function.
template<GenType T>
struct MoveList {

    explicit MoveList(const Position& pos) :
        last(generate<T>(pos, moveList)) {}
    const Move* begin() const { return moveList; }
    const Move* end() const { return last; }
    usize       size() const { return last - moveList; }
    bool        contains(Move move) const { return std::find(begin(), end(), move) != end(); }

   private:
    Move moveList[MAX_MOVES], *last;
};

}  // namespace Stockfish

#endif  // #ifndef MOVEGEN_H_INCLUDED
