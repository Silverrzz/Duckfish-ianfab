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

#ifndef MOVEPICK_H_INCLUDED
#define MOVEPICK_H_INCLUDED

#include <algorithm>
#include <memory>
#include <vector>

#include "history.h"
#include "misc.h"
#include "movegen.h"
#include "types.h"

namespace Stockfish {

class Position;

enum Stages : i8;

// MoveArena is a per-thread stack allocator for move lists. Duck chess has
// up to MAX_MOVES (piece move, duck square) combinations per position, which
// is far too much for a move list on the stack at every ply. Move lists are
// allocated by MovePicker in LIFO order, matching the recursion of the search.
class MoveArena {
   public:
    struct Marker {
        usize chunk, top;
    };

    static MoveArena& get();

    Marker marker() const { return {chunkIdx, top}; }
    void   release(Marker m) {
        chunkIdx = m.chunk;
        top      = m.top;
    }

    // Returns space for at least BlockSize moves
    ExtMove* acquire();
    // Marks the space up to 'end' (inside the last acquired block) as used
    void commit(const ExtMove* end) { top = usize(end - chunks[chunkIdx].get()); }

    // Up to two lazy list entries (6 ExtMoves including the heap) per piece move
    // and the heap sentinel
    static constexpr usize BlockSize = MAX_MOVES + 6 * MAX_PIECE_MOVES + 1;

   private:
    static constexpr usize ChunkSize = usize(1) << 20;
    static_assert(ChunkSize >= BlockSize);

    std::vector<std::unique_ptr<ExtMove[]>> chunks;
    usize                                   chunkIdx = 0, top = 0;
};

// A piece move together with the duck squares that have not been emitted yet.
// The duck squares are scored lazily: only the best remaining one is known.
struct PieceMoveEntry {
    Move     move;   // Piece move with the best remaining duck square
    int      value;  // Score of the piece move, without the duck
    Bitboard ducks;  // Remaining duck squares, including the best one
};

static_assert(sizeof(PieceMoveEntry) == 2 * sizeof(ExtMove));

// The moves of a stage, ordered by the sum of the piece move score and the duck
// history. Duck chess has too many moves to score and sort them all, and usually
// only the first few are tried. So only the piece moves are kept in a binary
// heap, keyed by the score of their best remaining duck square. Moves are emitted
// in descending order of their score, ties are broken by generation order.
class LazyMoveList {
   public:
    void init(PieceMoveEntry* e, const i16* dh, const i16* db) {
        entries  = e;
        duckHist = dh;
        duckBias = db;
        size = count = 0;
        domPos       = nullptr;
        for (u64& d : domDone)
            d = 0;
    }

    // Adds a piece move with the given score, the duck squares are added lazily
    void add(Move pieceMove, int value, Bitboard ducks) {
        entries[count++] = {pieceMove, value, ducks};
    }
    void  set_heap(u64* h) { heap = h; }
    usize num_entries() const { return count; }

    // Penalty for the further duck squares of a piece move after its best one
    int restPenalty = 0;
    // Only emit the best duck square of every piece move
    bool singleDuck = false;
    // If set, dominated duck squares are skipped (see undominated_ducks())
    const Position* domPos = nullptr;
    void            make_heap();

    bool empty() const { return size == 0; }
    // Score of the next move
    int top_value() const { return int(heap[0] >> 32) - ValueBias; }
    // Returns the next move and removes it from the list
    Move pop();
    // Removes all moves whose piece move does not satisfy the predicate
    template<typename Pred>
    void filter(Pred pred) {
        usize n = 0;
        for (usize i = 0; i < size; ++i)
            if (pred(entries[index(heap[i])].move))
                heap[n++] = heap[i];
        size       = n;
        heap[size] = 0;
        heapify();
    }

   private:
    static constexpr int ValueBias = 1 << 30;

    u64 key(usize idx, int value) const {
        return (u64(value + ValueBias) << 32) | u64(MaxEntries - idx);
    }
    static usize index(u64 k) { return MaxEntries - usize(k & 0xFFFFFFFF); }

    static constexpr usize MaxEntries = 2 * MAX_PIECE_MOVES;
    void                   sift_down(usize hole, u64 k);
    void                   heapify() {
        for (usize i = size / 2; i-- > 0;)
            sift_down(i, heap[i]);
    }

    PieceMoveEntry* entries;
    u64*            heap;
    u64             domDone[MaxEntries / 64];  // Entries already filtered for dominance
    const i16*      duckHist;                  // Duck history of the side to move, [to][duck]
    const i16*      duckBias;                  // Per duck square score added to duckHist
    usize           size, count;               // Number of piece moves in the heap and in total
};

// The MovePicker class is used to pick one legal move at a time from the
// current position. The most important method is next_move(), which emits one
// new legal move on every call, until there are no moves left, when
// Move::none() is returned. In order to improve the efficiency of the alpha-beta
// algorithm, MovePicker attempts to return the moves which are most likely to get
// a cut-off first.
class MovePicker {

   public:
    MovePicker(const MovePicker&)            = delete;
    MovePicker& operator=(const MovePicker&) = delete;
    MovePicker(const Position&,
               Move,
               Depth,
               const ButterflyHistory*,
               const LowPlyHistory*,
               const CapturePieceToHistory*,
               const PieceToHistory**,
               const SharedHistories*,
               const DuckHistory*,
               int);
    MovePicker(const Position&, Move, int, const CapturePieceToHistory*, const DuckHistory*);
    ~MovePicker();
    Move next_move();
    void skip_quiet_moves();
    // Adds a bonus to a duck square for all piece moves
    void add_duck_bonus(Square s, int bonus) {
        duckBias[s] = i16(std::clamp(duckBias[s] + bonus, -32000, 32000));
    }
    void skip_piece_move(Move m);
    void set_second_move(Move m);
    // Enables the reduction of the duck squares (see generate_and_score())
    void set_duck_reduction(bool b) { reduceDucks = b; }
    void skip_non_recaptures(Square prevSq);
    void set_duck_square_history(const DuckSquareHistory* dsh);

   private:
    template<typename Pred>
    Move select(LazyMoveList&, Pred);
    bool king_safe(Move m) const;
    template<GenType T>
    void generate_and_score(LazyMoveList& list);

    const Position&              pos;
    const ButterflyHistory*      mainHistory;
    const LowPlyHistory*         lowPlyHistory;
    const CapturePieceToHistory* captureHistory;
    const PieceToHistory**       continuationHistory;
    const SharedHistories*       sharedHistory;
    const DuckHistory*           duckHistory;
    Move                         ttMove;
    Move                         secondMove = Move::none();
    LazyMoveList                 captures, quiets;
    ExtMove *                    cur, *endBadCaptures;
    Stages                       stage;
    Stages                       first_stage;
    int                          threshold = 0;
    Depth                        depth;
    int                          ply        = 0;
    bool                         skipQuiets = false;
    bool                         filterUnsafe;
    bool                         reduceDucks = true;
    bool                         priorReady  = false;
    void                         init_neutral();
    MoveArena&                   arena;
    MoveArena::Marker            arenaMarker;
    alignas(64) i16 duckBias[SQUARE_NB] = {};
};

}  // namespace Stockfish

#endif  // #ifndef MOVEPICK_H_INCLUDED
